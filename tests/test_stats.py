import json
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.http import FetchError
from fx_trader.locks import single_instance
from fx_trader.models import Bar, to_ms
from fx_trader.reconcile import (
    RECONCILE_MARKER,
    next_reconcile_ms,
    read_reconcile_marker,
    reconcile,
)
from fx_trader.stats import hourly_stats
from fx_trader.storage import Store

D = Decimal
JST = timezone(timedelta(hours=9))
DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
NOW = to_ms(datetime(2026, 11, 27, 3, 0, 30, tzinfo=UTC))  # 日本時間12時
BASE = to_ms(datetime(2026, 11, 27, 10, 0, tzinfo=JST))


def bar(minute, price, price_type="bid"):
    value = D(price)
    return Bar(
        "gmo_fx",
        "USD_JPY",
        BASE + minute * 60_000,
        price_type,
        value,
        value,
        value,
        value,
        "broker",
    )


def test_hourly_stats():
    bid = [bar(i, "100") for i in range(10)]
    ask = [bar(i, str(100 + i + 1), "ask") for i in range(10)]
    [stat] = hourly_stats(bid, ask)
    assert (stat.hour_jst, stat.count) == (10, 10)
    assert (stat.spread_median, stat.spread_p90) == (D(5), D(9))
    assert stat.mean_abs_change == D(0)


def test_trade_only_and_unmatched_times():
    trades = [bar(0, "100", "trade"), bar(1, "103", "trade"), bar(5, "200", "trade")]
    [stat] = hourly_stats(trades, [])
    # 1分空いた足の差は数えない
    assert (stat.mean_abs_change, stat.spread_median, stat.spread_p90) == (D(3), None, None)
    [stat] = hourly_stats([bar(0, "100"), bar(1, "100")], [bar(1, "102", "ask")])
    assert (stat.count, stat.spread_median) == (2, D(2))
    assert hourly_stats([], []) == []


def test_next_reconcile():
    def at(day, hour, minute):
        return to_ms(datetime(2026, 11, day, hour, minute, tzinfo=JST))

    assert next_reconcile_ms(at(27, 7, 9)) == at(27, 7, 10)
    assert next_reconcile_ms(at(27, 7, 10)) == at(28, 7, 10)
    assert next_reconcile_ms(at(27, 23, 0)) == at(28, 7, 10)


def write_config(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    # 品質の判定は1分ずつ調べるため、テストでは期間を短くする
    text = text.replace("required_days = 730", "required_days = 5")
    path = tmp_path / "config.toml"
    path.write_text(text.replace('"data/fx_trader.sqlite3"', json.dumps(db)), encoding="utf-8")
    return path


def make_get(fail_symbol=None, seen=None):
    def get(url, params):
        if seen is not None:
            seen.append((url, params))
        if url.endswith("executions"):
            if "before" in params:
                return []
            stamp = datetime.fromtimestamp(NOW / 1000 - 5, UTC).isoformat()
            return [{"id": 5, "price": 100, "size": 1, "exec_date": stamp}]
        if params.get("symbol") == fail_symbol:
            raise FetchError("切断")
        start = to_ms(datetime.strptime(params["date"], "%Y%m%d").replace(tzinfo=UTC))
        row = {"openTime": str(start), "open": "1", "high": "1", "low": "1", "close": "1"}
        return {"status": 0, "data": [row]}

    return get


def test_reconcile_continues(tmp_path):
    config = load_config(write_config(tmp_path))
    seen = []
    with Store(config.db_path) as store:
        failures = reconcile(config, store, make_get("USD_JPY", seen), NOW)
        assert len(failures) == 6  # USD_JPYの買値と売値の3日分
        assert all("USD_JPY" in failure for failure in failures)
        assert len(store.bars("gmo_fx", "EUR_JPY", "bid", 0, 10**15)) == 3
        assert store.executions("bitflyer", "BTC_JPY", 0, 10**15)
        # 完了した日も取り直す
        seen.clear()
        reconcile(config, store, make_get(seen=seen), NOW)
        dates = sorted(
            p["date"] for _, p in seen if p.get("symbol") == "EUR_JPY" and p["priceType"] == "BID"
        )
        assert dates == ["20261125", "20261126", "20261127"]
    reports = config.db_path.parent / "reports"
    assert (reports / "quality-20261127.csv").exists()
    assert (reports / "stats-20261127.csv").exists()
    # 仮想取引が価格の保持を作り直すための印
    assert read_reconcile_marker(config.db_path.parent / RECONCILE_MARKER) == NOW
    assert read_reconcile_marker(config.db_path.parent / "none") is None


def test_reconcile_skips_locked_imports(tmp_path):
    config = load_config(write_config(tmp_path))
    data = config.db_path.parent
    seen = []
    with Store(config.db_path) as store:
        with single_instance(data / "backfill.lock"), single_instance(data / "klines.lock"):
            assert reconcile(config, store, make_get(seen=seen), NOW) == []
    assert seen == []


def test_stats_and_reconcile_commands(tmp_path, capsys):
    path = write_config(tmp_path)
    assert main(["--config", str(path), "reconcile"], get=make_get(), now_ms=NOW) == 0
    assert main(["--config", str(path), "stats"], now_ms=NOW) == 0
    assert "stats-20261127.csv" in capsys.readouterr().out
    code = main(["--config", str(path), "reconcile"], get=make_get("BTC"), now_ms=NOW)
    assert code == 1
