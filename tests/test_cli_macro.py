import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader.cli import main
from fx_trader.models import to_ms
from fx_trader.sources import yahoo
from fx_trader.storage import Store

ROOT = Path(__file__).parent.parent
DEFAULT = ROOT / "config" / "default.toml"
FIXTURES = Path(__file__).parent / "fixtures" / "yahoo"
# 見本の日足(2026-11-16から20)がすべて終わった後
NOW = to_ms(datetime(2026, 11, 24, 16, 0, tzinfo=UTC))
MACRO_SYMBOLS = ["^GSPC", "^IXIC", "^N225", "^VIX", "^TNX", "DX-Y.NYB", "GC=F", "CL=F"]


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"), parse_float=Decimal)


@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    aux = (tmp_path / "data" / "macro_aux.sqlite3").as_posix()
    text = text.replace('"data/fx_trader.sqlite3"', json.dumps(db))
    text = text.replace('"data/yahoo_aux.sqlite3"', json.dumps(aux))
    text = text.replace('["1321.T", "1306.T", "7203.T", "6758.T", "9984.T", "8306.T"]', "[]")
    text = text.replace('["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA"]', '["SPY"]')
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def fake_get(seen):
    # 外部市場の系列は、見本の日足のシンボルだけを入れ替えて返す
    def get(url, params):
        symbol = url.rsplit("/", 1)[1]
        seen.append((symbol, params))
        if symbol in MACRO_SYMBOLS:
            payload = fixture("gspc_1d.json")
            payload["chart"]["result"][0]["meta"]["symbol"] = symbol
            return payload
        return fixture("spy_1d.json")

    return get


def stored(tmp_path, symbol):
    with Store(tmp_path / "data" / "macro_aux.sqlite3") as store:
        return store.bars("yahoo_1d", symbol, "trade", 0, 10**15)


def test_daily_backfill_takes_the_macro_series_with_the_long_range(config_path, tmp_path, capsys):
    seen = []
    code = main(
        ["--config", str(config_path), "backfill-yahoo", "--interval", "1d"],
        get=fake_get(seen),
        now_ms=NOW + 10 * 86_400_000,
    )
    assert code == 0, capsys.readouterr().err
    ranges = {symbol: params["range"] for symbol, params in seen}
    assert list(ranges) == ["SPY", *MACRO_SYMBOLS]
    assert ranges["SPY"] == "5y"
    assert all(ranges[symbol] == "20y" for symbol in MACRO_SYMBOLS)
    assert len(stored(tmp_path, "^GSPC")) == 5
    assert len(stored(tmp_path, "GC=F")) == 5


def test_daily_backfill_symbol_option_takes_several_macro_series(config_path, tmp_path):
    seen = []
    code = main(
        [
            "--config",
            str(config_path),
            "backfill-yahoo",
            "--interval",
            "1d",
            "--symbol",
            "^GSPC",
            "--symbol",
            "^VIX",
        ],
        get=fake_get(seen),
        now_ms=NOW,
    )
    assert code == 0
    assert [symbol for symbol, _ in seen] == ["^GSPC", "^VIX"]
    assert len(stored(tmp_path, "^VIX")) == 5


def test_macro_series_are_not_available_for_minute_bars(config_path, capsys):
    seen = []
    code = main(
        ["--config", str(config_path), "backfill-yahoo", "--symbol", "^GSPC"],
        get=fake_get(seen),
        now_ms=NOW,
    )
    assert code == 1 and not seen
    assert "設定にない" in capsys.readouterr().err


def test_today_bar_is_not_saved(config_path, tmp_path):
    # 最後の足(11-20)の開始から24時間たつ前は、保存しない
    now = to_ms(datetime(2026, 11, 21, 12, 0, tzinfo=UTC))
    main(
        ["--config", str(config_path), "backfill-yahoo", "--interval", "1d", "--symbol", "^GSPC"],
        get=fake_get([]),
        now_ms=now,
    )
    assert len(stored(tmp_path, "^GSPC")) == 4


def test_fetch_chart_range_can_be_chosen():
    seen = []

    def get(url, params):
        seen.append(params)
        return fixture("gspc_1d.json")

    yahoo.fetch_chart("^GSPC", "1d", get=get, range_="20y")
    yahoo.fetch_chart("^GSPC", "1d", get=get)
    assert seen == [
        {"interval": "1d", "range": "20y", "events": "split"},
        {"interval": "1d", "range": yahoo.RANGES["1d"], "events": "split"},
    ]


def test_daily_chart_skips_the_live_bar_with_a_second_level_time():
    # 先物の日足の末尾は、取引中の現在の足で、時刻が分の境界にない
    payload = fixture("gspc_1d.json")
    result = payload["chart"]["result"][0]
    result["timestamp"].append(result["timestamp"][-1] + 86_400 + 41)
    for values in result["indicators"]["quote"][0].values():
        values.append(values[-1])
    chart = yahoo.parse_chart(payload, "^GSPC", "1d")
    assert len(chart.bars) == 5 and chart.skipped == 1
    # 分足では、分の境界でない時刻は今までどおり失敗にする
    with pytest.raises(yahoo.SourceError):
        yahoo.parse_chart(payload, "^GSPC", "5m")
