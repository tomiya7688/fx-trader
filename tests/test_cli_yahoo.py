import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader.cli import Context, main
from fx_trader.config import load_config
from fx_trader.http import RateLimitedError
from fx_trader.models import to_ms
from fx_trader.storage import Store

ROOT = Path(__file__).parent.parent
DEFAULT = ROOT / "config" / "default.toml"
FIXTURES = Path(__file__).parent / "fixtures" / "yahoo"
# 米国の場も日本の場も終わった後の、火曜の日本時間1時
NOW = to_ms(datetime(2026, 11, 24, 16, 0, tzinfo=UTC))


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"), parse_float=Decimal)


@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    aux = (tmp_path / "data" / "macro_aux.sqlite3").as_posix()
    text = text.replace('"data/fx_trader.sqlite3"', json.dumps(db))
    text = text.replace('"data/yahoo_aux.sqlite3"', json.dumps(aux))
    text = text.replace(
        '["1321.T", "1306.T", "7203.T", "6758.T", "9984.T", "8306.T"]', '["7203.T"]'
    )
    text = text.replace('["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA"]', '["SPY"]')
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def fake_get(seen=None):
    def get(url, params):
        if seen is not None:
            seen.append((url, params))
        if url.endswith("7203.T"):
            return fixture("7203t_1m.json")
        return fixture("spy_1d.json" if params["interval"] == "1d" else "spy_1m.json")

    return get


def stored(path, source, symbol):
    with Store(path) as store:
        return store.bars(source, symbol, "trade", 0, 10**15)


def test_backfill_yahoo_saves_both_markets(config_path, tmp_path, capsys):
    seen = []
    code = main(["--config", str(config_path), "backfill-yahoo"], get=fake_get(seen), now_ms=NOW)
    out = capsys.readouterr().out
    assert code == 0
    assert "7203.T" in out and "SPY" in out
    assert [url.rsplit("/", 1)[1] for url, _ in seen] == ["7203.T", "SPY"]
    assert seen[0][1] == {"interval": "1m", "range": "5d", "events": "split"}
    db = tmp_path / "data" / "fx.sqlite3"
    assert len(stored(db, "yahoo", "7203.T")) == 4
    assert len(stored(db, "yahoo", "SPY")) == 4


def test_backfill_yahoo_symbol_option_and_unknown_symbol(config_path, capsys):
    seen = []
    code = main(
        ["--config", str(config_path), "backfill-yahoo", "--symbol", "SPY"],
        get=fake_get(seen),
        now_ms=NOW,
    )
    assert code == 0 and len(seen) == 1
    code = main(
        ["--config", str(config_path), "backfill-yahoo", "--symbol", "TSLA"],
        get=fake_get(),
        now_ms=NOW,
    )
    assert code == 1 and "設定にない" in capsys.readouterr().err


def test_backfill_yahoo_auxiliary_goes_to_the_other_database(config_path, tmp_path):
    code = main(
        ["--config", str(config_path), "backfill-yahoo", "--symbol", "SPY", "--interval", "1d"],
        get=fake_get(),
        now_ms=NOW + 10 * 86_400_000,
    )
    assert code == 0
    assert len(stored(tmp_path / "data" / "macro_aux.sqlite3", "yahoo_1d", "SPY")) == 2
    assert not (tmp_path / "data" / "fx.sqlite3").exists()


def test_backfill_yahoo_stops_when_429_continues(config_path, capsys):
    calls, slept = [], []

    def limited(url, params):
        calls.append(url)
        raise RateLimitedError("429")

    code = main(
        ["--config", str(config_path), "backfill-yahoo"],
        get=limited,
        now_ms=NOW,
        sleep=slept.append,
    )
    # 60、120、240秒待って取り直し、それでも続けば、次の銘柄へ進まず止まる
    assert code == 1
    assert slept == [60.0, 120.0, 240.0]
    assert len(calls) == 4 and len(set(calls)) == 1
    assert "429" in capsys.readouterr().err


def test_backfill_yahoo_continues_after_a_bad_symbol(config_path, capsys):
    def get(url, params):
        if url.endswith("7203.T"):
            return {"chart": {"result": None, "error": {"code": "Not Found"}}}
        return fixture("spy_1m.json")

    code = main(["--config", str(config_path), "backfill-yahoo"], get=get, now_ms=NOW)
    assert code == 1
    assert "7203.T" in capsys.readouterr().err


def test_yahoo_getter_uses_an_honest_name_and_no_quick_retry(config_path, monkeypatch):
    seen = []

    def fake_bytes(url, **options):
        seen.append((url, options))
        return b"{}"

    monkeypatch.setattr("fx_trader.http.get_bytes", fake_bytes)
    context = Context(load_config(config_path), None, None)
    context.yahoo_get("https://x.test/SPY", {"interval": "1m"})
    [(url, options)] = seen
    assert url == "https://x.test/SPY?interval=1m"
    assert options["user_agent"] == "fx-trader/0.1 (personal research)"
    # 429のあとの待ちは取得側で決めるため、その場では再試行しない
    assert options["retries"] == 0
