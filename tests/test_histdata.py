import csv
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader.cli import main
from fx_trader.models import to_ms
from fx_trader.sources import SourceError
from fx_trader.sources.histdata import import_file, parse_m1_line, symbol_from_name
from fx_trader.storage import Store

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
# 値は作ったもの。取得元の実データは公開しない
LINE = "20120201 000000;1.10040;1.10050;1.10027;1.10032;0"
NOW = to_ms(datetime(2026, 11, 27, 12, 0, tzinfo=UTC))


def test_parse_line():
    bar = parse_m1_line(LINE, "EUR_USD")
    # 時刻はUTC-5固定
    assert bar.start_ms == to_ms(datetime(2012, 2, 1, 5, 0, tzinfo=UTC))
    assert (bar.source, bar.price_type, bar.origin) == ("histdata", "bid", "file")
    assert (bar.open, bar.close) == (Decimal("1.10040"), Decimal("1.10032"))


def test_symbol_from_name():
    assert symbol_from_name("DAT_ASCII_EURUSD_M1_201202.csv") == "EUR_USD"
    for name in ("EURUSD.csv", "DAT_ASCII_EURUSD_T_201202.csv"):
        with pytest.raises(SourceError):
            symbol_from_name(name)


def test_import_and_broken_file(tmp_path):
    path = tmp_path / "DAT_ASCII_EURUSD_M1_201202.csv"
    with Store(tmp_path / "t.sqlite3") as store:
        path.write_text(LINE + "\n20120201 000100;broken\n", encoding="ascii")
        with pytest.raises(SourceError, match="2行目"):
            import_file(store, path)
        assert store.bars("histdata", "EUR_USD", "bid", 0, 10**15) == []
        path.write_text(LINE + "\n\n", encoding="ascii")
        assert import_file(store, path) == 1
        assert import_file(store, path) == 1
        assert len(store.bars("histdata", "EUR_USD", "bid", 0, 10**15)) == 1


@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    text = text.replace('"data/fx_trader.sqlite3"', json.dumps(db))
    text = text.replace("history_days = 2100", "history_days = 2")
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def fake_get(url, params):
    start = to_ms(datetime.strptime(params["date"], "%Y%m%d").replace(tzinfo=UTC))
    bar = {"openTime": str(start), "open": "1", "high": "1", "low": "1", "close": "1"}
    return {"status": 0, "data": [bar]}


def test_backfill_then_quality(config_path, capsys):
    assert main(["--config", str(config_path), "backfill"], get=fake_get, now_ms=NOW) == 0
    assert "USD_JPY" in capsys.readouterr().out
    with Store(config_path.parent / "data" / "fx.sqlite3") as store:
        assert len(store.bars("gmo_fx", "USD_JPY", "ask", 0, 10**15)) == 3
        assert len(store.bars("gmo_crypto", "BTC", "trade", 0, 10**15)) == 3
    assert main(["--config", str(config_path), "quality"], now_ms=NOW) == 0
    reports = config_path.parent / "data" / "reports"
    with (reports / "quality-20261127.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    usd = [r for r in rows if (r["source"], r["symbol"]) == ("gmo_fx", "USD_JPY")]
    assert [r["price_type"] for r in usd] == ["bid", "ask"]
    assert {r["symbol_eligible"] for r in usd} == {"no"}
    assert usd[0]["reasons"]
    assert (reports / "gaps-20261127.csv").exists()
    assert (reports / "anomalies-20261127.csv").exists()


def test_import_histdata_command(config_path, tmp_path, capsys):
    path = tmp_path / "DAT_ASCII_EURUSD_M1_201202.csv"
    path.write_text(LINE + "\n", encoding="ascii")
    assert main(["--config", str(config_path), "import-histdata", str(path)]) == 0
    assert "1件" in capsys.readouterr().out
    assert main(["--config", str(config_path), "import-histdata", str(tmp_path / "x.csv")]) == 1
