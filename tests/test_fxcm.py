import gzip
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader.backfill import backfill_fxcm
from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.http import FetchError, HttpStatusError
from fx_trader.models import to_ms
from fx_trader.sources import SourceError
from fx_trader.sources.fxcm import candle_url, parse_candles
from fx_trader.storage import Store

D = Decimal
DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
NOW = to_ms(datetime(2012, 2, 1, 12, 0, tzinfo=UTC))
HEADER = "DateTime,BidOpen,BidHigh,BidLow,BidClose,AskOpen,AskHigh,AskLow,AskClose"
# 値は作ったもの。取得元の実データは公開しない(再配布しないため)
ROWS = [
    "01/08/2012 22:01:00.000,70.101,70.123,70.081,70.119,70.212,70.212,70.137,70.145",
    "01/08/2012 22:02:00.000,70.119,70.129,70.117,70.129,70.145,70.145,70.135,70.141",
]


def packed(*rows, header=HEADER):
    return gzip.compress(("\r\n".join([header, *rows]) + "\r\n").encode("ascii"))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


def test_candle_url():
    assert candle_url("USD_JPY", 2012, 2) == (
        "https://candledata.fxcorporate.com/m1/USDJPY/2012/2.csv.gz"
    )


def test_parse_candles():
    bars = parse_candles(packed(*ROWS), "USD_JPY")
    assert len(bars) == 4
    bid, ask = bars[0], bars[1]
    assert (bid.source, bid.symbol, bid.price_type, bid.origin) == (
        "fxcm",
        "USD_JPY",
        "bid",
        "file",
    )
    assert bid.start_ms == to_ms(datetime(2012, 1, 8, 22, 1, tzinfo=UTC))
    assert (bid.open, bid.high, bid.low, bid.close) == (
        D("70.101"),
        D("70.123"),
        D("70.081"),
        D("70.119"),
    )
    assert (ask.price_type, ask.close) == ("ask", D("70.145"))


@pytest.mark.parametrize(
    "body",
    [
        b"<!DOCTYPE html><html></html>",
        gzip.compress(b""),
        packed(),  # 見出しだけで行がない
        packed(*ROWS)[:40],
        packed(*ROWS, header="DateTime,Bid,Ask"),
        packed(ROWS[0], "01/08/2012 22:03:00.000,1,2"),
        packed(ROWS[0], ROWS[1].replace("70.119", "abc")),
    ],
)
def test_broken_files(body):
    with pytest.raises(SourceError):
        parse_candles(body, "USD_JPY")


def run(store, fetch):
    return backfill_fxcm(fetch, store, "USD_JPY", 2012, NOW)


def test_backfill_weeks(store):
    asked = []

    def fetch(symbol, year, week):
        asked.append(week)
        if week == 2:
            raise HttpStatusError(404, "u")
        if week == 3:
            raise FetchError("切断")
        return packed(*ROWS)

    first = run(store, fetch)
    # 2月1日の時点で始まっている週だけを取得する
    assert asked == [1, 2, 3, 4, 5]
    assert (first.weeks, first.missing, len(first.errors)) == (3, 1, 1)
    assert len(store.bars("fxcm", "USD_JPY", "ask", 0, 10**15)) == 2
    asked.clear()
    run(store, fetch)
    # 1週目は完了。足りない週と、まだ更新される新しい週は取り直す
    assert asked == [2, 3, 4, 5]


def test_backfill_stops_after_errors(store):
    asked = []

    def fetch(symbol, year, week):
        asked.append((year, week))
        return b"<html>"

    result = backfill_fxcm(fetch, store, "USD_JPY", 2011, NOW)
    assert len(asked) == 10
    assert len(result.errors) == 10


def test_403_is_an_error_not_a_missing_week(store):
    def fetch(symbol, year, week):
        raise HttpStatusError(403, "u")

    result = run(store, fetch)
    # 拒否は「ファイルがない」とせず、失敗として知らせる
    assert (result.missing, len(result.errors)) == (0, 5)


def test_command(tmp_path, capsys):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    path = tmp_path / "config.toml"
    path.write_text(text.replace('"data/fx_trader.sqlite3"', json.dumps(db)), encoding="utf-8")
    seen = []

    def download(url):
        seen.append(url)
        return packed(*ROWS)

    code = main(
        ["--config", str(path), "backfill-fxcm", "--from-year", "2012"],
        download=download,
        now_ms=NOW,
    )
    assert code == 0
    # 設定の全部のFX銘柄を、5週分ずつ取りに行く
    assert len(seen) == 5 * len(load_config(path).gmo_fx_symbols)
    assert "USD_JPY" in capsys.readouterr().out
