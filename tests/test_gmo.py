import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader.backfill import backfill_klines, clamp_start
from fx_trader.cli import main
from fx_trader.http import FetchError
from fx_trader.models import Bar, to_ms
from fx_trader.sources import SourceError, SourceMaintenance, SourceRejected
from fx_trader.sources.gmo import (
    business_date,
    fetch_crypto_klines,
    fetch_crypto_tickers,
    fetch_fx_klines,
    parse_crypto_tickers,
    parse_klines,
    parse_ws_ticker,
)
from fx_trader.storage import Store

D = Decimal
NOW = to_ms(datetime(2026, 11, 27, 12, 0, 30, tzinfo=UTC))  # 営業日は11月27日

KLINES = {
    "status": 0,
    "data": [
        {
            "openTime": "1618588800000",
            "open": "141.365",
            "high": "141.368",
            "low": "141.360",
            "close": "141.362",
        }
    ],
}
WS = (
    '{"channel":"ticker","ask":"150.01","bid":"150.00","symbol":"USD_JPY",'
    '"timestamp":"2023-10-28T12:34:56.789Z","status":"OPEN"}'
)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


def bar(start_ms):
    return Bar("gmo_fx", "USD_JPY", start_ms, "bid", D(1), D(1), D(1), D(1), "broker")


def test_business_date():
    assert business_date(to_ms(datetime(2026, 11, 26, 20, 59, 59, tzinfo=UTC))) == date(
        2026, 11, 26
    )
    assert business_date(to_ms(datetime(2026, 11, 26, 21, 0, tzinfo=UTC))) == date(2026, 11, 27)


def test_parse_klines():
    [parsed] = parse_klines(KLINES, source="gmo_fx", symbol="USD_JPY", price_type="bid")
    assert (parsed.start_ms, parsed.origin, parsed.volume) == (1_618_588_800_000, "broker", None)
    assert (parsed.open, parsed.high, parsed.low, parsed.close) == (
        D("141.365"),
        D("141.368"),
        D("141.360"),
        D("141.362"),
    )
    with_volume = {"status": 0, "data": [{**KLINES["data"][0], "volume": "0.0001"}]}
    [parsed] = parse_klines(with_volume, source="gmo_crypto", symbol="BTC", price_type="trade")
    assert parsed.volume == D("0.0001")


@pytest.mark.parametrize(
    "payload",
    [
        {"status": 5, "messages": []},
        {"status": 0, "data": {}},
        {"status": 0, "data": [{"openTime": "1618588800000"}]},
        {"status": 0, "data": [{**KLINES["data"][0], "open": "abc"}]},
        [],
    ],
)
def test_error_responses(payload):
    with pytest.raises(SourceError):
        parse_klines(payload, source="gmo_fx", symbol="USD_JPY", price_type="bid")


def test_ws_ticker():
    quote = parse_ws_ticker(WS)
    assert (quote.source, quote.symbol, quote.bid, quote.ask) == (
        "gmo_fx",
        "USD_JPY",
        D("150.00"),
        D("150.01"),
    )
    assert quote.ts_ms == to_ms(datetime(2023, 10, 28, 12, 34, 56, 789_000, tzinfo=UTC))
    assert parse_ws_ticker(WS.replace('"OPEN"', '"CLOSE"')) is None
    for broken in ("{broken", '{"error":"ERR-5003 Request too many."}', "[]", '{"a":1}'):
        with pytest.raises(SourceError):
            parse_ws_ticker(broken)


def test_ws_ticker_without_channel():
    # 2026-11-27に実際に受信した形。channelの項目がない
    message = (
        '{"symbol":"GBP_JPY","ask":"209.343","bid":"209.334",'
        '"timestamp":"2026-11-27T09:33:28.239983Z","status":"OPEN"}'
    )
    quote = parse_ws_ticker(message)
    assert (quote.symbol, quote.bid, quote.ask) == ("GBP_JPY", D("209.334"), D("209.343"))
    assert parse_ws_ticker(message.replace('"OPEN"', '"CLOSE"')) is None
    assert parse_ws_ticker(WS.replace('"ticker"', '"trades"')) is None


def test_crypto_tickers():
    item = {"ask": "101", "bid": "100", "timestamp": "2026-11-27T12:00:00.000Z"}
    payload = {
        "status": 0,
        "data": [{**item, "symbol": s} for s in ("BTC", "BTC_JPY", "XRP")],
    }
    quotes = parse_crypto_tickers(payload, ["BTC", "BTC_JPY"])
    assert [(q.source, q.symbol) for q in quotes] == [
        ("gmo_crypto", "BTC"),
        ("gmo_crypto", "BTC_JPY"),
    ]
    with pytest.raises(SourceError):
        parse_crypto_tickers({"status": 0, "data": [{"symbol": "BTC"}]}, ["BTC"])
    with pytest.raises(SourceError):
        parse_crypto_tickers({"status": 5}, ["BTC"])


def test_fetch_parameters():
    seen = []

    def get(url, params):
        seen.append((url, params))
        if url.endswith("ticker"):
            return {"status": 0, "data": []}
        return KLINES

    [fx] = fetch_fx_klines("USD_JPY", "BID", date(2026, 1, 5), get)
    [crypto] = fetch_crypto_klines("BTC", date(2026, 1, 5), get)
    fetch_crypto_tickers(["BTC"], get)
    assert (fx.price_type, crypto.price_type, crypto.source) == ("bid", "trade", "gmo_crypto")
    assert seen == [
        (
            "https://forex-api.coin.z.com/public/v1/klines",
            {"symbol": "USD_JPY", "priceType": "BID", "interval": "1min", "date": "20260105"},
        ),
        (
            "https://api.coin.z.com/public/v1/klines",
            {"symbol": "BTC", "interval": "1min", "date": "20260105"},
        ),
        ("https://api.coin.z.com/public/v1/ticker", {}),
    ]


def run(store, fetch, start, end, **options):
    return backfill_klines(
        fetch, store, key="gmo_fx:USD_JPY:bid", start=start, end=end, now_ms=NOW, **options
    )


def test_skips_unfinished_minute(store):
    minute = NOW - 30_000
    rows = [bar(minute - 60_000), bar(minute)]
    result = run(store, lambda day: rows, date(2026, 11, 27), date(2026, 11, 27))
    assert result.bars == 1
    assert [b.start_ms for b in store.bars("gmo_fx", "USD_JPY", "bid", 0, 10**15)] == [
        minute - 60_000
    ]


def test_resume(store):
    asked = []

    def fetch(day):
        asked.append(day.day)
        if day.day == 25:
            raise FetchError("切断")
        return []

    first = run(store, fetch, date(2026, 11, 24), date(2026, 11, 27))
    assert asked == [24, 25, 26, 27]
    assert len(first.errors) == 1
    asked.clear()
    run(store, fetch, date(2026, 11, 24), date(2026, 11, 27))
    assert asked == [25, 27]
    asked.clear()
    run(store, fetch, date(2026, 11, 24), date(2026, 11, 27), force=True)
    assert asked == [24, 25, 26, 27]
    assert store.import_log()[0][:5] == ("gmo_fx", "USD_JPY", "20261124", 0, "ok bid")


def test_stops_after_errors(store):
    asked = []

    def fetch(day):
        asked.append(day)
        raise SourceError("壊れた応答")

    result = run(store, fetch, date(2026, 10, 1), date(2026, 10, 31))
    assert len(asked) == 10
    assert len(result.errors) == 10


def test_clamp_start():
    assert clamp_start("gmo_fx", date(2020, 1, 1)) == date(2023, 10, 28)
    assert clamp_start("gmo_crypto", date(2020, 1, 1)) == date(2021, 4, 15)
    assert clamp_start("gmo_fx", date(2025, 1, 1)) == date(2025, 1, 1)


MAINTENANCE = {
    "status": 5,
    "messages": [{"message_code": "ERR-5201", "message_string": "MAINTENANCE. Please wait"}],
}


def test_maintenance_is_not_a_rejection():
    with pytest.raises(SourceMaintenance) as caught:
        parse_klines(MAINTENANCE, source="gmo_fx", symbol="USD_JPY", price_type="bid")
    assert not isinstance(caught.value, SourceRejected)


def test_waits_during_maintenance_and_retries_the_same_day(store):
    asked = []
    answers = [SourceMaintenance("中"), SourceMaintenance("中")]

    def fetch(day):
        asked.append(day.day)
        if answers:
            raise answers.pop()
        return []

    result = run(store, fetch, date(2026, 11, 24), date(2026, 11, 25), wait=lambda: True)
    assert asked == [24, 24, 24, 25]
    assert result.errors == []
    assert result.days == 2


def test_stops_the_series_when_maintenance_does_not_end(store):
    asked = []

    def fetch(day):
        asked.append(day)
        raise SourceMaintenance("中")

    result = run(store, fetch, date(2026, 10, 1), date(2026, 10, 31), wait=lambda: False)
    assert len(asked) == 1
    assert len(result.errors) == 1
    assert "メンテナンス" in result.notes[0]
    assert store.load_checkpoint("gmo_fx:USD_JPY:bid") is None


def test_maintenance_while_checking_later_days_is_not_missing_data(store):
    def fetch(day):
        if day >= date(2026, 10, 25):
            raise SourceMaintenance("中")
        raise SourceRejected("期間外")

    result = run(store, fetch, date(2026, 10, 1), date(2026, 10, 31))
    assert any("メンテナンス" in note for note in result.notes)
    assert not any("足がありません" in note for note in result.notes)


def test_command_waits_for_maintenance_to_end(tmp_path, capsys):
    text = (Path(__file__).parent.parent / "config" / "default.toml").read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    text = text.replace('"data/fx_trader.sqlite3"', json.dumps(db))
    path = tmp_path / "config.toml"
    path.write_text(text.replace("history_days = 2100", "history_days = 1"), encoding="utf-8")
    calls, waits = [], []

    def get(url, params):
        calls.append(url)
        return MAINTENANCE if len(calls) <= 3 else {"status": 0, "data": []}

    code = main(["--config", str(path), "backfill"], get=get, now_ms=NOW, sleep=waits.append)
    assert code == 0
    assert waits == [300, 300, 300]
    assert "メンテナンス" in capsys.readouterr().out
