import asyncio
import json
import sqlite3
import threading
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from websockets.exceptions import ConnectionClosedError

from fx_trader.bars import MinuteBarBuilder
from fx_trader.http import FetchError
from fx_trader.models import Quote, to_ms
from fx_trader.recorder import QuoteSink, poll_products, poll_tickers, record_stream
from fx_trader.storage import Store

D = Decimal
T0 = to_ms(datetime(2026, 11, 27, 0, 0, tzinfo=UTC))


def quote(offset_ms, bid="100", symbol="USD_JPY"):
    return Quote("gmo_fx", symbol, T0 + offset_ms, D(bid), D(bid) + 1)


def message(offset_s):
    stamp = f"2026-11-27T00:00:{offset_s:02d}.000Z"
    return json.dumps(
        {
            "channel": "ticker",
            "ask": "101",
            "bid": "100",
            "symbol": "USD_JPY",
            "timestamp": stamp,
            "status": "OPEN",
        }
    )


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


def saved_bars(store, price_type="bid"):
    return store.bars("gmo_fx", "USD_JPY", price_type, 0, 10**15)


def test_minute_bars():
    builder = MinuteBarBuilder()
    assert builder.add(quote(10_000, "100")) == []
    assert builder.add(quote(50_000, "102")) == []
    assert builder.add(quote(20_000, "100", symbol="EUR_JPY")) == []
    bid, ask = builder.add(quote(65_000, "99"))
    assert (bid.price_type, bid.start_ms, bid.origin) == ("bid", T0, "quote")
    assert (bid.open, bid.high, bid.low, bid.close) == (D(100), D(102), D(100), D(102))
    assert (ask.price_type, ask.close) == ("ask", D(103))
    assert builder.add(quote(66_000, "99")) == []


def test_late_quote():
    builder = MinuteBarBuilder()
    builder.add(quote(61_000, "100"))
    builder.add(quote(70_000, "101"))
    assert builder.add(quote(59_000, "50")) == []  # 前の分は無視する
    builder.add(quote(65_000, "105"))  # 同じ分の古い気配は高値と安値だけ
    builder.add(quote(62_000, "95"))
    bid, _ = builder.add(quote(120_000, "100"))
    assert (bid.open, bid.high, bid.low, bid.close) == (D(100), D(105), D(95), D(101))


def test_sink_thins_quotes(store):
    sink = QuoteSink(store, 1000)
    for offset, bid in ((100, "100"), (300, "103"), (900, "101"), (60_000, "100")):
        sink.accept(quote(offset, bid))
    assert [q.ts_ms - T0 for q in store.quotes("gmo_fx", "USD_JPY", 0, 10**15)] == [100, 60_000]
    [bid] = saved_bars(store)
    assert (bid.high, bid.close) == (D(103), D(101))
    assert ("gmo_fx", "USD_JPY") in sink.received


def test_gap_not_filled(store):
    sink = QuoteSink(store, 1000)
    sink.accept(quote(0))
    sink.accept(quote(300_000))
    sink.accept(quote(360_000))
    assert [b.start_ms - T0 for b in saved_bars(store)] == [0, 300_000]


HEARTBEAT = '{"command": "heartbeat"}'


def message_for(symbol, offset_s):
    """指定した銘柄の気配の通知を作る。"""
    item = json.loads(message(offset_s))
    item["symbol"] = symbol
    return json.dumps(item)


class FakeSocket:
    def __init__(self, script):
        self.script = list(script)
        self.sent = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, text):
        self.sent.append(json.loads(text))

    async def recv(self):
        # 実際の受信と同じく、他の処理へ順番を渡す
        await asyncio.sleep(0)
        if self.script[0] == "beat":
            # 実データのない心拍を、無言になるまで送り続ける
            await asyncio.sleep(0.01)
            return HEARTBEAT
        item = self.script.pop(0)
        if item == "silent":
            await asyncio.sleep(10)
        if isinstance(item, BaseException):
            raise item
        return item


def run_stream(sink, scripts, symbols=("USD_JPY",), recv_timeout_s=0.05):
    """scriptsの数だけ接続し、使い切ったら停止する。"""
    sockets, delays = [], []

    async def main():
        stop = asyncio.Event()

        def connect():
            socket = FakeSocket(scripts[len(sockets)])
            sockets.append(socket)
            return socket

        async def fake_sleep(seconds):
            delays.append(seconds)
            if len(sockets) == len(scripts) and seconds != 1.1:
                stop.set()

        await record_stream(
            connect, symbols, sink, stop, recv_timeout_s=recv_timeout_s, sleep=fake_sleep
        )

    asyncio.run(asyncio.wait_for(main(), 5))
    return sockets, delays


def closed():
    return ConnectionClosedError(None, None)


def test_reconnects(store):
    scripts = [[closed()], ["silent"], [OSError("down")], [message(1), closed()]]
    sockets, delays = run_stream(QuoteSink(store, 1000), scripts, ("USD_JPY", "EUR_JPY"))
    assert len(sockets) == 4
    for socket in sockets:
        assert socket.sent == [
            {"command": "subscribe", "channel": "ticker", "symbol": "USD_JPY"},
            {"command": "subscribe", "channel": "ticker", "symbol": "EUR_JPY"},
        ]
    # 失敗のたびに倍にし、受信できたら1秒へ戻す
    assert [d for d in delays if d != 1.1] == [1, 2, 4, 1]


def test_delay_is_capped(store):
    scripts = [[closed()] for _ in range(9)]
    _, delays = run_stream(QuoteSink(store, 1000), scripts)
    assert [d for d in delays if d != 1.1] == [1, 2, 4, 8, 16, 32, 60, 60, 60]


def test_bad_message_continues(store):
    run_stream(QuoteSink(store, 1000), [["{broken", message(1), message(2), closed()]])
    assert len(store.quotes("gmo_fx", "USD_JPY", 0, 10**15)) == 2


def test_repeated_bad_messages_are_logged_once(store, caplog):
    run_stream(QuoteSink(store, 1000), [["{broken"] * 50 + [closed()]])
    ignored = [r for r in caplog.records if "無視" in r.getMessage()]
    assert len(ignored) == 1


# {
#   "責務": {
#     "test_error_response_does_not_reconnect_the_quote_stream":
#       "気配の受信は、失敗の応答でも接続を保つことを確かめる"
#   },
#   "処理": ["失敗の応答の後の気配が、同じ接続で保存されるか調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_error_response_does_not_reconnect_the_quote_stream(store):
    error = '{"error": "ERR-5003 Request too many."}'
    sockets, delays = run_stream(QuoteSink(store, 1000), [[error] * 5 + [message(1), closed()]])
    assert len(sockets) == 1
    assert len(store.quotes("gmo_fx", "USD_JPY", 0, 10**15)) == 1


# {
#   "責務": {
#     "test_heartbeats_alone_do_not_keep_the_connection":
#       "心拍だけが届く接続は、実データが無言の時間を超えたら接続し直すことを確かめる"
#   },
#   "処理": ["心拍だけの接続の後に、待ちを倍にして接続し直すかを調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_heartbeats_alone_do_not_keep_the_connection(store):
    # 心拍の間隔(0.01秒)より十分長い無言の時間で、タイマーの揺れに左右されないようにする
    sockets, delays = run_stream(
        QuoteSink(store, 1000), [["beat"], ["beat"], ["beat"], [closed()]], recv_timeout_s=0.3
    )
    assert len(sockets) == 4
    assert [d for d in delays if d != 1.1] == [1, 2, 4, 8]


# {
#   "責務": {
#     "test_rejected_subscription_keeps_other_symbols":
#       "1件の購読が拒否されても、他の銘柄の気配が同じ接続で保存されることを確かめる"
#   },
#   "処理": ["拒否の応答の後に、別の銘柄の気配を送り、保存されるか調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_rejected_subscription_keeps_other_symbols(store):
    error = '{"error": "ERR-5003 Request too many."}'
    script = [error, message_for("EUR_JPY", 1), closed()]
    sockets, _ = run_stream(QuoteSink(store, 1000), [script], ("USD_JPY", "EUR_JPY"))
    assert len(sockets) == 1
    assert len(store.quotes("gmo_fx", "EUR_JPY", 0, 10**15)) == 1


# {
#   "責務": {
#     "test_repeated_disconnects_are_logged_sparsely_at_the_cap":
#       "上限の待ちで切れ続ける時は、ログを間隔を空けて残すことを確かめる"
#   },
#   "処理": ["上限に達してからの切断のログの数を数える"],
#   "引数": {"store": "保存先", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_repeated_disconnects_are_logged_sparsely_at_the_cap(store, caplog):
    run_stream(QuoteSink(store, 1000), [[closed()] for _ in range(9)])
    cut = [r for r in caplog.records if "接続が切れました" in r.getMessage()]
    # 1,2,4,8,16,32秒の間は毎回、上限の60秒は間隔を空けて1回
    assert len(cut) == 7


# {
#   "責務": {
#     "test_invalid_silence_is_rejected": "無言の秒数が正の有限の値でなければ拒むことを確かめる"
#   },
#   "処理": ["0、負数、NaNを渡して、ValueErrorになるか調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_silence_is_rejected(store, value):
    async def main():
        await record_stream(
            lambda: None, ["USD_JPY"], QuoteSink(store, 1000), asyncio.Event(), recv_timeout_s=value
        )

    with pytest.raises(ValueError):
        asyncio.run(main())


def test_storage_failure_stops():
    class BrokenSink:
        def accept(self, quote):
            raise sqlite3.OperationalError("disk I/O error")

    with pytest.raises(sqlite3.OperationalError):
        run_stream(BrokenSink(), [[message(1)]])


def test_poll_continues(store):
    results = [FetchError("切断"), [quote(1000)], [quote(62_000)]]
    waits = []

    async def main():
        stop = asyncio.Event()

        def fetch():
            item = results.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        async def fake_sleep(seconds):
            waits.append(seconds)
            if not results:
                stop.set()

        await poll_tickers(fetch, QuoteSink(store, 1000), stop, interval_s=5.0, sleep=fake_sleep)

    asyncio.run(asyncio.wait_for(main(), 5))
    assert waits == [5.0, 5.0, 5.0]
    assert len(store.quotes("gmo_fx", "USD_JPY", 0, 10**15)) == 2


class ListSink:
    def __init__(self, on_accept=lambda: None):
        self.symbols = []
        self.on_accept = on_accept

    def accept(self, quote):
        self.symbols.append(quote.symbol)
        self.on_accept()


def run_products(products, fetch_one, sink, stop, **options):
    async def main():
        await poll_products(products, fetch_one, sink, stop, interval_s=5.0, **options)

    asyncio.run(asyncio.wait_for(main(), 5))


def test_poll_products_subtracts_the_fetch_time_from_the_wait():
    now = [100.0]
    durations = [7.0, 2.0, 5.0, 0.0]
    waits = []
    stop = asyncio.Event()

    def fetch_one(product):
        now[0] += durations.pop(0)
        return quote(0, symbol=product)

    async def fake_sleep(seconds):
        waits.append(seconds)
        if not durations:
            stop.set()

    run_products(["A"], fetch_one, ListSink(), stop, sleep=fake_sleep, clock=lambda: now[0])
    # 間隔より長くかかった時は待たず、短い時は残りだけを待つ
    assert waits == [0.0, 3.0, 0.0, 5.0]


def test_poll_products_isolates_failures(caplog):
    stop = asyncio.Event()
    sink = ListSink()
    asked = []

    def fetch_one(product):
        asked.append(product)
        if product == "A":
            raise FetchError("切断")
        if product == "B":
            return None
        return quote(0, symbol=product)

    async def fake_sleep(seconds):
        if {"A", "B"} <= set(asked) and len(sink.symbols) >= 2:
            stop.set()
        await asyncio.sleep(0)

    run_products(["A", "B", "C"], fetch_one, sink, stop, sleep=fake_sleep)
    assert set(sink.symbols) == {"C"}
    assert any("bitFlyer A" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("hung", [1, 40])
def test_slow_products_do_not_delay_the_others(hung):
    # 応答しない銘柄があっても、他の銘柄は取得するたびに保存し、次の取得に進む。
    # 40は、共有のスレッドの上限(32)を超える数
    release = threading.Event()
    stop = asyncio.Event()
    waited = []

    def fetch_one(product):
        if product.startswith("H"):
            waited.append(release.wait(3))
            raise FetchError("時間切れ")
        return quote(0, symbol=product)

    def on_accept():
        if len(sink.symbols) == 3:
            stop.set()
            release.set()

    sink = ListSink(on_accept)

    async def fake_sleep(seconds):
        await asyncio.sleep(0)

    products = [f"H{i}" for i in range(hung)] + ["C"]
    run_products(products, fetch_one, sink, stop, sleep=fake_sleep)
    assert sink.symbols[:3] == ["C", "C", "C"]
    # 保存は、応答しない銘柄の時間切れより先に済んでいる
    assert all(waited)


def test_poll_products_storage_failure_stops():
    class BrokenSink:
        def accept(self, quote):
            raise sqlite3.OperationalError("disk I/O error")

    async def fake_sleep(seconds):
        await asyncio.sleep(0)

    with pytest.RaisesGroup(sqlite3.OperationalError):
        run_products(
            ["A"],
            lambda product: quote(0, symbol=product),
            BrokenSink(),
            asyncio.Event(),
            sleep=fake_sleep,
        )
