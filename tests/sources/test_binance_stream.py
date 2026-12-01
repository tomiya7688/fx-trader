# {
#   "責務": {"test_binance_stream": "Binance受信の解析、時刻合わせ、欠け、保存を確かめる"}
# }
import json

import pytest

from fx_trader.sources import SourceError, SourceRejected
from fx_trader.sources.binance_stream import (
    ClockSync,
    SequenceGuard,
    TickStore,
    parse_binance_message,
    stream_url,
    tick_from_trade,
)
from fx_trader.sources.book_feeds import Trade

TRADE = {
    "e": "trade", "E": 1_700_000_000_100, "s": "BTCUSDT", "t": 12345,
    "p": "37000.10", "q": "0.5", "T": 1_700_000_000_050, "m": True, "M": True,
}  # fmt: skip


def wrap(data: dict, stream: str = "btcusdt@trade") -> str:
    return json.dumps({"stream": stream, "data": data})


# {
#   "責務": {"test_stream_url": "接続先が小文字の銘柄と種類の組になること"},
#   "引数": {}, "戻り値": []
# }
def test_stream_url():
    url = stream_url(["BTCUSDT", "DOGEUSDT"], ("trade", "bookTicker"))
    assert url == (
        "wss://stream.binance.com:9443/stream?streams="
        "btcusdt@trade/btcusdt@bookTicker/dogeusdt@trade/dogeusdt@bookTicker"
    )
    with pytest.raises(ValueError):
        stream_url([], ("trade",))


# {
#   "責務": {"test_trade_side_is_taker": "mがTrueなら売り、Falseなら買いになること"},
#   "引数": {}, "戻り値": []
# }
def test_trade_side_is_taker():
    (sell,) = parse_binance_message(wrap(TRADE), 1_700_000_000_200)
    assert (sell.kind, sell.symbol, sell.side, sell.trade_id) == (
        "trade",
        "BTCUSDT",
        "SELL",
        "12345",
    )
    assert (sell.price, sell.size, sell.ts_ms, sell.recv_ms) == (
        37000.10,
        0.5,
        1_700_000_000_050,
        1_700_000_000_200,
    )
    (buy,) = parse_binance_message(wrap(TRADE | {"m": False}), 1)
    assert buy.side == "BUY"


# {
#   "責務": {"test_agg_trade_and_zero_size": "aggTradeを読み、数量0の約定は除くこと"},
#   "引数": {}, "戻り値": []
# }
def test_agg_trade_and_zero_size():
    agg = {"e": "aggTrade", "s": "ETHUSDT", "a": 77, "p": "2000", "q": "1", "T": 5, "m": False}
    (tick,) = parse_binance_message(wrap(agg), 9)
    assert tick.trade_id == "77" and tick.side == "BUY"
    assert parse_binance_message(wrap(TRADE | {"q": "0"}), 1) == []


# {
#   "責務": {"test_book_ticker_and_depth": "最良気配と板の上位を読み、逆転した板は除くこと"},
#   "引数": {}, "戻り値": []
# }
def test_book_ticker_and_depth():
    book = {"u": 400900217, "s": "BTCUSDT", "b": "100.0", "B": "2", "a": "100.5", "A": "3"}
    (tick,) = parse_binance_message(wrap(book, "btcusdt@bookTicker"), 5)
    assert (tick.kind, tick.bid, tick.ask, tick.price, tick.ts_ms) == (
        "book",
        100.0,
        100.5,
        100.25,
        None,
    )
    assert tick.update_id == 400900217
    assert parse_binance_message(wrap(book | {"b": "101"}, "btcusdt@bookTicker"), 5) == []
    depth = {"lastUpdateId": 9, "bids": [["99", "1"]], "asks": [["100", "2"]]}
    (top,) = parse_binance_message(wrap(depth, "ltcusdt@depth5@100ms"), 5)
    assert (top.symbol, top.bid, top.ask_size, top.update_id) == ("LTCUSDT", 99.0, 2.0, 9)
    assert (
        parse_binance_message(wrap({"lastUpdateId": 1, "bids": [], "asks": []}, "x@depth5"), 1)
        == []
    )


# {
#   "責務": {"test_responses_and_errors": "購読の応答は空、失敗の応答と壊れた通知は例外になること"},
#   "引数": {}, "戻り値": []
# }
def test_responses_and_errors():
    assert parse_binance_message('{"result": null, "id": 1}', 1) == []
    with pytest.raises(SourceRejected):
        parse_binance_message('{"code": 2, "msg": "Invalid request"}', 1)
    bad_messages = [
        "not json",
        "[1]",
        '{"foo": 1}',
        wrap(TRADE | {"p": "x"}),
        wrap(TRADE | {"m": 1}),
        wrap(TRADE | {"T": True}),
        wrap(TRADE | {"p": "-1"}),
        wrap({"e": "trade"}),
    ]
    for bad in bad_messages:
        with pytest.raises(SourceError):
            parse_binance_message(bad, 1)


# {
#   "責務": {"test_clock_sync": "受信の差の最小値と、往復の測定でずれを求めること"},
#   "引数": {}, "戻り値": []
# }
def test_clock_sync():
    clock = ClockSync()
    assert clock.offset_ms() is None and clock.latency_ms(1, 2) is None
    for ts, delay in ((1000, 30), (2000, 12), (3000, 80)):
        clock.observe(ts, ts + 500 + delay)
    # 手元が500進んでいて、最小の遅れは12
    assert clock.offset_ms() == 512
    assert clock.latency_ms(3000, 3580) == 68
    assert clock.to_local_ms(10) == 522
    assert not clock.is_skewed(100)
    assert clock.observe_server_time(10_000, 10_400, 10_600) == 200
    assert clock.offset_ms() == 500
    assert clock.is_skewed(100) and not clock.is_skewed(600)
    with pytest.raises(ValueError):
        clock.observe_server_time(1, 10, 5)


# {
#   "責務": {"test_sequence_guard": "番号の飛びを数え、再送で最後の番号を戻さないこと"},
#   "引数": {}, "戻り値": []
# }
def test_sequence_guard():
    guard = SequenceGuard()

    def trade(number: str, symbol: str = "BTCUSDT"):
        return parse_binance_message(wrap(TRADE | {"t": int(number), "s": symbol}), 1)[0]

    assert guard.observe(trade("10")) == 0
    assert guard.observe(trade("11")) == 0
    assert guard.observe(trade("15")) == 3
    assert guard.observe(trade("12")) == 0
    assert guard.observe(trade("16")) == 0
    assert guard.observe(trade("5", "ETHUSDT")) == 0
    guard.reset()
    assert guard.observe(trade("100")) == 0


# {
#   "責務": {"test_tick_store": "約定は同じ番号を1回だけ保存し、番号のない約定は全部保存すること"},
#   "引数": {}, "戻り値": []
# }
def test_tick_store(tmp_path):
    store = TickStore(tmp_path / "ticks.sqlite3")
    ticks = parse_binance_message(wrap(TRADE), 7)
    book = {"u": 1, "s": "BTCUSDT", "b": "1", "B": "1", "a": "2", "A": "1"}
    ticks += parse_binance_message(wrap(book, "btcusdt@bookTicker"), 8)
    assert store.insert("binance", ticks) == 2
    # 同じ約定の再送は保存しない。気配は保存する
    assert store.insert("binance", ticks) == 1
    assert (store.count("tick_trades"), store.count("tick_books")) == (1, 2)
    gmo = Trade("gmo_crypto", "BTC_JPY", "BUY", 5_000_000.0, 0.01, 123, "")
    tick = tick_from_trade(gmo, 130)
    store.insert("gmo_crypto", [tick, tick])
    assert store.count("tick_trades") == 3
    with pytest.raises(ValueError):
        store.count("x; DROP")
    store.close()
