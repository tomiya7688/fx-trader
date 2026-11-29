import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from fx_trader.book import BookAggregator, BookRow
from fx_trader.book_storage import BookStore
from fx_trader.models import to_ms
from fx_trader.sources import SourceError, SourceRejected
from fx_trader.sources.book_feeds import (
    BoardUpdate,
    Trade,
    bitflyer_subscriptions,
    gmo_subscriptions,
    parse_bitflyer_book,
    parse_gmo_book,
)

# 10秒の区切りの境目になる時刻
T0 = to_ms(datetime(2026, 11, 28, 2, 20, tzinfo=UTC))
GMO = "gmo_crypto"
BF = "bitflyer"


# {
#   "責務": {"board": "板の出来事を作る"},
#   "処理": ["板の出来事を作る"],
#   "引数": {
#     "bids": "買いの段",
#     "asks": "売りの段",
#     "snapshot": "板の全体ならTrue",
#     "source": "取得元",
#     "symbol": "銘柄"
#   },
#   "戻り値": {"result": "BoardUpdate"}
# }
def board(bids=((100.0, 1.0),), asks=((101.0, 2.0),), snapshot=True, source=GMO, symbol="BTC"):
    return BoardUpdate(source, symbol, tuple(bids), tuple(asks), snapshot)


# {
#   "責務": {"trade": "約定の出来事を作る"},
#   "処理": ["約定の出来事を作る"],
#   "引数": {
#     "side": "約定の向き",
#     "price": "価格",
#     "size": "数量",
#     "source": "取得元",
#     "symbol": "銘柄"
#   },
#   "戻り値": {"result": "Trade"}
# }
def trade(side="BUY", price=100.0, size=1.0, source=GMO, symbol="BTC"):
    return Trade(source, symbol, side, price, size)


# {
#   "責務": {"aggregator": "集計を作る"},
#   "処理": ["集計を作る"],
#   "引数": {"interval_s": "区切り(秒)", "stale_s": "板を古いとみなす秒数"},
#   "戻り値": {"result": "BookAggregator"}
# }
def aggregator(interval_s=10, stale_s=30):
    return BookAggregator(interval_s, stale_s)


# 配信の通知の解析


# {
#   "責務": {"gmo_book_message": "GMOコインの板の通知を作る"},
#   "処理": ["GMOコインの板の通知を作る"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"result": "JSONの文字列"}
# }
def gmo_book_message(**changes):
    payload = {
        "channel": "orderbooks",
        "symbol": "BTC",
        "timestamp": "2026-11-28T02:19:20.486Z",
        "grouping": "1",
        "asks": [{"price": "9618306", "size": "0.00104"}],
        "bids": [{"price": "9616160", "size": "0.01"}],
    }
    return json.dumps(payload | changes)


# {
#   "責務": {"gmo_trade_message": "GMOコインの約定の通知を作る"},
#   "処理": ["GMOコインの約定の通知を作る"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"result": "JSONの文字列"}
# }
def gmo_trade_message(**changes):
    payload = {
        "channel": "trades",
        "symbol": "BTC",
        "price": "9613881",
        "side": "BUY",
        "size": "0.01",
        "timestamp": "2026-11-28T02:19:30.679Z",
    }
    return json.dumps(payload | changes)


# {
#   "責務": {"bf_message": "bitFlyerのチャンネルの通知を作る"},
#   "処理": ["bitFlyerのチャンネルの通知を作る"],
#   "引数": {"channel": "チャンネル名", "message": "通知の内容"},
#   "戻り値": {"result": "JSONの文字列"}
# }
def bf_message(channel, message):
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "channelMessage",
            "params": {"channel": channel, "message": message},
        }
    )


# bitFlyerの約定の見本の時刻(7桁の小数秒はミリ秒に切り捨てる)
BF_MS = to_ms(datetime(2026, 11, 28, 2, 20, 8, 86207, tzinfo=UTC))


# {
#   "責務": {"execution": "bitFlyerの約定の要素を作る"},
#   "処理": ["bitFlyerの約定の要素を作る"],
#   "引数": {"side": "約定の向き", "price": "価格", "size": "数量"},
#   "戻り値": {"result": "約定の辞書"}
# }
def execution(side="BUY", price=9609646.0, size=0.00127637):
    return {
        "id": 2657621001,
        "side": side,
        "price": price,
        "size": size,
        "exec_date": "2026-11-28T02:20:08.0862071Z",
    }


# {
#   "責務": {"test_gmo_subscriptions": "GMOコインの購読の要求と順を確かめる"},
#   "処理": ["GMOコインの購読の要求と順を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_gmo_subscriptions():
    # 板が届いた時には約定の購読が済んでいるように、銘柄ごとに約定を先に送る
    assert gmo_subscriptions(["BTC", "ETH_JPY"]) == [
        {"command": "subscribe", "channel": "trades", "symbol": "BTC", "option": "TAKER_ONLY"},
        {"command": "subscribe", "channel": "orderbooks", "symbol": "BTC"},
        {"command": "subscribe", "channel": "trades", "symbol": "ETH_JPY", "option": "TAKER_ONLY"},
        {"command": "subscribe", "channel": "orderbooks", "symbol": "ETH_JPY"},
    ]


# {
#   "責務": {"test_bitflyer_subscriptions": "bitFlyerの購読の要求と順を確かめる"},
#   "処理": ["bitFlyerの購読の要求と順を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_bitflyer_subscriptions():
    channels = [command["params"]["channel"] for command in bitflyer_subscriptions(["BTC_JPY"])]
    assert channels == [
        "lightning_executions_BTC_JPY",
        "lightning_board_snapshot_BTC_JPY",
        "lightning_board_BTC_JPY",
    ]
    assert all(c["method"] == "subscribe" for c in bitflyer_subscriptions(["A", "B"]))
    assert len(bitflyer_subscriptions(["A", "B"])) == 6


# {
#   "責務": {"test_parse_gmo_board_and_trade": "GMOコインの板と約定の解析を確かめる"},
#   "処理": ["GMOコインの板と約定の解析を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_gmo_board_and_trade():
    assert parse_gmo_book(gmo_book_message()) == [
        BoardUpdate(GMO, "BTC", ((9616160.0, 0.01),), ((9618306.0, 0.00104),), True)
    ]
    # 約定の時刻は取引先の値。GMOコインの約定には番号がない
    gmo_ms = to_ms(datetime(2026, 11, 28, 2, 19, 30, 679000, tzinfo=UTC))
    expected = Trade(GMO, "BTC", "BUY", 9613881.0, 0.01, gmo_ms, "")
    assert parse_gmo_book(gmo_trade_message()) == [expected]


# {
#   "責務": {"test_parse_bitflyer_board": "bitFlyerの全体と差分の解析を確かめる"},
#   "処理": ["bitFlyerの全体と差分の解析を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_bitflyer_board():
    content = {
        "mid_price": 9606642.0,
        "bids": [{"price": 9604756.0, "size": 0.00503165}],
        "asks": [{"price": 9608528.0, "size": 0.001377}],
    }
    [full] = parse_bitflyer_book(bf_message("lightning_board_snapshot_BTC_JPY", content))
    assert full == BoardUpdate(
        BF, "BTC_JPY", ((9604756.0, 0.00503165),), ((9608528.0, 0.001377),), True
    )
    content = {"mid_price": 1.0, "bids": [], "asks": [{"price": 9627768.0, "size": 0.0}]}
    [diff] = parse_bitflyer_book(bf_message("lightning_board_FX_BTC_JPY", content))
    assert diff == BoardUpdate(BF, "FX_BTC_JPY", (), ((9627768.0, 0.0),), False)


# {
#   "責務": {"test_parse_bitflyer_skips_market_order_levels": "価格0の段を除くことを確かめる"},
#   "処理": ["価格0の段を除くことを、入力を与えて確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_bitflyer_skips_market_order_levels():
    # 価格0は板寄せの時の成行の注文で、価格の段ではない
    content = {"bids": [{"price": 0.0, "size": 5.0}, {"price": 99.0, "size": 1.0}], "asks": []}
    [full] = parse_bitflyer_book(bf_message("lightning_board_snapshot_BTC_JPY", content))
    assert full.bids == ((99.0, 1.0),)


# {
#   "責務": {"test_parse_bitflyer_executions": "bitFlyerの約定の配列の解析を確かめる"},
#   "処理": ["bitFlyerの約定の配列の解析を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_bitflyer_executions():
    content = [execution(), execution(side="", price=100.0, size=2.0), execution(size=0)]
    assert parse_bitflyer_book(bf_message("lightning_executions_BTC_JPY", content)) == [
        Trade(BF, "BTC_JPY", "BUY", 9609646.0, 0.00127637, BF_MS, "2657621001"),
        Trade(BF, "BTC_JPY", "", 100.0, 2.0, BF_MS, "2657621001"),
    ]


# {
#   "責務": {"test_parse_bitflyer_subscription_result": "購読の成功の応答が空になることを確かめる"},
#   "処理": ["購読の成功の応答が空になることを、入力を与えて確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_bitflyer_subscription_result():
    assert parse_bitflyer_book('{"jsonrpc": "2.0", "id": 1, "result": true}') == []


# {
#   "責務": {"test_broken_gmo_message": "GMOコインの壊れた通知がSourceErrorになることを確かめる"},
#   "処理": ["GMOコインの壊れた通知がSourceErrorになることを、入力を与えて確かめる"],
#   "引数": {"message": "通知の内容"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "message",
    [
        "{broken",
        b"\xff\xfe\xff",
        "[]",
        "null",
        '{"error": "ERR-5003 Request too many."}',
        gmo_book_message(channel="ticker"),
        gmo_book_message(symbol=None),
        gmo_book_message(symbol=""),
        gmo_book_message(bids=None),
        gmo_book_message(bids=[{"price": "abc", "size": "1"}]),
        gmo_book_message(bids=[{"price": "NaN", "size": "1"}]),
        gmo_book_message(bids=[{"price": "100", "size": "Infinity"}]),
        gmo_book_message(bids=[{"price": "100", "size": "-1"}]),
        gmo_book_message(bids=[{"price": "-100", "size": "1"}]),
        gmo_book_message(bids=[{"price": True, "size": "1"}]),
        gmo_book_message(asks=[{"price": "100"}]),
        gmo_book_message(asks=["100"]),
        gmo_trade_message(side="HOLD"),
        gmo_trade_message(side=""),
        gmo_trade_message(price=None),
        gmo_trade_message(size="-0.1"),
    ],
)
def test_broken_gmo_message(message):
    with pytest.raises(SourceError):
        parse_gmo_book(message)


# {
#   "責務": {
#     "test_broken_bitflyer_message": "bitFlyerの壊れた通知がSourceErrorになることを確かめる"
#   },
#   "処理": ["bitFlyerの壊れた通知がSourceErrorになることを、入力を与えて確かめる"],
#   "引数": {"message": "通知の内容"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "message",
    [
        "{broken",
        "[]",
        '{"jsonrpc": "2.0", "id": 1, "error": {"code": -32600, "message": "Invalid Request"}}',
        '{"jsonrpc": "2.0", "id": 1, "result": false}',
        '{"jsonrpc": "2.0", "method": "other", "params": {}}',
        bf_message("lightning_ticker_BTC_JPY", {}),
        bf_message("lightning_board_snapshot_", {"bids": [], "asks": []}),
        bf_message(None, {}),
        bf_message("lightning_board_BTC_JPY", None),
        bf_message("lightning_board_BTC_JPY", {"bids": []}),
        bf_message("lightning_board_BTC_JPY", {"bids": [{"price": 1}], "asks": []}),
        bf_message("lightning_executions_BTC_JPY", {}),
        bf_message("lightning_executions_BTC_JPY", [execution(side="HOLD")]),
        bf_message("lightning_executions_BTC_JPY", [execution(price="x")]),
        bf_message("lightning_executions_BTC_JPY", [execution(size=10**400)]),
    ],
)
def test_broken_bitflyer_message(message):
    with pytest.raises(SourceError):
        parse_bitflyer_book(message)


# {
#   "責務": {
#     "test_error_responses_are_rejections":
#       "取得元の失敗の応答が、拒否として区別できることを確かめる"
#   },
#   "処理": ["失敗の応答を解析して、SourceRejectedになるか調べる"],
#   "引数": {"parse": "解析の関数", "message": "失敗の応答"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("parse", "message"),
    [
        (parse_gmo_book, '{"error": "ERR-5003 Request too many."}'),
        (parse_bitflyer_book, '{"jsonrpc": "2.0", "id": 1, "error": {"code": -32600}}'),
        (parse_bitflyer_book, '{"jsonrpc": "2.0", "id": 1, "result": false}'),
    ],
)
def test_error_responses_are_rejections(parse, message):
    with pytest.raises(SourceRejected):
        parse(message)


# {
#   "責務": {"test_broken_messages_are_not_rejections": "壊れた通知は拒否と扱わないことを確かめる"},
#   "処理": ["壊れた通知の例外が、SourceRejectedでないか調べる"],
#   "引数": {"parse": "解析の関数", "message": "壊れた通知"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("parse", "message"),
    [
        (parse_gmo_book, "{broken"),
        (parse_gmo_book, gmo_trade_message(side="HOLD")),
        (parse_bitflyer_book, "{broken"),
        (parse_bitflyer_book, bf_message("lightning_ticker_BTC_JPY", {})),
    ],
)
def test_broken_messages_are_not_rejections(parse, message):
    with pytest.raises(SourceError) as caught:
        parse(message)
    assert not isinstance(caught.value, SourceRejected)


# 集計


# {
#   "責務": {"advance": "全部の取得元が指定の時刻にも受信した場合に、返る行を集める"},
#   "処理": ["取得元の名前の順に、受信を確かめた行を集める"],
#   "引数": {"books": "集計", "now_ms": "受信した時刻"},
#   "戻り値": {"rows": "行の一覧"}
# }
def advance(books, now_ms):
    return books.confirm(BF, now_ms) + books.confirm(GMO, now_ms)


# {
#   "責務": {"ready": "銘柄の最初の区切りを済ませた集計を作る"},
#   "処理": ["T0の直前に板を受け取り、保存しない最初の区切りを閉じる"],
#   "引数": {"boards": "最初に受け取る板。省略すると標準の板を1つ"},
#   "戻り値": {"books": "T0からの区切りを集めている集計"}
# }
def ready(*boards):
    books = aggregator()
    for item in boards or (board(),):
        books.accept(item, T0 - 1)
    assert advance(books, T0) == []
    return books


# {
#   "責務": {"flows": "行の約定の項目を取り出す"},
#   "処理": ["買いと売りの数量、件数、平均の価格を並べる"],
#   "引数": {"item": "行"},
#   "戻り値": {"values": "4項目の組"}
# }
def flows(item):
    return (item.buy_volume, item.sell_volume, item.trades, item.vwap)


# {
#   "責務": {"test_row_values": "行の全部の値と、同じ区切りを2回返さないことを確かめる"},
#   "処理": ["板と約定を渡して、行の全部の値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_row_values():
    books = ready()
    books.accept(board(), T0 + 1000)
    books.accept(trade("BUY", 100.0, 1.0), T0 + 2000)
    books.accept(trade("SELL", 106.0, 2.0), T0 + 3000)
    assert advance(books, T0 + 9999) == []
    [row] = advance(books, T0 + 10_000)
    assert row == BookRow(
        GMO, "BTC", T0 + 10_000, 100.0, 101.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 2, 104.0
    )
    # 同じ区切りの行は、1回だけ返す
    assert advance(books, T0 + 10_000) == []


# {
#   "責務": {
#     "test_first_bucket_of_a_new_board_is_not_written":
#       "銘柄の最初の板を受け取った区切りを行にしないことを確かめる"
#   },
#   "処理": ["最初の板の区切り、次の区切り、後から増えた銘柄の区切りを順に調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_first_bucket_of_a_new_board_is_not_written():
    books = aggregator()
    books.accept(board(), T0 + 1000)
    books.accept(trade(), T0 + 2000)
    # 同じ区切りで板が置き換わっても、最初の区切りは約定が欠けるため保存しない
    books.accept(board(), T0 + 3000)
    assert advance(books, T0 + 10_000) == []
    books.accept(board(symbol="ETH"), T0 + 11_000)
    assert [(r.symbol, r.ts_ms - T0) for r in advance(books, T0 + 20_000)] == [("BTC", 20_000)]
    assert [r.symbol for r in advance(books, T0 + 30_000)] == ["BTC", "ETH"]


# {
#   "責務": {"test_each_bucket_holds_only_its_trades": "区切りごとの約定と境目の扱いを確かめる"},
#   "処理": ["境目の前後の約定を渡して、区切りごとの合計を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_each_bucket_holds_only_its_trades():
    books = ready()
    books.accept(board(), T0 + 1000)
    books.accept(trade(size=1.0), T0 + 9999)
    # 境目ちょうどの受信は次の区切りに入り、先に前の区切りの行を返す
    books.accept(trade(size=5.0), T0 + 10_000)
    [first] = advance(books, T0 + 10_000)
    assert (first.ts_ms, first.buy_volume, first.trades) == (T0 + 10_000, 1.0, 1)
    [second] = advance(books, T0 + 20_000)
    assert (second.ts_ms, second.buy_volume, second.trades) == (T0 + 20_000, 5.0, 1)
    [third] = advance(books, T0 + 30_000)
    assert flows(third) == (0.0, 0.0, 0, None)


# {
#   "責務": {
#     "test_trades_are_unknown_until_the_first_trade":
#       "最初の約定が届くまでは、約定の項目が不明になることを確かめる"
#   },
#   "処理": ["約定の前、最初の約定、後の区切りの値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_trades_are_unknown_until_the_first_trade():
    books = ready(board(), board(symbol="ETH"))
    [btc, eth] = advance(books, T0 + 10_000)
    assert flows(btc) == flows(eth) == (None, None, None, None)
    books.accept(board(), T0 + 11_000)
    books.accept(board(symbol="ETH"), T0 + 11_000)
    books.accept(trade("SELL", 100.0, 2.0), T0 + 12_000)
    [btc, eth] = advance(books, T0 + 20_000)
    assert flows(btc) == (0.0, 2.0, 1, 100.0)
    # 他の銘柄の約定では、確かめたことにしない
    assert flows(eth) == (None, None, None, None)
    [btc, eth] = advance(books, T0 + 30_000)
    assert flows(btc) == (0.0, 0.0, 0, None)


# {
#   "責務": {
#     "test_first_trade_before_the_first_board_confirms_the_feed":
#       "板より先に届いた約定でも、配信を確かめたことになるのを調べる"
#   },
#   "処理": ["約定の後に板を渡して、次の区切りの値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_first_trade_before_the_first_board_confirms_the_feed():
    books = aggregator()
    books.accept(trade(), T0 + 1000)
    books.accept(board(), T0 + 2000)
    advance(books, T0 + 10_000)
    [row] = advance(books, T0 + 20_000)
    assert flows(row) == (0.0, 0.0, 0, None)


# {
#   "責務": {
#     "test_board_at_the_boundary_belongs_to_the_next_bucket":
#       "境目ちょうどの板が次の区切りに入ることを確かめる"
#   },
#   "処理": ["境目ちょうどに板を渡して、前後の行の買値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_board_at_the_boundary_belongs_to_the_next_bucket():
    books = ready()
    books.accept(board(), T0 + 1000)
    books.accept(board(bids=((99.0, 7.0),)), T0 + 10_000)
    [row] = advance(books, T0 + 10_000)
    assert row.bid == 100.0
    [row] = advance(books, T0 + 20_000)
    assert row.bid == 99.0


# {
#   "責務": {"test_long_gap_does_not_fill_buckets": "空いた区切りの行を作らないことを確かめる"},
#   "処理": ["長い時間の後に閉じて、行が1つだけか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_long_gap_does_not_fill_buckets():
    books = ready()
    books.accept(board(), T0 + 1000)
    # 空いた区切りは作らず、受信が止まる前の区切りだけを返す
    [row] = advance(books, T0 + 3_600_000)
    assert row.ts_ms == T0 + 10_000
    assert advance(books, T0 + 3_610_000) == []


# {
#   "責務": {"test_stale_board_makes_no_row": "古い板は行にしないことを確かめる"},
#   "処理": ["板を受け取らずに区切りを進め、新しい板の後に再び行になるか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_stale_board_makes_no_row():
    books = ready()
    books.accept(board(), T0)
    assert [r.ts_ms - T0 for r in advance(books, T0 + 10_000)] == [10_000]
    assert [r.ts_ms - T0 for r in advance(books, T0 + 20_000)] == [20_000]
    # 区切りの終わりで30秒ちょうど古い板は行にしない
    assert advance(books, T0 + 30_000) == []
    books.accept(trade(), T0 + 31_000)
    assert advance(books, T0 + 40_000) == []
    books.accept(board(), T0 + 41_000)
    [row] = advance(books, T0 + 50_000)
    # 行にならなかった区切りの約定は、後の行に入れない
    assert row.trades == 0


# {
#   "責務": {"test_board_just_inside_the_limit_is_used": "期限の内側の板は行にすることを確かめる"},
#   "処理": ["30秒より1ミリ秒新しい板が行になるか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_board_just_inside_the_limit_is_used():
    books = ready()
    books.accept(board(), T0 + 1)
    advance(books, T0 + 10_000)
    advance(books, T0 + 20_000)
    assert len(advance(books, T0 + 30_000)) == 1


# {
#   "責務": {
#     "test_diffs_do_not_refresh_the_snapshot_age":
#       "差分を受け取っても、板の全体の古さが変わらないことを確かめる"
#   },
#   "処理": ["差分だけを受け取り続けて行がなくなり、全体で戻ることを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_diffs_do_not_refresh_the_snapshot_age():
    books = ready()
    books.accept(board(), T0)
    rows = []
    for offset in (5000, 15_000, 25_000, 35_000):
        books.accept(board(bids=((99.0, 1.0),), snapshot=False), T0 + offset)
        rows += advance(books, T0 + offset)
    rows += advance(books, T0 + 40_000)
    assert [r.ts_ms - T0 for r in rows] == [10_000, 20_000]
    books.accept(board(), T0 + 41_000)
    assert [r.ts_ms - T0 for r in advance(books, T0 + 50_000)] == [50_000]


# {
#   "責務": {"test_gmo_snapshot_replaces_the_board": "全体の板が置き換わることを確かめる"},
#   "処理": ["全体を2回渡して、後の板だけが行になるか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_gmo_snapshot_replaces_the_board():
    books = ready()
    books.accept(board(bids=((100.0, 1.0), (99.0, 1.0)), asks=((101.0, 1.0),)), T0)
    books.accept(board(bids=((98.0, 3.0),), asks=((102.0, 4.0),)), T0 + 1)
    [row] = advance(books, T0 + 10_000)
    assert (row.bid, row.ask, row.bid_depth10, row.ask_depth10) == (98.0, 102.0, 3.0, 4.0)


# {
#   "責務": {"test_diff_updates_the_board": "差分の反映と数量0の削除を確かめる"},
#   "処理": ["全体の後に差分を渡して、行の値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_diff_updates_the_board():
    books = ready()
    full = board(bids=((100.0, 1.0), (99.0, 2.0)), asks=((101.0, 1.0), (102.0, 2.0)))
    books.accept(full, T0)
    diff = board(
        bids=((100.0, 0.0), (98.0, 4.0), (50.0, 0.0)),
        asks=((101.0, 5.0), (103.0, 6.0)),
        snapshot=False,
    )
    books.accept(diff, T0 + 1)
    [row] = advance(books, T0 + 10_000)
    assert (row.bid, row.bid_size, row.bid_depth5) == (99.0, 2.0, 6.0)
    assert (row.ask, row.ask_size, row.ask_depth5) == (101.0, 5.0, 13.0)


# {
#   "責務": {"test_diff_before_snapshot_is_ignored": "全体より前の差分を使わないことを確かめる"},
#   "処理": ["差分の後に全体を渡して、差分が混ざらないか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_diff_before_snapshot_is_ignored():
    books = aggregator()
    books.accept(board(snapshot=False), T0)
    assert (GMO, "BTC") not in books.received
    assert advance(books, T0 + 10_000) == []
    books.accept(board(bids=((90.0, 1.0),), asks=((91.0, 1.0),)), T0 + 11_000)
    assert advance(books, T0 + 20_000) == []
    [row] = advance(books, T0 + 30_000)
    # 全体より前の差分は混ざらない
    assert (row.bid, row.bid_depth10) == (90.0, 1.0)


# {
#   "責務": {
#     "test_reset_discards_boards_and_trades_of_the_source":
#       "resetがその取得元の板と約定だけを捨てることを確かめる"
#   },
#   "処理": ["片方の取得元をresetして、もう片方の行と約定が残るか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_reset_discards_boards_and_trades_of_the_source():
    other = board(source=BF, symbol="BTC_JPY")
    books = ready(board(), other)
    books.accept(trade(), T0 + 2000)
    books.accept(trade(source=BF, symbol="BTC_JPY"), T0 + 2000)
    books.reset(GMO)
    books.accept(board(snapshot=False), T0 + 3000)
    assert [(r.source, r.trades) for r in advance(books, T0 + 10_000)] == [(BF, 1)]
    books.accept(board(snapshot=False), T0 + 11_000)
    assert [(r.source, r.trades) for r in advance(books, T0 + 20_000)] == [(BF, 0)]


# {
#   "責務": {
#     "test_reset_discards_the_current_bucket":
#       "切れた区切りを保存せず、約定の確認もやり直すことを確かめる"
#   },
#   "処理": ["reset後の同じ区切りと次の区切りの行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_reset_discards_the_current_bucket():
    books = ready()
    books.accept(trade(), T0 + 1000)
    books.reset(GMO)
    # 同じ区切りの中で新しい板を受け取っても、切れた区切りは保存しない
    books.accept(board(), T0 + 2000)
    assert advance(books, T0 + 10_000) == []
    [row] = advance(books, T0 + 20_000)
    assert (row.ts_ms, *flows(row)) == (T0 + 20_000, None, None, None, None)


# {
#   "責務": {
#     "test_reset_before_any_data_does_nothing": "何も受け取る前のresetが影響しないことを確かめる"
#   },
#   "処理": ["resetの後に板を渡して、2つ目の区切りが行になるか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_reset_before_any_data_does_nothing():
    books = aggregator()
    books.reset(GMO)
    books.accept(board(), T0 + 1000)
    advance(books, T0 + 10_000)
    assert len(advance(books, T0 + 20_000)) == 1


# {
#   "責務": {
#     "test_crossed_or_one_sided_board_makes_no_row":
#       "交差した板と片側が空の板を行にしないことを確かめる"
#   },
#   "処理": ["行にできる銘柄の板を置き換えて、行がないか調べる"],
#   "引数": {"bids": "買いの段", "asks": "売りの段"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("bids", "asks"),
    [
        (((101.0, 1.0),), ((101.0, 1.0),)),
        (((102.0, 1.0),), ((101.0, 1.0),)),
        ((), ((101.0, 1.0),)),
        (((100.0, 1.0),), ()),
        (((100.0, 0.0),), ((101.0, 1.0),)),
    ],
)
def test_crossed_or_one_sided_board_makes_no_row(bids, asks):
    books = ready()
    books.accept(board(bids=bids, asks=asks), T0)
    assert advance(books, T0 + 10_000) == []


# {
#   "責務": {"test_depth_sums_the_best_levels": "値の良い順の段の合計を確かめる"},
#   "処理": ["順の混ざった12段の板を渡して、合計を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_depth_sums_the_best_levels():
    books = ready()
    # 値の順に並んでいない段。i番目に良い段の数量をiにする
    order = [7, 2, 12, 1, 9, 4, 11, 3, 10, 5, 8, 6]
    bids = tuple((1000.0 - i, float(i)) for i in order)
    asks = tuple((2000.0 + i, float(i * 10)) for i in order)
    books.accept(board(bids=bids, asks=asks), T0)
    [row] = advance(books, T0 + 10_000)
    assert (row.bid, row.bid_size, row.bid_depth5, row.bid_depth10) == (999.0, 1.0, 15.0, 55.0)
    assert (row.ask, row.ask_size, row.ask_depth5, row.ask_depth10) == (2001.0, 10.0, 150.0, 550.0)


# {
#   "責務": {"test_trade_without_side": "向きのない約定の扱いを確かめる"},
#   "処理": ["向きのない約定が件数と平均の価格にだけ入るか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_trade_without_side():
    books = ready()
    books.accept(trade("", 200.0, 3.0), T0 + 1)
    books.accept(trade("SELL", 100.0, 1.0), T0 + 2)
    [row] = advance(books, T0 + 10_000)
    assert flows(row) == (0.0, 1.0, 2, 175.0)


# {
#   "責務": {"test_symbols_are_separate": "銘柄ごとの分離と順を確かめる"},
#   "処理": ["2銘柄と板のない銘柄の約定を渡して、行を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_symbols_are_separate():
    books = ready(board(symbol="ETH"), board(symbol="BTC"))
    books.accept(trade(symbol="ETH"), T0 + 1)
    # 板のない銘柄の約定は行にしない
    books.accept(trade(symbol="XRP"), T0 + 2)
    rows = advance(books, T0 + 10_000)
    assert [(r.symbol, r.trades) for r in rows] == [("BTC", None), ("ETH", 1)]


# {
#   "責務": {
#     "test_large_backward_clock_jump_discards_the_state":
#       "時計が大きく戻った場合に状態を捨てることを確かめる"
#   },
#   "処理": ["1時間戻った時刻で受け取り、前の板と約定の確認が残らないか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_large_backward_clock_jump_discards_the_state():
    books = aggregator()
    books.accept(board(), T0 + 3_600_000)
    books.accept(trade(), T0 + 3_600_001)
    # 時計が1時間戻った場合は、未確定の約定と板を捨てて、戻った時刻から数え直す
    books.accept(board(symbol="ETH"), T0 + 1000)
    assert advance(books, T0 + 1000) == []
    assert advance(books, T0 + 10_000) == []
    books.accept(board(), T0 + 11_000)
    assert [r.symbol for r in advance(books, T0 + 20_000)] == ["ETH"]
    [btc, eth] = advance(books, T0 + 30_000)
    assert flows(btc) == (None, None, None, None)


# {
#   "責務": {
#     "test_small_backward_clock_jump_is_kept": "時計の小さい戻りでは捨てないことを確かめる"
#   },
#   "処理": ["少し戻った時刻の約定が、今の区切りに入るか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_small_backward_clock_jump_is_kept():
    books = ready()
    books.accept(board(), T0 + 1000)
    advance(books, T0 + 10_001)
    books.accept(trade(), T0 + 9999)
    [row] = advance(books, T0 + 20_000)
    assert (row.ts_ms, row.trades) == (T0 + 20_000, 1)


# {
#   "責務": {
#     "test_received_follows_snapshots_only": "受信時刻が板の全体だけで更新されることを確かめる"
#   },
#   "処理": ["約定、全体、差分の順に渡して、受信時刻を比べる"],
#   "引数": {"monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_received_follows_snapshots_only(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("fx_trader.book.time.monotonic", lambda: now[0])
    books = aggregator()
    books.accept(trade(), T0)
    assert books.received == {}
    books.accept(board(), T0)
    now[0] = 200.0
    books.accept(trade(), T0 + 1)
    assert books.received == {(GMO, "BTC"): 100.0}
    # 差分だけが届き、全体が止まった場合に、未受信の警告が出るようにする
    books.accept(board(snapshot=False), T0 + 2)
    assert books.received == {(GMO, "BTC"): 100.0}
    books.accept(board(), T0 + 3)
    assert books.received == {(GMO, "BTC"): 200.0}


# 行の保留


# {
#   "責務": {"ends": "行の区切りの終わりを、T0からのミリ秒にする"},
#   "処理": ["取得元と時刻の組にする"],
#   "引数": {"rows": "行の一覧"},
#   "戻り値": {"values": "(取得元, ミリ秒)の一覧"}
# }
def ends(rows):
    return [(r.source, r.ts_ms - T0) for r in rows]


# {
#   "責務": {"both": "2つの取得元の最初の区切りを済ませた集計を作る"},
#   "処理": ["GMOコインとbitFlyerの板を渡して、最初の区切りを閉じる"],
#   "引数": {},
#   "戻り値": {"books": "集計"}
# }
def both():
    return ready(board(), board(source=BF, symbol="BTC_JPY"))


# {
#   "責務": {
#     "test_ended_rows_wait_for_a_later_message":
#       "終わった区切りの行が、同じ取得元の後の受信まで返らないことを確かめる"
#   },
#   "処理": ["閉じた後に、他の取得元、同じ取得元の順に受信を確かめて、返る行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_ended_rows_wait_for_a_later_message():
    books = both()
    assert books.confirm(GMO, T0 + 9999) == []
    books.flush(T0 + 10_500)
    assert ends(books.confirm(BF, T0 + 10_600)) == [(BF, 10_000)]
    # 区切りの終わりより前の時刻の受信では返さない
    assert books.confirm(GMO, T0 + 9999) == []
    # 終わりちょうどの受信は、終わりまで接続が生きていた証拠になる
    assert ends(books.confirm(GMO, T0 + 10_000)) == [(GMO, 10_000)]
    assert books.confirm(GMO, T0 + 10_700) == []


# {
#   "責務": {
#     "test_held_rows_keep_the_board_at_the_bucket_end":
#       "保留した行の内容が変わらないことを確かめる"
#   },
#   "処理": ["閉じた後に板と約定を渡してから、返る行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_held_rows_keep_the_board_at_the_bucket_end():
    books = ready()
    books.accept(trade(size=2.0), T0 + 1000)
    books.accept(board(bids=((99.0, 5.0),)), T0 + 11_000)
    books.accept(trade(size=7.0), T0 + 12_000)
    [row] = books.confirm(GMO, T0 + 12_000)
    assert (row.ts_ms, row.bid, row.buy_volume, row.trades) == (T0 + 10_000, 100.0, 2.0, 1)


# {
#   "責務": {
#     "test_flush_between_loss_and_reset_saves_nothing":
#       "接続が切れてからresetまでに閉じた区切りを、返さないことを確かめる"
#   },
#   "処理": ["2区切りを閉じてから片方をresetし、取得元ごとの行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_flush_between_loss_and_reset_saves_nothing():
    books = both()
    books.flush(T0 + 10_000)
    books.flush(T0 + 20_000)
    books.reset(GMO)
    assert books.confirm(GMO, T0 + 25_000) == []
    assert ends(books.confirm(BF, T0 + 25_000)) == [(BF, 10_000), (BF, 20_000)]


# {
#   "責務": {"test_held_rows_are_bounded": "保留する区切りの数に上限があることを確かめる"},
#   "処理": ["板が古くならない設定で多くの区切りを閉じて、返る区切りを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_held_rows_are_bounded():
    books = aggregator(stale_s=3600)
    books.accept(board(), T0 - 1)
    for number in range(20):
        books.flush(T0 + number * 10_000)
    rows = books.confirm(GMO, T0 + 190_000)
    assert [r.ts_ms - T0 for r in rows] == list(range(140_000, 200_000, 10_000))


# {
#   "責務": {
#     "test_backward_clock_jump_discards_held_rows":
#       "時計の大きな戻りで保留の行を捨てることを確かめる"
#   },
#   "処理": ["閉じた後に時刻を戻し、追いついた時刻で行がないか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_backward_clock_jump_discards_held_rows():
    books = ready()
    books.flush(T0 + 10_000)
    books.flush(T0 - 3_600_000)
    assert books.confirm(GMO, T0 + 10_000) == []


# 保存


# {
#   "責務": {"row": "保存の確認に使う行を作る"},
#   "処理": ["保存の確認に使う行を作る"],
#   "引数": {
#     "ts_ms": "区切りの終わり",
#     "symbol": "銘柄",
#     "vwap": "平均の価格",
#     "trades": "約定の件数"
#   },
#   "戻り値": {"result": "BookRow"}
# }
def row(ts_ms=T0, symbol="BTC", vwap=100.5, trades=1):
    return BookRow(
        GMO, symbol, ts_ms, 100.0, 101.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, 0.25, trades, vwap
    )


# {
#   "責務": {"test_store_keeps_one_row_per_key": "同じキーを1件にして読み出せることを確かめる"},
#   "処理": ["同じキーを1件にして読み出せることを、入力を与えて確かめる"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_store_keeps_one_row_per_key(tmp_path):
    path = tmp_path / "data" / "book.sqlite3"
    with BookStore(path) as store:
        assert store.insert([]) == 0
        assert store.insert([row(), row(T0 + 10_000, vwap=None, trades=0)]) == 2
        assert store.insert([row(trades=9), row(symbol="ETH")]) == 1
    with BookStore(path) as store:
        assert store.rows(GMO, "BTC", T0, T0 + 20_000) == [
            row(),
            row(T0 + 10_000, vwap=None, trades=0),
        ]
        # 開始以上、終了未満
        assert store.rows(GMO, "BTC", T0 + 1, T0 + 10_000) == []
        assert store.rows(BF, "BTC", 0, 10**15) == []


# {
#   "責務": {"test_store_keeps_unknown_trades": "不明の約定の項目を、NULLで保存することを確かめる"},
#   "処理": ["約定の項目がない行を保存して、読み出した値と表の中身を調べる"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_store_keeps_unknown_trades(tmp_path):
    path = tmp_path / "book.sqlite3"
    unknown = replace(row(), buy_volume=None, sell_volume=None, trades=None, vwap=None)
    with BookStore(path) as store:
        assert store.insert([unknown]) == 1
        assert store.rows(GMO, "BTC", 0, 10**15) == [unknown]
    db = sqlite3.connect(path)
    try:
        query = "SELECT buy_volume, sell_volume, trades, vwap, bid FROM book_rows"
        assert db.execute(query).fetchall() == [(None, None, None, None, 100.0)]
    finally:
        db.close()


# {
#   "責務": {"test_store_schema": "表の主キーとWALを確かめる"},
#   "処理": ["表の主キーとWALを確かめる"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_store_schema(tmp_path):
    path = tmp_path / "book.sqlite3"
    with BookStore(path):
        pass
    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        [(sql,)] = db.execute("SELECT sql FROM sqlite_master WHERE name='book_rows'").fetchall()
    finally:
        db.close()
    assert "PRIMARY KEY (source, symbol, ts_ms)" in sql
    assert "WITHOUT ROWID" in sql
