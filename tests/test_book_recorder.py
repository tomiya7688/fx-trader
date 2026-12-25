import asyncio
import json
import logging
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosedError

from fx_trader import cli
from fx_trader.book import BookAggregator
from fx_trader.book_recorder import flush_books, record_book_stream
from fx_trader.book_storage import BookStore
from fx_trader.cli import main
from fx_trader.live_bars import LiveBarBuilder, LiveBarWriter
from fx_trader.locks import single_instance
from fx_trader.models import to_ms
from fx_trader.sources.book_feeds import (
    BITFLYER_WS_URL,
    GMO_WS_URL,
    BoardUpdate,
    bitflyer_subscriptions,
    gmo_subscriptions,
    parse_bitflyer_book,
    parse_gmo_book,
)

ROOT = Path(__file__).parent.parent
DEFAULT = ROOT / "config" / "default.toml"
GMO_ERROR = '{"error": "ERR-5003 Request too many."}'
BF_ERROR = '{"jsonrpc": "2.0", "id": 1, "error": {"code": -32600}}'
# 10秒の区切りの境目になる時刻
T0 = to_ms(datetime(2026, 11, 28, 2, 20, tzinfo=UTC))
SYMBOLS = ("BTC", "ETH")
PRODUCTS = ("BTC_JPY",)


# {
#   "責務": {"gmo_board": "GMOコインの板の通知を作る"},
#   "処理": ["GMOコインの板の通知を作る"],
#   "引数": {"bid": "最良の買値", "symbol": "銘柄"},
#   "戻り値": {"result": "JSONの文字列"}
# }
def gmo_board(bid=100, symbol="BTC"):
    return json.dumps(
        {
            "channel": "orderbooks",
            "symbol": symbol,
            "bids": [{"price": str(bid), "size": "1"}],
            "asks": [{"price": str(bid + 1), "size": "2"}],
        }
    )


# {
#   "責務": {"gmo_trade": "GMOコインの約定の通知を作る"},
#   "処理": ["GMOコインの約定の通知を作る"],
#   "引数": {"size": "数量", "symbol": "銘柄"},
#   "戻り値": {"result": "JSONの文字列"}
# }
def gmo_trade(size="0.5", symbol="BTC"):
    return json.dumps(
        {"channel": "trades", "symbol": symbol, "side": "BUY", "price": "100", "size": size}
    )


# {
#   "責務": {"bf_board": "bitFlyerの板の通知を作る"},
#   "処理": ["bitFlyerの板の通知を作る"],
#   "引数": {"bid": "最良の買値", "snapshot": "板の全体ならTrue"},
#   "戻り値": {"result": "JSONの文字列"}
# }
def bf_board(bid, snapshot=True):
    name = "lightning_board_snapshot_BTC_JPY" if snapshot else "lightning_board_BTC_JPY"
    content = {"bids": [{"price": bid, "size": 1.0}], "asks": [{"price": 200.0, "size": 1.0}]}
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "channelMessage",
            "params": {"channel": name, "message": content},
        }
    )


# {
#   "責務": {"closed": "切断の例外を作る"},
#   "処理": ["切断の例外を作る"],
#   "引数": {},
#   "戻り値": {"result": "例外"}
# }
def closed():
    return ConnectionClosedError(None, None)


# {
#   "責務": {"Clock": "偽の時計"},
#   "フィールド": {"now": "現在の時刻(ミリ秒)"}
# }
class Clock:
    # {
    #   "責務": {"__init__": "開始の時刻にする"},
    #   "処理": ["開始の時刻にする"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self):
        self.now = T0

    # {
    #   "責務": {"__call__": "現在の時刻を返す"},
    #   "処理": ["現在の時刻を返す"],
    #   "引数": {},
    #   "戻り値": {"result": "時刻(ミリ秒)"}
    # }
    def __call__(self):
        return self.now


# {
#   "責務": {"FakeSocket": "決めた順に通知を返す偽の接続"},
#   "フィールド": {
#     "clock": "偽の時計",
#     "script": "返す内容",
#     "fail_send": "送信の失敗",
#     "sent": "送った要求"
#   }
# }
class FakeSocket:
    """(T0からの受信のミリ秒, 通知か例外)の順に返す偽の接続。使い切ったら無言になる。"""

    # {
    #   "責務": {"__init__": "返す内容を設定する"},
    #   "処理": ["返す内容を設定する"],
    #   "引数": {
    #     "clock": "偽の時計",
    #     "script": "(受信のミリ秒, 通知か例外)の一覧",
    #     "fail_send": "Trueなら送信を失敗にする"
    #   },
    #   "戻り値": []
    # }
    def __init__(self, clock, script, fail_send=False):
        self.clock = clock
        self.script = list(script)
        self.fail_send = fail_send
        self.sent = []

    # {
    #   "責務": {"__aenter__": "接続を開始する"},
    #   "処理": ["接続を開始する"],
    #   "引数": {},
    #   "戻り値": {"result": "自身"}
    # }
    async def __aenter__(self):
        return self

    # {
    #   "責務": {"__aexit__": "接続を終える"},
    #   "処理": ["接続を終える"],
    #   "引数": {"exc": "例外の情報"},
    #   "戻り値": {"result": "False"}
    # }
    async def __aexit__(self, *exc):
        return False

    # {
    #   "責務": {"send": "送った要求を記録する"},
    #   "処理": ["送った要求を記録する"],
    #   "引数": {"text": "送る文字列"},
    #   "戻り値": []
    # }
    async def send(self, text):
        if self.fail_send:
            raise OSError("送信できません")
        self.sent.append(json.loads(text))

    # {
    #   "責務": {"recv": "時刻を進めて次の通知を返す"},
    #   "処理": ["時刻を進めて次の通知を返す"],
    #   "引数": {},
    #   "戻り値": {"result": "通知"}
    # }
    async def recv(self):
        # 実際の受信と同じく、他の処理へ順番を渡す
        await asyncio.sleep(0)
        if not self.script:
            await asyncio.sleep(10)
        offset, item = self.script.pop(0)
        self.clock.now = T0 + offset
        if isinstance(item, BaseException):
            raise item
        return item


# {
#   "責務": {"store": "テスト用の保存先を開く"},
#   "処理": ["テスト用の保存先を開く"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": {"result": "BookStore"}
# }
@pytest.fixture
def store(tmp_path):
    with BookStore(tmp_path / "book.sqlite3") as opened:
        yield opened


# {
#   "責務": {"saved": "保存した行を読み出す"},
#   "処理": ["保存した行を読み出す"],
#   "引数": {"store": "保存先", "source": "取得元", "symbol": "銘柄"},
#   "戻り値": {"result": "行の一覧"}
# }
def saved(store, source="gmo_crypto", symbol="BTC"):
    return store.rows(source, symbol, 0, 10**15)


# {
#   "責務": {"run_stream": "偽の接続で受信を実行する"},
#   "処理": ["偽の接続で受信を実行する"],
#   "引数": {
#     "store": "保存先",
#     "clock": "偽の時計",
#     "sockets": "順に使う偽の接続",
#     "source": "取得元",
#     "commands": "購読の要求",
#     "parse": "通知の解析の関数",
#     "on_pause": "再接続の待ちの時に呼ぶ関数",
#     "books": "集計。省略すると新しく作る",
#     "options": "record_book_streamに渡す追加の指定(記録中の約定の足など)"
#   },
#   "戻り値": {"result": "使った接続と再接続の待ちの一覧"}
# }
def run_stream(
    store,
    clock,
    sockets,
    *,
    source="gmo_crypto",
    commands=None,
    parse=parse_gmo_book,
    on_pause=None,
    books=None,
    recv_timeout_s=0.05,
    **options,
):
    """接続を順に使い、使い切った後の再接続の待ちで停止する。"""
    commands = gmo_subscriptions(SYMBOLS) if commands is None else commands
    books = BookAggregator(10, 30) if books is None else books
    connected, delays = [], []

    # {
    #   "責務": {"main_task": "停止まで受信し、残りの処理がないことを確かめる"},
    #   "処理": ["停止まで受信し、残りの処理がないことを、入力を与えて確かめる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    async def main_task():
        stop = asyncio.Event()

        # {
        #   "責務": {"connect": "次の偽の接続を返す"},
        #   "処理": ["次の偽の接続を返す"],
        #   "引数": {},
        #   "戻り値": {"result": "接続"}
        # }
        def connect():
            connected.append(sockets[len(connected)])
            return connected[-1]

        # {
        #   "責務": {"sleep": "再接続の待ちを記録し、使い切ったら停止する"},
        #   "処理": ["再接続の待ちを記録し、使い切ったら停止する"],
        #   "引数": {"seconds": "待ちの秒数"},
        #   "戻り値": []
        # }
        async def sleep(seconds):
            if seconds == 1.1:
                return
            delays.append(seconds)
            if on_pause:
                on_pause(len(connected))
            if len(connected) == len(sockets):
                stop.set()

        await record_book_stream(
            connect,
            source,
            commands,
            parse,
            books,
            store,
            stop,
            subscribe_interval_s=1.1,
            recv_timeout_s=recv_timeout_s,
            sleep=sleep,
            clock=clock,
            monotonic=lambda: (clock.now - T0) / 1000,
            **options,
        )
        # 購読を送る処理が残っていないこと
        assert len(asyncio.all_tasks()) == 1

    asyncio.run(asyncio.wait_for(main_task(), 5))
    return connected, delays


# {
#   "責務": {"test_messages_become_rows": "通知が行になって保存されることを確かめる"},
#   "処理": ["通知が行になって保存されることを、入力を与えて確かめる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_messages_become_rows(store):
    clock = Clock()
    socket = FakeSocket(
        clock,
        [
            (1000, gmo_board()),
            (2000, gmo_trade("7")),
            (11_000, gmo_board()),
            (12_000, gmo_trade()),
            (20_500, gmo_trade("9")),
            (21_000, closed()),
        ],
    )
    run_stream(store, clock, [socket])
    assert socket.sent == gmo_subscriptions(SYMBOLS)
    # 最初の板の区切りと、切れた区切りは保存しない
    [row] = saved(store)
    assert (row.ts_ms, row.bid, row.ask, row.buy_volume, row.trades) == (
        T0 + 20_000,
        100.0,
        101.0,
        0.5,
        1,
    )


# {
#   "責務": {"test_subscription_interval": "指定の間隔で購読することを確かめる"},
#   "処理": ["指定の間隔で購読することを、入力を与えて確かめる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_subscription_interval(store):
    clock = Clock()
    waits = []

    # {
    #   "責務": {"main_task": "1回の接続で受信する"},
    #   "処理": ["1回の接続で受信する"],
    #   "引数": {},
    #   "戻り値": []
    # }
    async def main_task():
        stop = asyncio.Event()

        # {
        #   "責務": {"sleep": "待ちを記録して停止する"},
        #   "処理": ["待ちを記録して停止する"],
        #   "引数": {"seconds": "待ちの秒数"},
        #   "戻り値": []
        # }
        async def sleep(seconds):
            waits.append(seconds)
            if seconds != 0.05:
                stop.set()

        socket = FakeSocket(clock, [(1, bf_board(100.0)), (2, closed())])
        await record_book_stream(
            lambda: socket,
            "bitflyer",
            bitflyer_subscriptions(PRODUCTS),
            parse_bitflyer_book,
            BookAggregator(10, 30),
            store,
            stop,
            subscribe_interval_s=0.05,
            recv_timeout_s=0.05,
            sleep=sleep,
            clock=clock,
        )
        assert socket.sent == bitflyer_subscriptions(PRODUCTS)

    asyncio.run(asyncio.wait_for(main_task(), 5))
    assert waits == [0.05, 0.05, 0.05, 1]


# {
#   "責務": {
#     "test_reconnect_does_not_use_the_old_board": "接続し直した後に前の板を使わないことを確かめる"
#   },
#   "処理": ["接続し直した後に前の板を使わないことを、入力を与えて確かめる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_reconnect_does_not_use_the_old_board(store):
    clock = Clock()
    first = FakeSocket(
        clock,
        [
            (1000, bf_board(150.0)),
            (11_000, bf_board(150.0)),
            (20_500, bf_board(150.0)),
            (21_000, closed()),
        ],
    )
    second = FakeSocket(
        clock,
        [
            (21_000, bf_board(110.0, snapshot=False)),
            (31_000, bf_board(120.0, snapshot=False)),
            (32_000, bf_board(130.0)),
            (41_000, bf_board(130.0)),
            (50_500, bf_board(130.0)),
            (51_000, closed()),
        ],
    )
    connected, delays = run_stream(
        store,
        clock,
        [first, second],
        source="bitflyer",
        commands=bitflyer_subscriptions(PRODUCTS),
        parse=parse_bitflyer_book,
    )
    assert len(connected) == 2
    # 切れる前に終わった区切りは保存し、接続し直した後は新しい全体の板からの行だけにする
    rows = saved(store, "bitflyer", "BTC_JPY")
    assert [(r.ts_ms - T0, r.bid, r.bid_depth10) for r in rows] == [
        (20_000, 150.0, 1.0),
        (50_000, 130.0, 1.0),
    ]


# {
#   "責務": {
#     "test_buckets_cut_by_the_disconnect_are_discarded":
#       "切れた区切りと、接続し直して最初の板を受け取った区切りを保存しないことを確かめる"
#   },
#   "処理": ["区切りの途中で切って接続し直し、保存された行を調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_buckets_cut_by_the_disconnect_are_discarded(store):
    clock = Clock()
    first = FakeSocket(
        clock,
        [(1000, gmo_board()), (11_000, gmo_board()), (21_000, gmo_board()), (25_000, closed())],
    )
    second = FakeSocket(
        clock,
        [
            (46_000, gmo_board(200)),
            (51_000, gmo_board(300)),
            (60_500, gmo_board(300)),
            (61_000, closed()),
        ],
    )

    # {
    #   "責務": {"on_pause": "再接続の時刻を進める"},
    #   "処理": ["1回目の切断の後は、45秒の時点にする"],
    #   "引数": {"connections": "接続の回数"},
    #   "戻り値": []
    # }
    def on_pause(connections):
        if connections == 1:
            clock.now = T0 + 45_000

    run_stream(store, clock, [first, second], on_pause=on_pause)
    # 切れた区切り(30秒)と接続し直した区切り(50秒)は、約定が欠けるため保存しない
    assert [(r.ts_ms - T0, r.bid) for r in saved(store)] == [(20_000, 100.0), (60_000, 300.0)]


# {
#   "責務": {
#     "test_bucket_ending_while_closing_is_not_saved":
#       "切れた接続を閉じる間に終わった区切りを保存しないことを確かめる"
#   },
#   "処理": [
#     "区切りの途中で切れ、閉じる間に定期の確認が区切りを閉じる接続を使う",
#     "保存された行を調べる"
#   ],
#   "引数": {"store": "保存先", "failure": "切れ方"},
#   "戻り値": []
# }
@pytest.mark.parametrize("failure", [closed(), GMO_ERROR], ids=["closed", "refused"])
def test_bucket_ending_while_closing_is_not_saved(store, failure):
    clock = Clock()
    books = BookAggregator(10, 30)

    # {
    #   "責務": {"SlowClose": "閉じるのに時間がかかる偽の接続"},
    #   "フィールド": {}
    # }
    class SlowClose(FakeSocket):
        # {
        #   "責務": {"__aexit__": "閉じる間に区切りが終わり、定期の確認が動いたことにする"},
        #   "処理": ["時刻を進めて、集計の区切りを閉じる"],
        #   "引数": {"exc": "例外の情報"},
        #   "戻り値": {"result": "False"}
        # }
        async def __aexit__(self, *exc):
            self.clock.now = T0 + 31_000
            books.flush(self.clock.now)
            return False

    script = [(1000, gmo_board()), (11_000, gmo_board()), (21_000, gmo_board())]
    first = SlowClose(clock, script + [(29_000, failure)])
    second = FakeSocket(clock, [(32_000, gmo_board()), (33_000, closed())])
    run_stream(store, clock, [first, second], books=books)
    assert [r.ts_ms - T0 for r in saved(store)] == [20_000]


# {
#   "責務": {
#     "test_silent_loss_saves_nothing_after_the_last_message":
#       "無言で切れた接続の、最後の受信の後に終わった区切りを保存しないことを確かめる"
#   },
#   "処理": [
#     "無言の間に定期の確認が区切りを閉じ、他の取得元は受信を続ける",
#     "時間切れの後に、取得元ごとの行を調べる"
#   ],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_silent_loss_saves_nothing_after_the_last_message(store):
    clock = Clock()
    books = BookAggregator(10, 30)
    other = BoardUpdate("bitflyer", "BTC_JPY", ((100.0, 1.0),), ((101.0, 1.0),), True)
    kept = []

    # {
    #   "責務": {"Silent": "通知を返し終えると、無言になる偽の接続"},
    #   "フィールド": {}
    # }
    class Silent(FakeSocket):
        # {
        #   "責務": {"recv": "通知を返す。なくなったら時刻を進めて無言になる"},
        #   "処理": ["残りがなければ、他の取得元の受信と定期の確認を進める", "通知を返す"],
        #   "引数": {},
        #   "戻り値": {"result": "通知"}
        # }
        async def recv(self):
            if not self.script:
                books.accept(other, T0 + 12_000)
                books.accept(other, T0 + 21_000)
                books.flush(T0 + 31_000)
                kept.extend(books.confirm("bitflyer", T0 + 31_000))
                self.clock.now = T0 + 31_000
            return await super().recv()

    first = Silent(clock, [(1000, gmo_board()), (11_000, gmo_board())])
    # 接続し直した後の受信で、切れる前の行が返らないことも確かめる
    second = FakeSocket(clock, [(32_000, gmo_board()), (33_000, closed())])
    run_stream(store, clock, [first, second], books=books)
    assert saved(store) == []
    assert [r.ts_ms - T0 for r in kept] == [30_000]


# {
#   "責務": {
#     "test_reconnects_when_subscription_fails": "購読の送信の失敗で接続し直すことを確かめる"
#   },
#   "処理": ["購読の送信の失敗で接続し直すことを、入力を与えて確かめる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_reconnects_when_subscription_fails(store):
    clock = Clock()
    broken = FakeSocket(clock, [(1000, gmo_board())] * 100, fail_send=True)
    second = FakeSocket(clock, [(2000, closed())])
    connected, delays = run_stream(store, clock, [broken, second])
    assert len(connected) == 2
    assert broken.script  # 受信を使い切る前に接続し直す
    assert second.sent == gmo_subscriptions(SYMBOLS)


# {
#   "責務": {
#     "test_silent_connection_reconnects_with_growing_delays":
#       "無言の接続を、待ちを倍にして接続し直すことを確かめる"
#   },
#   "処理": ["無言の接続を、待ちを倍にして接続し直すことを、入力を与えて確かめる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_silent_connection_reconnects_with_growing_delays(store):
    clock = Clock()
    sockets = [FakeSocket(clock, []), FakeSocket(clock, []), FakeSocket(clock, [(1, closed())])]
    connected, delays = run_stream(store, clock, sockets)
    assert len(connected) == 3
    assert delays == [1, 2, 4]


# {
#   "責務": {"test_stop_ends_without_another_connection": "停止の指示で終わることを確かめる"},
#   "処理": ["停止の指示で終わることを、入力を与えて確かめる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_stop_ends_without_another_connection(store):
    clock = Clock()

    # {
    #   "責務": {"main_task": "受信の中で停止して、終了を確かめる"},
    #   "処理": ["受信の中で停止して、終了を確かめる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    async def main_task():
        stop = asyncio.Event()
        connections = []

        # {
        #   "責務": {"StoppingSocket": "1通を受信すると停止を指示する偽の接続"},
        #   "フィールド": {}
        # }
        class StoppingSocket(FakeSocket):
            # {
            #   "責務": {"recv": "通知を返して停止を指示する"},
            #   "処理": ["通知を返して停止を指示する"],
            #   "引数": {},
            #   "戻り値": {"result": "通知"}
            # }
            async def recv(self):
                message = await super().recv()
                stop.set()
                return message

        # {
        #   "責務": {"connect": "接続を数えて返す"},
        #   "処理": ["接続を数えて返す"],
        #   "引数": {},
        #   "戻り値": {"result": "接続"}
        # }
        def connect():
            connections.append(1)
            return StoppingSocket(clock, [(1, gmo_board())])

        await record_book_stream(
            connect,
            "gmo_crypto",
            gmo_subscriptions(SYMBOLS),
            parse_gmo_book,
            BookAggregator(10, 30),
            store,
            stop,
            subscribe_interval_s=60,
            clock=clock,
        )
        assert connections == [1]
        assert len(asyncio.all_tasks()) == 1

    asyncio.run(asyncio.wait_for(main_task(), 5))


# {
#   "責務": {
#     "test_broken_message_does_not_stop_other_symbols":
#       "壊れた通知が他の銘柄の記録を止めないことを確かめる"
#   },
#   "処理": ["壊れた通知を混ぜて、接続が続き、他の銘柄の行が保存されるか調べる"],
#   "引数": {"store": "保存先", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_broken_message_does_not_stop_other_symbols(store, caplog):
    clock = Clock()
    script = [(1000, gmo_board(symbol="ETH"))]
    script += [(2000, "{broken"), (2001, "[]")] * 20
    script += [(11_000, gmo_board(symbol="ETH")), (13_000, gmo_trade(symbol="ETH"))]
    script += [(21_000, gmo_board(symbol="ETH")), (22_000, closed())]
    connected, _ = run_stream(store, clock, [FakeSocket(clock, script)])
    assert len(connected) == 1
    assert [r.trades for r in saved(store, symbol="ETH")] == [1]
    ignored = [r for r in caplog.records if "無視" in r.getMessage()]
    assert len(ignored) == 1


# {
#   "責務": {"Beats": "実データがなく心拍だけが届く接続を作る"},
#   "フィールド": {},
#   "処理": ["心拍を無言になるまで返し続ける"],
#   "引数": {},
#   "戻り値": []
# }
class Beats(FakeSocket):
    # {
    #   "責務": {"recv": "心拍を返す"},
    #   "処理": ["少し待ってから心拍を返す"],
    #   "引数": {},
    #   "戻り値": {"result": "心拍"}
    # }
    async def recv(self):
        await asyncio.sleep(0.01)
        return '{"command": "heartbeat"}'


# {
#   "責務": {
#     "test_heartbeats_alone_do_not_keep_the_connection":
#       "心拍だけの接続は、実データが無言の時間を超えたら接続し直すことを確かめる"
#   },
#   "処理": ["心拍だけの接続の後に、接続し直して待ちが増えるか調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_heartbeats_alone_do_not_keep_the_connection(store):
    clock = Clock()
    connected, delays = run_stream(
        store, clock, [Beats(clock, []), FakeSocket(clock, [(1, closed())])], recv_timeout_s=0.3
    )
    assert len(connected) == 2
    assert delays == [1, 2]


# {
#   "責務": {"refused": "板を受け取った直後に、失敗の応答が届く接続を作る"},
#   "処理": ["正しい通知の後に失敗の応答を返し、その後にも通知を残す"],
#   "引数": {"clock": "偽の時計", "offset": "受信のミリ秒"},
#   "戻り値": {"socket": "偽の接続"}
# }
def refused(clock, offset):
    return FakeSocket(clock, [(offset, gmo_board()), (offset, GMO_ERROR), (offset, gmo_board(999))])


# {
#   "責務": {"errors": "ERRORのログを取り出す"},
#   "処理": ["水準がERRORの記録を選ぶ"],
#   "引数": {"caplog": "ログの記録"},
#   "戻り値": {"records": "ERRORの記録の一覧"}
# }
def errors(caplog):
    return [r for r in caplog.records if r.levelno == logging.ERROR]


# {
#   "責務": {
#     "test_error_response_reconnects_and_resubscribes":
#       "失敗の応答で接続し直し、購読し直すことを確かめる"
#   },
#   "処理": ["取得元ごとに失敗の応答を返し、次の接続の購読と、残った通知を調べる"],
#   "引数": {
#     "store": "保存先", "source": "取得元", "parse": "解析の関数",
#     "commands": "購読の要求", "error": "失敗の応答"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("source", "parse", "commands", "error"),
    [
        ("gmo_crypto", parse_gmo_book, gmo_subscriptions(SYMBOLS), GMO_ERROR),
        ("bitflyer", parse_bitflyer_book, bitflyer_subscriptions(PRODUCTS), BF_ERROR),
    ],
)
def test_error_response_reconnects_and_resubscribes(store, source, parse, commands, error):
    clock = Clock()
    first = FakeSocket(clock, [(1000, error), (1001, error)])
    second = FakeSocket(clock, [(2000, closed())])
    connected, delays = run_stream(
        store, clock, [first, second], source=source, parse=parse, commands=commands
    )
    assert len(connected) == 2
    assert len(first.script) == 1
    assert second.sent == commands
    assert delays == [1, 2]


# {
#   "責務": {
#     "test_error_response_resets_the_source":
#       "失敗の応答で接続し直す時に、板を捨てることを確かめる"
#   },
#   "処理": ["失敗の応答の後の接続で差分だけを返し、前の板の行がないか調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_error_response_resets_the_source(store):
    clock = Clock()
    first = FakeSocket(
        clock,
        [
            (1000, bf_board(150.0)),
            (11_000, bf_board(150.0)),
            (20_200, bf_board(150.0)),
            (20_500, BF_ERROR),
        ],
    )
    second = FakeSocket(clock, [(31_000, bf_board(110.0, snapshot=False)), (41_000, closed())])
    run_stream(
        store,
        clock,
        [first, second],
        source="bitflyer",
        commands=bitflyer_subscriptions(PRODUCTS),
        parse=parse_bitflyer_book,
    )
    # 区切りの後に正しい通知を受けてから断られた区切りは保存する
    assert [r.ts_ms - T0 for r in saved(store, "bitflyer", "BTC_JPY")] == [20_000]


# {
#   "責務": {
#     "test_three_refused_connections_then_stay_open":
#       "失敗の応答が3回続いた次の接続は、保ったまま記録することを確かめる"
#   },
#   "処理": [
#     "良い通知の後に失敗の応答を返す接続を3回続ける",
#     "4回目の接続で失敗の応答の後も行が保存され、待ちとERRORのログが決まりどおりか調べる"
#   ],
#   "引数": {"store": "保存先", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_three_refused_connections_then_stay_open(store, caplog):
    clock = Clock()
    tolerated = FakeSocket(
        clock,
        [
            (31_000, GMO_ERROR),
            (31_000, gmo_board()),
            (35_000, GMO_ERROR),
            (41_000, gmo_board()),
            (51_000, gmo_board()),
            (52_000, closed()),
        ],
    )
    sockets = [refused(clock, 1000), refused(clock, 2000), refused(clock, 3000), tolerated]
    connected, delays = run_stream(store, clock, sockets)
    assert len(connected) == 4
    assert all(len(socket.script) == 1 for socket in sockets[:3])
    assert tolerated.script == []
    # 途中の良い通知で、待ちは1秒に戻らない。保った接続の切断の後は、普通の待ちに戻る
    assert delays == [1, 2, 4, 1]
    assert [r.ts_ms - T0 for r in saved(store)] == [50_000]
    assert len(errors(caplog)) == 1


# {
#   "責務": {
#     "test_refusal_error_log_is_throttled":
#       "ERRORのログを10分に1回までにすることを確かめる"
#   },
#   "処理": ["保った接続で、時間を空けて失敗の応答を返し、ERRORの数を調べる"],
#   "引数": {"store": "保存先", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_refusal_error_log_is_throttled(store, caplog):
    clock = Clock()
    times = (10_000, 300_000, 609_999, 610_000, 700_000, 1_210_000)
    tolerated = FakeSocket(clock, [(t, GMO_ERROR) for t in times] + [(1_210_001, closed())])
    sockets = [refused(clock, 1000), refused(clock, 2000), refused(clock, 3000), tolerated]
    run_stream(store, clock, sockets)
    assert tolerated.script == []
    # 10秒、610秒、1210秒の3回
    assert len(errors(caplog)) == 3


# {
#   "責務": {
#     "test_refusal_count_returns_after_ten_clean_minutes":
#       "失敗の応答がない接続が10分続くと、回数が0に戻ることを確かめる"
#   },
#   "処理": [
#     "3回断られた後の接続を、条件を変えて動かす",
#     "次の接続の失敗の応答で、接続し直すかを調べる"
#   ],
#   "引数": {
#     "store": "保存先", "script": "4回目の接続の(受信のミリ秒, 通知)の一覧",
#     "next_error": "5回目の接続の失敗の応答を受け取るミリ秒",
#     "returns": "回数が0に戻り、次の失敗の応答で接続し直すならTrue"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("script", "next_error", "returns"),
    [
        # 失敗の応答がないまま、ちょうど10分で切れた
        ([(10_000, "board"), (603_000, "closed")], 603_500, True),
        # 10分に足りない
        ([(10_000, "board"), (602_999, "closed")], 603_500, False),
        # 接続を保った場合は、最後の失敗の応答から数える
        ([(10_000, "error"), (610_000, "closed")], 610_500, True),
        ([(10_000, "error"), (609_999, "closed")], 610_500, False),
    ],
)
def test_refusal_count_returns_after_ten_clean_minutes(store, script, next_error, returns):
    clock = Clock()
    items = {"board": gmo_board(), "error": GMO_ERROR, "closed": closed()}
    fourth = FakeSocket(clock, [(offset, items[name]) for offset, name in script])
    fifth = FakeSocket(clock, [(next_error, GMO_ERROR), (next_error + 1, closed())])
    sockets = [refused(clock, 1000), refused(clock, 2000), refused(clock, 3000), fourth, fifth]

    # {
    #   "責務": {"on_pause": "4回目の接続を3秒の時点で始める"},
    #   "処理": ["3回目の切断の後の時刻を決める"],
    #   "引数": {"connections": "接続の回数"},
    #   "戻り値": []
    # }
    def on_pause(connections):
        if connections == 3:
            clock.now = T0 + 3000

    run_stream(store, clock, sockets, on_pause=on_pause)
    assert len(fifth.script) == (1 if returns else 0)


# {
#   "責務": {
#     "test_error_after_ten_clean_minutes_reconnects":
#       "保った接続が10分正常なら、同じ接続の次の失敗の応答で接続し直すことを確かめる"
#   },
#   "処理": ["正常に10分動いた接続に失敗の応答を返し、接続し直しと待ちを調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_error_after_ten_clean_minutes_reconnects(store):
    clock = Clock()
    fourth = FakeSocket(clock, [(10_000, gmo_board()), (700_000, GMO_ERROR), (700_001, closed())])
    fifth = FakeSocket(clock, [(700_002, closed())])
    sockets = [refused(clock, 1000), refused(clock, 2000), refused(clock, 3000), fourth, fifth]
    connected, delays = run_stream(store, clock, sockets)
    assert len(connected) == 5
    assert len(fourth.script) == 1
    assert delays[:3] == [1, 2, 4]


# {
#   "責務": {
#     "test_kept_connection_retries_a_later_refusal":
#       "接続を保った後も、10分正常なら次の失敗の応答で接続し直すことを確かめる"
#   },
#   "処理": [
#     "保った接続で失敗の応答の後、間隔を変えて次の失敗の応答を返す",
#     "接続し直すかを、残った通知で調べる"
#   ],
#   "引数": {
#     "store": "保存先",
#     "second_ms": "2回目の失敗の応答の時刻",
#     "retried": "接続し直すならTrue"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(("second_ms", "retried"), [(609_999, False), (610_000, True)])
def test_kept_connection_retries_a_later_refusal(store, second_ms, retried):
    clock = Clock()
    fourth = FakeSocket(
        clock, [(10_000, GMO_ERROR), (second_ms, GMO_ERROR), (second_ms + 1, closed())]
    )
    fifth = FakeSocket(clock, [(second_ms + 2, closed())])
    sockets = [refused(clock, 1000), refused(clock, 2000), refused(clock, 3000), fourth, fifth]
    run_stream(store, clock, sockets)
    assert len(fourth.script) == (1 if retried else 0)


# {
#   "責務": {
#     "test_failed_connections_do_not_count_as_clean_time":
#       "接続できない時間は、正常に動いた時間に数えないことを確かめる"
#   },
#   "処理": ["断られた後に接続の失敗を長く挟み、次の失敗の応答で接続を保つか調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_failed_connections_do_not_count_as_clean_time(store):
    clock = Clock()

    # {
    #   "責務": {"Unreachable": "接続の開始に失敗する偽の接続"},
    #   "フィールド": {}
    # }
    class Unreachable(FakeSocket):
        # {
        #   "責務": {"__aenter__": "時刻を進めて、接続に失敗する"},
        #   "処理": ["長い時間を進めて、OSErrorを送出する"],
        #   "引数": {},
        #   "戻り値": [],
        #   "エラー": {"OSError": "常に"}
        # }
        async def __aenter__(self):
            self.clock.now += 700_000
            raise OSError("接続できません")

    fourth = FakeSocket(clock, [(3000, gmo_board()), (4000, closed())])
    sixth = FakeSocket(clock, [(2_000_000, GMO_ERROR), (2_000_001, closed())])
    sockets = [refused(clock, 1000), refused(clock, 2000), refused(clock, 3000), fourth]
    sockets += [Unreachable(clock, []), Unreachable(clock, []), sixth]
    run_stream(store, clock, sockets)
    assert sixth.script == []


# {
#   "責務": {
#     "test_silence_keeps_the_floor_set_by_a_refusal":
#       "失敗の応答で決めた待ちの下限が、無言の切断で1秒に戻らないことを確かめる"
#   },
#   "処理": [
#     "2回断られた接続の後に、実データのない接続を無言にする",
#     "無言の切断の待ちが、直前の下限(2秒)より短くならず倍になるか調べる"
#   ],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_silence_keeps_the_floor_set_by_a_refusal(store):
    clock = Clock()
    silent = Beats(clock, [])
    sockets = [
        refused(clock, 1000),
        refused(clock, 2000),
        silent,
        FakeSocket(clock, [(1, closed())]),
    ]
    connected, delays = run_stream(store, clock, sockets, recv_timeout_s=0.3)
    assert len(connected) == 4
    # 1回目の断りは1秒、2回目は2秒。無言の切断はその倍を待つ
    assert delays == [1, 2, 4, 8]


# {
#   "責務": {"test_storage_failure_stops": "保存の失敗を送出することを確かめる"},
#   "処理": ["保存の失敗を送出することを、入力を与えて確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_storage_failure_stops():
    clock = Clock()

    # {
    #   "責務": {"BrokenStore": "行の保存に失敗する保存先"},
    #   "フィールド": {}
    # }
    class BrokenStore:
        # {
        #   "責務": {"insert": "行があれば失敗する"},
        #   "処理": ["行があれば失敗する"],
        #   "引数": {"rows": "保存する行"},
        #   "戻り値": {"result": "件数の0"}
        # }
        def insert(self, rows):
            if rows:
                raise sqlite3.OperationalError("disk I/O error")
            return 0

    socket = FakeSocket(clock, [(1000, gmo_board()), (11_000, gmo_board()), (21_000, gmo_board())])
    with pytest.raises(sqlite3.OperationalError):
        run_stream(BrokenStore(), clock, [socket])


# {
#   "責務": {
#     "test_flush_closes_quiet_buckets":
#       "受信がない間の区切りを定期の確認で閉じ、次の受信で保存することを確かめる"
#   },
#   "処理": [
#     "2通の後は無言の接続と、定期の確認を同時に動かす",
#     "無言の間は保存せず、後の受信で、間の区切りも保存されるか調べる"
#   ],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_flush_closes_quiet_buckets(store):
    clock = Clock()
    books = BookAggregator(10, 30)

    # {
    #   "責務": {"main_task": "受信と定期の確認を動かし、保存されたら停止する"},
    #   "処理": ["2通を受信してから定期の確認を始め、時刻が進んだ後に3通目を渡す"],
    #   "引数": {},
    #   "戻り値": []
    # }
    async def main_task():
        stop = asyncio.Event()
        later = asyncio.Event()
        waits = []

        # {
        #   "責務": {"Gated": "最後の通知を、指示があるまで返さない偽の接続"},
        #   "フィールド": {}
        # }
        class Gated(FakeSocket):
            # {
            #   "責務": {"recv": "最後の通知の前に指示を待つ"},
            #   "処理": ["残りが1通なら指示を待ち、通知を返す"],
            #   "引数": {},
            #   "戻り値": {"result": "通知"}
            # }
            async def recv(self):
                if len(self.script) == 1:
                    await later.wait()
                return await super().recv()

        # {
        #   "責務": {"sleep": "時刻を進め、35秒で3通目を許し、保存されたら停止する"},
        #   "処理": ["35秒より前は保存がないことを確かめて、時刻を進める"],
        #   "引数": {"seconds": "待ちの秒数"},
        #   "戻り値": []
        # }
        async def sleep(seconds):
            waits.append(seconds)
            if saved(store):
                stop.set()
                return
            if clock.now >= T0 + 35_000:
                later.set()
                await asyncio.sleep(0.001)
                return
            clock.now += 4000

        script = [(1000, gmo_board()), (11_000, gmo_board()), (35_500, gmo_board())]
        socket = Gated(clock, script)
        receiver = asyncio.create_task(
            record_book_stream(
                lambda: socket,
                "gmo_crypto",
                [],
                parse_gmo_book,
                books,
                store,
                stop,
                subscribe_interval_s=1.1,
                clock=clock,
            )
        )
        while clock.now != T0 + 11_000:
            await asyncio.sleep(0)
        await flush_books(books, stop, sleep=sleep, clock=clock)
        receiver.cancel()
        await asyncio.gather(receiver, return_exceptions=True)
        assert set(waits) == {1.0}

    asyncio.run(asyncio.wait_for(main_task(), 5))
    assert [r.ts_ms - T0 for r in saved(store)] == [20_000, 30_000]


# コマンド


# {
#   "責務": {"config_path": "保存先を作業フォルダにした設定を作る"},
#   "処理": ["保存先を作業フォルダにした設定を作る"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": {"result": "設定ファイル"}
# }
@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    for name in ("fx_trader", "book", "live_bars"):
        db = (tmp_path / "data" / f"{name}.sqlite3").as_posix()
        text = text.replace(f'"data/{name}.sqlite3"', json.dumps(db))
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


# {
#   "責務": {"test_second_book_recorder_exits_with_2": "二重起動が終了コード2になることを確かめる"},
#   "処理": ["二重起動が終了コード2になることを、入力を与えて確かめる"],
#   "引数": {"config_path": "テスト用の設定ファイル"},
#   "戻り値": []
# }
def test_second_book_recorder_exits_with_2(config_path):
    with single_instance(config_path.parent / "data" / "book.lock"):
        assert main(["--config", str(config_path), "record-book"]) == 2


# {
#   "責務": {
#     "test_book_recorder_runs_beside_the_quote_recorder":
#       "気配の記録と別のロックとファイルを使うことを確かめる"
#   },
#   "処理": ["気配の記録と別のロックとファイルを使うことを、入力を与えて確かめる"],
#   "引数": {"config_path": "テスト用の設定ファイル", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_book_recorder_runs_beside_the_quote_recorder(config_path, monkeypatch):
    logs = []

    # {
    #   "責務": {"stop_at_once": "すぐに停止の操作を起こす"},
    #   "処理": ["すぐに停止の操作を起こす"],
    #   "引数": {"context": "実行の情報"},
    #   "戻り値": []
    # }
    async def stop_at_once(context):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_book_recorder", stop_at_once)
    monkeypatch.setattr(cli, "_setup_log", logs.append)
    data = config_path.parent / "data"
    with single_instance(data / "recorder.lock"):
        assert main(["--config", str(config_path), "record-book"]) == 0
    assert logs == [data / "logs" / "book.log"]
    assert (data / "book.pid").read_text(encoding="ascii").isdigit()
    assert not (data / "recorder.pid").exists()


# {
#   "責務": {"test_book_recorder_restarts_after_failure": "失敗の後に再開することを確かめる"},
#   "処理": ["失敗の後に再開することを、入力を与えて確かめる"],
#   "引数": {
#     "config_path": "テスト用の設定ファイル",
#     "monkeypatch": "差し替えの道具",
#     "caplog": "ログの記録"
#   },
#   "戻り値": []
# }
def test_book_recorder_restarts_after_failure(config_path, monkeypatch, caplog):
    outcomes = [
        ExceptionGroup("失敗", [sqlite3.OperationalError("database is locked")]),
        OSError("disk"),
        None,
    ]
    waits = []

    # {
    #   "責務": {"fake_run": "決めた順に失敗か停止をする"},
    #   "処理": ["決めた順に失敗か停止をする"],
    #   "引数": {"context": "実行の情報"},
    #   "戻り値": []
    # }
    async def fake_run(context):
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_book_recorder", fake_run)
    monkeypatch.setattr(cli, "_setup_log", lambda path: None)
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    assert main(["--config", str(config_path), "record-book"]) == 0
    assert outcomes == []
    assert waits == [1, 2]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 2 and errors[0].exc_info


# {
#   "責務": {"test_book_recorder_wiring": "2つの接続の指定と共有する状態を確かめる"},
#   "処理": ["2つの接続の指定と共有する状態を確かめる"],
#   "引数": {"config_path": "テスト用の設定ファイル", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_book_recorder_wiring(config_path, monkeypatch):
    streams, watched, flushed, connections = [], [], [], []

    # {
    #   "責務": {"fake_stream": "受信の指定を記録する"},
    #   "処理": ["受信の指定を記録する"],
    #   "引数": {
    #     "connect": "接続を返す関数",
    #     "source": "取得元",
    #     "commands": "購読の要求",
    #     "parse": "通知の解析の関数",
    #     "books": "集計",
    #     "store": "保存先",
    #     "stop": "停止の指示",
    #     "options": "接続の指定"
    #   },
    #   "戻り値": []
    # }
    async def fake_stream(connect, source, commands, parse, books, store, stop, **options):
        connect()
        streams.append((source, commands, parse, books, store, options))

    # {
    #   "責務": {"fake_flush": "定期の確認の指定を記録する"},
    #   "処理": ["定期の確認の指定を記録する"],
    #   "引数": {"books": "集計", "stop": "停止の指示"},
    #   "戻り値": []
    # }
    async def fake_flush(books, stop):
        flushed.append(books)

    # {
    #   "責務": {"fake_watch": "監視の指定を記録する"},
    #   "処理": ["監視の指定を記録する"],
    #   "引数": {"books": "集計", "expected": "監視する銘柄", "stop": "停止の指示"},
    #   "戻り値": []
    # }
    async def fake_watch(books, expected, stop):
        watched.append((books, expected))

    monkeypatch.setattr(cli, "record_book_stream", fake_stream)
    monkeypatch.setattr(cli, "flush_books", fake_flush)
    monkeypatch.setattr(cli, "watch_stale", fake_watch)
    monkeypatch.setattr(
        cli.websockets, "connect", lambda url, **options: connections.append((url, options))
    )
    monkeypatch.setattr(cli, "_setup_log", lambda path: None)
    # 呼び出しの形が違う場合に、再開を繰り返さず失敗にする
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: pytest.fail("記録が失敗しました"))
    assert main(["--config", str(config_path), "record-book"]) == 0

    config = cli.load_config(config_path)
    gmo_stream, bf_stream = streams
    assert gmo_stream[:3] == (
        "gmo_crypto",
        gmo_subscriptions(config.gmo_crypto_symbols),
        parse_gmo_book,
    )
    assert bf_stream[:3] == (
        "bitflyer",
        bitflyer_subscriptions(config.bitflyer_products),
        parse_bitflyer_book,
    )
    gmo_live, bf_live = (stream[5].pop("live") for stream in streams)
    gmo_sink, bf_sink = (stream[5].pop("live_sink") for stream in streams)
    assert gmo_stream[5] == {"subscribe_interval_s": 1.1}
    assert bf_stream[5] == {"subscribe_interval_s": 0.05}
    # 2つの接続は、同じ記録中の約定の足の集計と書き込みを使う
    assert isinstance(gmo_live, LiveBarBuilder) and gmo_live is bf_live
    assert isinstance(gmo_sink.__self__, LiveBarWriter) and gmo_sink.__self__ is bf_sink.__self__
    # 約定の足の保存先は、最初の書き込みまで作らない
    assert not config.live_bar_db_path.exists()
    # 2つの接続は、同じ集計と保存先を使う
    assert gmo_stream[3] is bf_stream[3] is flushed[0] is watched[0][0]
    assert gmo_stream[4] is bf_stream[4]
    assert watched[0][1] == [("gmo_crypto", s) for s in config.gmo_crypto_symbols] + [
        ("bitflyer", s) for s in config.bitflyer_products
    ]
    assert [url for url, _ in connections] == [GMO_WS_URL, BITFLYER_WS_URL]
    assert all(options["user_agent_header"] == "fx-trader" for _, options in connections)
    # bitFlyerの板の全体は、既定の上限の1MiBを超えることがある
    assert connections[1][1]["max_size"] >= 8 * 1024 * 1024
    assert config.book_db_path.exists()
    assert not config.db_path.exists()


# 停止のスクリプト


# {
#   "責務": {
#     "test_stop_scripts_match_only_their_own_recorder":
#       "停止のスクリプトが、自分の記録の処理だけを選ぶことを確かめる"
#   },
#   "処理": [
#     "スクリプトの照合の式と処理番号のファイルを読む",
#     "2つの記録の起動の指定に当てて、選ぶ対象を調べる"
#   ],
#   "引数": {
#     "script": "スクリプトの名前", "pid": "処理番号のファイル", "command": "対象のコマンド"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("script", "pid", "command"),
    [
        ("stop-recorder.ps1", "data/recorder.pid", "record"),
        ("stop-book-recorder.ps1", "data/book.pid", "record-book"),
    ],
)
def test_stop_scripts_match_only_their_own_recorder(script, pid, command):
    text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
    assert f'"$root/{pid}"' in text
    [pattern] = re.findall(r"CommandLine -match '([^']+)'", text)
    starts = ('"E:/app/.venv/Scripts/python.exe" ', "pythonw.exe ")
    for start in starts:
        for other in ("record", "record-book", "backfill", "record-books"):
            line = f"{start}-m fx_trader {other}"
            # PowerShellの-matchは、大文字と小文字を区別しない
            assert bool(re.search(pattern, line, re.IGNORECASE)) == (other == command), line
    assert "Stop-Process -Id $id" in text
