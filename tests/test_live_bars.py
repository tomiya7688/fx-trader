import json
import logging
import sqlite3
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from test_book_recorder import T0, Clock, FakeSocket, closed, gmo_board, run_stream, saved

from fx_trader.book_storage import BookStore
from fx_trader.live_bars import (
    LIVE_GRACE_MS,
    LIVE_QUIET_MINUTES,
    LiveBarBuilder,
    LiveBarStore,
    LiveBarWriter,
    LiveMinute,
)
from fx_trader.models import MINUTE_MS, Execution
from fx_trader.sources.bitflyer import executions_to_bars
from fx_trader.sources.book_feeds import Trade, parse_bitflyer_book, parse_gmo_book

BF = ("bitflyer", "BTC_JPY")
# 分の開始。T0は分の境目
M = T0 + 10 * MINUTE_MS


# {
#   "責務": {"iso": "UTCのミリ秒を、取引先の日時の文字列にする"},
#   "処理": ["Zの付いたISO形式にする"],
#   "引数": {"ts_ms": "UTCのミリ秒"},
#   "戻り値": {"text": "日時の文字列"}
# }
def iso(ts_ms):
    text = datetime.fromtimestamp(ts_ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")
    return text[:-3] + "Z"


# {
#   "責務": {"bf_trades": "bitFlyerの約定の通知を作る"},
#   "処理": ["(番号, 時刻, 価格, 数量)ごとに要素を作る"],
#   "引数": {"items": "(番号, 時刻のミリ秒, 価格, 数量)の一覧"},
#   "戻り値": {"message": "JSONの文字列"}
# }
def bf_trades(items):
    content = [
        {"id": exec_id, "side": "BUY", "price": price, "size": size, "exec_date": iso(ts)}
        for exec_id, ts, price, size in items
    ]
    channel = {"channel": "lightning_executions_BTC_JPY", "message": content}
    return json.dumps({"jsonrpc": "2.0", "method": "channelMessage", "params": channel})


# {
#   "責務": {"gmo_timed_trade": "時刻の付いたGMOコインの約定の通知を作る"},
#   "処理": ["時刻があれば付ける"],
#   "引数": {"ts_ms": "時刻のミリ秒。Noneは付けない", "price": "価格", "symbol": "銘柄"},
#   "戻り値": {"message": "JSONの文字列"}
# }
def gmo_timed_trade(ts_ms, price="100", symbol="BTC"):
    payload = {"channel": "trades", "symbol": symbol, "side": "BUY", "price": price, "size": "1"}
    if ts_ms is not None:
        payload["timestamp"] = iso(ts_ms)
    return json.dumps(payload)


# {
#   "責務": {"trade": "記録中の約定を1件作る"},
#   "処理": ["bitFlyerのBTC_JPYの約定にする"],
#   "引数": {"ts_ms": "取引先の時刻", "price": "価格", "trade_id": "番号", "size": "数量"},
#   "戻り値": {"trade": "約定"}
# }
def trade(ts_ms, price=100.0, trade_id="", size=1.0):
    return Trade(*BF, "BUY", price, size, ts_ms=ts_ms, trade_id=trade_id)


# {
#   "責務": {"starts": "行の分の開始と、そろったかの組を返す"},
#   "処理": ["行ごとに組にする"],
#   "引数": {"rows": "LiveMinuteの一覧"},
#   "戻り値": {"pairs": "(分の開始, そろったか)の一覧"}
# }
def starts(rows):
    return [(row.start_ms, row.complete) for row in rows]


# {
#   "責務": {
#     "test_trade_time_and_id_are_parsed": "約定の時刻と番号を、取引先の値から読むことを確かめる"
#   },
#   "処理": ["2つの取引先の通知を読み、時刻がない約定と読めない時刻も調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_trade_time_and_id_are_parsed():
    [found] = parse_bitflyer_book(bf_trades([(42, M + 1500, 10.0, 0.1)]))
    assert (found.ts_ms, found.trade_id) == (M + 1500, "42")
    [found] = parse_gmo_book(gmo_timed_trade(M + 2500))
    assert (found.ts_ms, found.trade_id) == (M + 2500, "")
    # 時刻がない約定と読めない時刻は、時刻なしにして板の記録を止めない
    assert parse_gmo_book(gmo_timed_trade(None))[0].ts_ms is None
    broken = json.loads(gmo_timed_trade(M))
    broken["timestamp"] = "not a time"
    assert parse_gmo_book(json.dumps(broken))[0].ts_ms is None
    # 以前の作り方の約定は、時刻なしで番号が空
    old = Trade(*BF, "BUY", 1.0, 1.0)
    assert (old.ts_ms, old.trade_id) == (None, "")


# {
#   "責務": {
#     "test_live_minute_matches_execution_bars":
#       "同じ約定から、executions_to_barsと同じ四本値の行を作ることを確かめる"
#   },
#   "処理": [
#     "前の分の約定で受信が始まったことにする",
#     "順不同で届く約定と、同じ番号の重複を渡す",
#     "分の終わりの3秒後の受信で確定した行を、過去の約定から作った足と比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_live_minute_matches_execution_bars():
    builder = LiveBarBuilder()
    builder.accept(trade(M - 30_000, trade_id="1"), M - 29_000)
    items = [(5, M + 5_000, 101.0, 0.2), (3, M + 1_000, 99.0, 0.1), (4, M + 1_000, 100.5, 0.3)]
    for exec_id, ts, price, size in items:
        for event in parse_bitflyer_book(bf_trades([(exec_id, ts, price, size)])):
            builder.accept(event, ts + 200)
    # 同じ番号は1回だけ数える
    builder.accept(trade(M + 5_000, 500.0, "5", 9.0), M + 6_000)
    [row] = builder.confirm("bitflyer", M + MINUTE_MS + LIVE_GRACE_MS)
    executions = [
        Execution(*BF, exec_id, ts, Decimal(str(price)), Decimal(str(size)))
        for exec_id, ts, price, size in items
    ]
    [bar] = executions_to_bars(executions)
    assert (row.start_ms, row.complete, row.trades) == (bar.start_ms, True, 3)
    assert (row.open, row.high, row.low, row.close) == tuple(
        float(value) for value in (bar.open, bar.high, bar.low, bar.close)
    )
    assert row.volume == pytest.approx(float(bar.volume))


# {
#   "責務": {
#     "test_live_minute_incomplete_before_first_trade":
#       "受信の後の最初の約定の分と、その前の分をそろった分にしないことを確かめる"
#   },
#   "処理": [
#     "分の途中と、分の開始ちょうどに最初の約定が届く場合を調べる",
#     "その次の分から、約定0件の分も含めて、そろった行になるか調べる",
#     "確定は分の終わりの3秒後からで、その1ミリ秒前は確定しないか調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.parametrize("arrival", [M + 10_000, M])
def test_live_minute_incomplete_before_first_trade(arrival):
    builder = LiveBarBuilder()
    builder.accept(trade(arrival - 100), arrival)
    first = M + MINUTE_MS
    assert builder.confirm("bitflyer", first + MINUTE_MS + LIVE_GRACE_MS - 1) == []
    rows = builder.confirm("bitflyer", first + 2 * MINUTE_MS + LIVE_GRACE_MS)
    assert starts(rows) == [(first, True), (first + MINUTE_MS, True)]
    # 約定0件の分も、値のない行として残す
    assert [row.trades for row in rows] == [0, 0]
    assert rows[0].open is None and rows[0].volume == 0.0
    # 他の取得元の受信では確定しない
    assert builder.confirm("gmo_crypto", first + 9 * MINUTE_MS) == []


# {
#   "責務": {
#     "test_live_minute_incomplete_after_reset":
#       "切断をまたぐ分を、そろった分にしないことを確かめる"
#   },
#   "処理": [
#     "受信を始めて1分を確定させ、次の分の途中で切断する",
#     "接続し直した後の最初の約定の分までは、行を作らないか調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_live_minute_incomplete_after_reset():
    builder = LiveBarBuilder()
    builder.accept(trade(M - 1_000), M - 500)
    builder.accept(trade(M + 2_000, 101.0), M + 2_100)
    assert starts(builder.confirm("bitflyer", M + MINUTE_MS + LIVE_GRACE_MS)) == [(M, True)]
    builder.accept(trade(M + MINUTE_MS + 20_000, 102.0), M + MINUTE_MS + 20_100)
    builder.reset("bitflyer")
    # 切断の後は、最初の約定が届くまで分を確定しない
    assert builder.confirm("bitflyer", M + 5 * MINUTE_MS) == []
    builder.accept(trade(M + 2 * MINUTE_MS + 5_000, 103.0), M + 2 * MINUTE_MS + 5_000)
    rows = builder.confirm("bitflyer", M + 4 * MINUTE_MS + LIVE_GRACE_MS)
    assert starts(rows) == [(M + 3 * MINUTE_MS, True)]


# {
#   "責務": {
#     "test_late_trade_marks_incomplete":
#       "確定の後に届いた約定の分を、そろっていない分に変え、戻さないことを確かめる"
#   },
#   "処理": [
#     "確定した分に遅れた約定を渡し、次の確定でそろっていない行が出るか調べる",
#     "保存先で、そろった行に戻らないか調べる",
#     "同じ番号の約定が遅れて届いても、変えないか調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_late_trade_marks_incomplete(tmp_path):
    builder = LiveBarBuilder()
    builder.accept(trade(M - 1_000, trade_id="1"), M - 500)
    builder.accept(trade(M + 2_000, 101.0, "2"), M + 2_100)
    confirmed = builder.confirm("bitflyer", M + MINUTE_MS + LIVE_GRACE_MS)
    assert starts(confirmed) == [(M, True)]
    # 同じ番号の約定が届き直しても、同じ約定なので変えない
    builder.accept(trade(M + 2_000, 101.0, "2"), M + MINUTE_MS + 5_000)
    assert builder.confirm("bitflyer", M + MINUTE_MS + 5_000) == []
    builder.accept(trade(M + 59_000, 105.0, "3"), M + MINUTE_MS + 6_000)
    [late] = builder.confirm("bitflyer", M + MINUTE_MS + 6_000)
    assert (late.start_ms, late.complete, late.trades, late.close) == (M, False, 2, 105.0)
    with LiveBarStore(tmp_path / "live.sqlite3") as store:
        assert store.upsert(confirmed) == 1
        store.upsert([late])
        # そろった行を後から書いても、そろっていない分のまま
        store.upsert(confirmed)
        [saved_row] = store.minutes(*BF, M, M + MINUTE_MS)
        assert saved_row.complete is False
    # 以後の確定でも、そろった分として出し直さない
    later = builder.confirm("bitflyer", M + 3 * MINUTE_MS + LIVE_GRACE_MS)
    assert starts(later) == [(M + MINUTE_MS, True), (M + 2 * MINUTE_MS, True)]


# {
#   "責務": {
#     "test_trade_without_time_marks_incomplete":
#       "時刻がない約定の分を、そろっていない分にすることを確かめる"
#   },
#   "処理": ["受信の時刻の分と3秒前の分が、そろっていない行になるか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_trade_without_time_marks_incomplete():
    builder = LiveBarBuilder()
    builder.accept(trade(M - 1_000), M - 500)
    # 分の始めから3秒以内に届いた時刻なしの約定は、前の分の約定かもしれない
    builder.accept(trade(None), M + MINUTE_MS + 2_000)
    rows = builder.confirm("bitflyer", M + 3 * MINUTE_MS + LIVE_GRACE_MS)
    assert starts(rows) == [(M, False), (M + MINUTE_MS, False), (M + 2 * MINUTE_MS, True)]


# {
#   "責務": {"FailingStore": "書き込みが常に失敗する、記録中の約定の足の保存先"},
#   "フィールド": {"calls": "書き込みを試した回数"}
# }
class FailingStore:
    # {
    #   "責務": {"__init__": "回数を0にする"},
    #   "処理": ["回数を0にする"],
    #   "引数": {"path": "場所(使わない)"},
    #   "戻り値": []
    # }
    def __init__(self, path=None):
        self.calls = 0

    # {
    #   "責務": {"upsert": "書き込みに失敗する"},
    #   "処理": ["回数を数えて失敗する"],
    #   "引数": {"rows": "行"},
    #   "戻り値": [],
    #   "エラー": {"sqlite3.OperationalError": "常に"}
    # }
    def upsert(self, rows):
        self.calls += 1
        raise sqlite3.OperationalError("disk I/O error")

    # {
    #   "責務": {"close": "何もしない"},
    #   "処理": [],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self):
        pass


# {
#   "責務": {
#     "test_live_write_failure_keeps_book_recording":
#       "約定の足の保存に失敗しても、板の行が止まらないことを確かめる"
#   },
#   "処理": [
#     "同じ通知を、約定の足なしと、保存に失敗する約定の足ありで受信する",
#     "板の行が同じで、失敗がログに残るか調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_live_write_failure_keeps_book_recording(tmp_path, caplog):
    script = []
    for second in range(0, 200, 5):
        offset = second * 1000
        script.append((offset + 100, gmo_board()))
        script.append((offset + 200, gmo_timed_trade(T0 + offset + 150)))
    script.append((201_000, closed()))
    rows = {}
    failing = FailingStore()
    for name, options in (
        ("plain", {}),
        (
            "live",
            {
                "live": LiveBarBuilder(),
                "live_sink": LiveBarWriter(
                    tmp_path / "live.sqlite3", opener=lambda p: failing
                ).write,
            },
        ),
    ):
        with BookStore(tmp_path / f"{name}.sqlite3") as store:
            clock = Clock()
            run_stream(store, clock, [FakeSocket(clock, script)], **options)
            rows[name] = saved(store)
    assert rows["live"] == rows["plain"] and len(rows["plain"]) > 10
    assert failing.calls >= 1
    assert any("約定の足" in r.message for r in caplog.records if r.levelno == logging.ERROR)


# {
#   "責務": {
#     "test_live_writer_retries_and_keeps_incomplete_rows":
#       "保存の失敗の後に間隔を空けて書き直し、そろっていない行を捨てないことを確かめる"
#   },
#   "処理": [
#     "最初の書き込みを失敗させ、間隔の前には試さないか調べる",
#     "上限を超えた分は、そろった行から捨てるか調べる",
#     "間隔の後に、残した行を書くか調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_live_writer_retries_and_keeps_incomplete_rows(tmp_path):
    now = [0.0]
    opened = []

    # {
    #   "責務": {"opener": "1回目は失敗する保存先、2回目からは本物を開く"},
    #   "処理": ["開いた回数で選ぶ"],
    #   "引数": {"path": "場所"},
    #   "戻り値": {"store": "保存先"}
    # }
    def opener(path):
        opened.append(path)
        return FailingStore() if len(opened) == 1 else LiveBarStore(path)

    path = tmp_path / "live.sqlite3"
    writer = LiveBarWriter(path, opener=opener, monotonic=lambda: now[0], max_pending=3)
    spoiled = LiveMinute(*BF, M, False, 1, 1.0, 1.0, 1.0, 1.0, 1.0)
    good = [
        LiveMinute(*BF, M + k * MINUTE_MS, True, 0, None, None, None, None, 0.0) for k in (1, 2, 3)
    ]
    writer.write([spoiled, good[0]])
    writer.write(good[1:])
    assert len(opened) == 1
    now[0] = 60.0
    writer.write([])
    writer.close()
    with LiveBarStore(path) as store:
        found = store.minutes(*BF, M, M + 10 * MINUTE_MS)
    # 上限の3件のうち、そろっていない行を残し、古いそろった行を捨てた
    assert starts(found) == [(M, False), (M + 2 * MINUTE_MS, True), (M + 3 * MINUTE_MS, True)]


# {
#   "責務": {
#     "test_read_only_store_does_not_create_the_file":
#       "読み取り専用の保存先が、ファイルがなければ作らず空を返すことを確かめる"
#   },
#   "処理": ["ないファイルを読み、後から作られたファイルを読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_read_only_store_does_not_create_the_file(tmp_path):
    path = tmp_path / "data" / "live.sqlite3"
    reader = LiveBarStore.read_only(path)
    assert reader.minutes(*BF, 0, 10**15) == []
    assert not path.parent.exists()
    row = LiveMinute(*BF, M, True, 1, 1.0, 2.0, 0.5, 1.5, 3.0)
    with LiveBarStore(path) as store:
        store.upsert([row])
    assert reader.minutes(*BF, 0, 10**15) == [row]
    with pytest.raises(sqlite3.Error):
        reader.upsert([row])
    reader.close()


# {
#   "責務": {
#     "test_slow_clock_starts_after_the_trade_time":
#       "PCの時計が取引先より遅れても、購読の前の約定が抜けた分をそろった分にしないことを確かめる"
#   },
#   "処理": [
#     "取引先の時刻が受信の時刻より後の、最初の約定を渡す",
#     "そろい始めが、約定の時刻の次の分になるか調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_slow_clock_starts_after_the_trade_time():
    builder = LiveBarBuilder()
    # PCの時計では分の前に届いたが、取引先ではその分の10秒後の約定
    builder.accept(trade(M + 10_000), M - 5_000)
    rows = builder.confirm("bitflyer", M + 2 * MINUTE_MS + LIVE_GRACE_MS)
    assert starts(rows) == [(M + MINUTE_MS, True)]


# {
#   "責務": {
#     "test_seen_ids_stay_bounded": "約定の番号の記憶が増え続けず、窓の中の重複は除くことを確かめる"
#   },
#   "処理": [
#     "1分に20件の番号付きの約定を300分渡して確定する",
#     "覚えている番号の数が上限の内か、直近の番号の重複を除くか調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_seen_ids_stay_bounded():
    builder = LiveBarBuilder()
    number = 0
    for k in range(300):
        start = M + k * MINUTE_MS
        for second in range(20):
            number += 1
            ts = start + second * 1_000
            builder.accept(trade(ts, trade_id=str(number)), ts + 100)
        builder.confirm("bitflyer", start + LIVE_GRACE_MS)
    state = builder._sources["bitflyer"]["BTC_JPY"]
    # 覚えるのは直近60分と少しの番号だけ
    assert len(state.seen) <= 20 * 62
    assert len(state.seen_order) == len(state.seen)
    # 確定した分は1日分まで覚える(この試験は300分なので全部残る)
    assert len(state.done) <= 301
    last = M + 299 * MINUTE_MS
    builder.accept(trade(last + 19_000, 999.0, str(number)), last + 30_000)
    rows = builder.confirm("bitflyer", last + MINUTE_MS + LIVE_GRACE_MS)
    assert [(row.start_ms, row.trades, row.complete) for row in rows] == [(last, 20, True)]


# {
#   "責務": {
#     "test_quiet_minutes_become_incomplete":
#       "約定のない分が10分を超えて続いた後の分を、そろっていない分にすることを確かめる"
#   },
#   "処理": [
#     "約定のない分を12分続けて確定し、10分目まではそろい、11分目からそろわないか調べる",
#     "約定が届いた分から、またそろった分になるか調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_quiet_minutes_become_incomplete():
    builder = LiveBarBuilder()
    builder.accept(trade(M - 1_000), M - 500)
    quiet = LIVE_QUIET_MINUTES + 2
    rows = builder.confirm("bitflyer", M + quiet * MINUTE_MS + LIVE_GRACE_MS)
    assert [row.complete for row in rows] == [True] * LIVE_QUIET_MINUTES + [False, False]
    assert all(row.trades == 0 for row in rows)
    start = M + quiet * MINUTE_MS
    builder.accept(trade(start + 1_000), start + 1_100)
    rows = builder.confirm("bitflyer", start + 2 * MINUTE_MS + LIVE_GRACE_MS)
    assert [(row.trades, row.complete) for row in rows] == [(1, True), (0, True)]


# {
#   "責務": {
#     "test_other_symbol_trades_do_not_complete_a_silent_symbol":
#       "同じ取得元の別の銘柄にだけ約定がある時、約定のない銘柄にそろった行を作らないことを確かめる"
#   },
#   "処理": ["BTC_JPYだけに約定を渡し、ETH_JPYの行がないか調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_other_symbol_trades_do_not_complete_a_silent_symbol():
    builder = LiveBarBuilder()
    for k in range(5):
        builder.accept(trade(M + k * MINUTE_MS - 1_000), M + k * MINUTE_MS - 500)
    rows = builder.confirm("bitflyer", M + 5 * MINUTE_MS + LIVE_GRACE_MS)
    assert {row.symbol for row in rows} == {"BTC_JPY"}
    assert len(rows) == 5


# {
#   "責務": {
#     "test_live_writer_trim_keeps_the_newest_value_of_a_minute":
#       "上限に合わせる時に行の順を変えず、同じ分の古い値に戻さないことを確かめる"
#   },
#   "処理": ["同じ分のそろった行とそろっていない行を含めて上限を超えさせ、保存した値を調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_live_writer_trim_keeps_the_newest_value_of_a_minute(tmp_path):
    now = [0.0]
    opened = []

    # {
    #   "責務": {"opener": "1回目は失敗する保存先、2回目からは本物を開く"},
    #   "処理": ["開いた回数で選ぶ"],
    #   "引数": {"path": "場所"},
    #   "戻り値": {"store": "保存先"}
    # }
    def opener(path):
        opened.append(path)
        return FailingStore() if len(opened) == 1 else LiveBarStore(path)

    path = tmp_path / "live.sqlite3"
    writer = LiveBarWriter(path, opener=opener, monotonic=lambda: now[0], max_pending=4)
    empty = (None, None, None, None, 0.0)
    rows = [
        LiveMinute(*BF, M + MINUTE_MS, True, 0, *empty),
        LiveMinute(*BF, M, True, 1, 1.0, 1.0, 1.0, 1.0, 1.0),
        LiveMinute(*BF, M, False, 2, 1.0, 2.0, 1.0, 2.0, 2.0),
        LiveMinute(*BF, M + 2 * MINUTE_MS, True, 0, *empty),
        LiveMinute(*BF, M + 3 * MINUTE_MS, True, 0, *empty),
    ]
    writer.write(rows)
    now[0] = 60.0
    writer.write([])
    writer.close()
    with LiveBarStore(path) as store:
        [found] = store.minutes(*BF, M, M + MINUTE_MS)
    assert (found.complete, found.trades, found.close) == (False, 2, 2.0)


# {
#   "責務": {
#     "test_live_writer_close_saves_pending_rows":
#       "書き直しを待つ間に閉じても、保存待ちの行を保存することを確かめる"
#   },
#   "処理": ["1回目の保存を失敗させ、待ちの間に閉じて、行が残っていることを調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_live_writer_close_saves_pending_rows(tmp_path):
    opened = []

    # {
    #   "責務": {"opener": "1回目は失敗する保存先、2回目からは本物を開く"},
    #   "処理": ["開いた回数で選ぶ"],
    #   "引数": {"path": "場所"},
    #   "戻り値": {"store": "保存先"}
    # }
    def opener(path):
        opened.append(path)
        return FailingStore() if len(opened) == 1 else LiveBarStore(path)

    path = tmp_path / "live.sqlite3"
    writer = LiveBarWriter(path, opener=opener, monotonic=lambda: 0.0)
    writer.write([LiveMinute(*BF, M, False, 1, 1.0, 1.0, 1.0, 1.0, 1.0)])
    writer.close()
    with LiveBarStore(path) as store:
        assert starts(store.minutes(*BF, M, M + MINUTE_MS)) == [(M, False)]


# {
#   "責務": {
#     "test_live_writer_close_reports_unsaved_rows":
#       "閉じる時も保存できない場合に、例外を出さず件数を残すことを確かめる"
#   },
#   "処理": ["保存先をずっと失敗させて閉じ、ログの件数を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_live_writer_close_reports_unsaved_rows(tmp_path, caplog):
    writer = LiveBarWriter(
        tmp_path / "live.sqlite3", opener=lambda path: FailingStore(), monotonic=lambda: 0.0
    )
    writer.write([LiveMinute(*BF, M, False, 1, 1.0, 1.0, 1.0, 1.0, 1.0)])
    writer.close()
    assert any("1行を保存できないまま" in record.getMessage() for record in caplog.records)


# {
#   "責務": {"test_late_trade_after_an_hour_is_merged": "60分後でも1日以内なら遅れた約定を足す"},
#   "処理": ["分Mを3件で確定し、70分後に遅れた約定を入れて、出し直した行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_late_trade_after_an_hour_is_merged():
    builder = LiveBarBuilder()
    builder.accept(trade(M - 30_000, 100.0, "0"), now_ms=M - 30_000)
    for ts, price, number in [
        (M + 1_000, 100.0, "1"),
        (M + 2_000, 110.0, "2"),
        (M + 3_000, 90.0, "3"),
    ]:
        builder.accept(trade(ts, price, number), now_ms=ts)
    builder.confirm(BF[0], now_ms=M + 60_000 + 3_000)
    builder.confirm(BF[0], now_ms=M + 70 * 60_000 + 3_000)
    late_now = M + 70 * 60_000 + 4_000
    builder.accept(trade(M + 5_000, 999.0, "late"), now_ms=late_now)
    row = next(r for r in builder.confirm(BF[0], now_ms=late_now) if r.start_ms == M)
    assert (row.trades, row.open, row.high, row.low, row.close) == (4, 100.0, 999.0, 90.0, 999.0)


# {
#   "責務": {"test_late_trade_beyond_a_day_does_not_overwrite": "1日後の遅れた約定で行を出さない"},
#   "処理": ["分Mを確定した後、26時間進めてから遅れた約定を入れ、分Mの行が出ないことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_late_trade_beyond_a_day_does_not_overwrite():
    builder = LiveBarBuilder()
    builder.accept(trade(M - 30_000, 100.0, "0"), now_ms=M - 30_000)
    builder.accept(trade(M + 1_000, 100.0, "1"), now_ms=M + 1_000)
    builder.confirm(BF[0], now_ms=M + 60_000 + 3_000)
    far_now = M + 26 * 3_600_000
    builder.confirm(BF[0], now_ms=far_now)
    builder.accept(trade(M + 5_000, 999.0, "late"), now_ms=far_now + 1_000)
    # 覚えていない分は値を作らず、そろっていない印だけを返す
    marks = [r for r in builder.confirm(BF[0], now_ms=far_now + 1_000) if r.start_ms == M]
    assert [(r.complete, r.trades, r.volume) for r in marks] == [(False, None, None)]


def test_late_trade_beyond_a_day_keeps_saved_values_and_marks_incomplete(tmp_path):
    builder = LiveBarBuilder()
    builder.accept(trade(M - 30_000, 100.0, "0"), now_ms=M - 30_000)
    builder.accept(trade(M + 1_000, 100.0, "1"), now_ms=M + 1_000)
    saved = [r for r in builder.confirm(BF[0], now_ms=M + 60_000 + 3_000) if r.start_ms == M]
    far_now = M + 26 * 3_600_000
    builder.confirm(BF[0], now_ms=far_now)
    builder.accept(trade(M + 5_000, 999.0, "late"), now_ms=far_now + 1_000)
    marks = [r for r in builder.confirm(BF[0], now_ms=far_now + 1_000) if r.start_ms == M]
    with LiveBarStore(tmp_path / "live.sqlite3") as store:
        store.upsert(saved)
        store.upsert(marks)
        [row] = store.minutes(*BF, M, M + MINUTE_MS)
    # 値は保存の行のまま、そろっていない分になる
    assert (row.complete, row.trades, row.close) == (False, saved[0].trades, saved[0].close)


# {
#   "責務": {"test_mark_in_same_batch_is_kept": "同じ再試行でも印が残るか"},
#   "処理": ["分Mの通常行と印を同じ upsert に渡し、行がそろっていない分で値が通常行のままかを見る"],
#   "引数": {"tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_mark_in_same_batch_is_kept(tmp_path):
    builder = LiveBarBuilder()
    builder.accept(trade(M - 30_000, 100.0, "0"), now_ms=M - 30_000)
    builder.accept(trade(M + 1_000, 100.0, "1"), now_ms=M + 1_000)
    saved = [r for r in builder.confirm(BF[0], now_ms=M + 60_000 + 3_000) if r.start_ms == M]
    far_now = M + 26 * 3_600_000
    builder.confirm(BF[0], now_ms=far_now)
    builder.accept(trade(M + 5_000, 999.0, "late"), now_ms=far_now + 1_000)
    marks = [r for r in builder.confirm(BF[0], now_ms=far_now + 1_000) if r.start_ms == M]
    with LiveBarStore(tmp_path / "live.sqlite3") as store:
        # 保存の失敗が続き、通常行と印が同じ再試行にまとまった場合
        store.upsert(saved + marks)
        [row] = store.minutes(*BF, M, M + MINUTE_MS)
    assert (row.complete, row.trades, row.close) == (False, saved[0].trades, saved[0].close)
