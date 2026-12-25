# {
#   "責務": {"book_recorder": "板と約定の配信を受け取り続け、区切りの行を保存する"}
# }
import asyncio
import logging
import time
from collections.abc import Callable, Sequence

from fx_trader.book import BookAggregator
from fx_trader.book_storage import BookStore
from fx_trader.live_bars import LiveBarBuilder, LiveMinute
from fx_trader.recorder import StreamFault, pause, receive_stream
from fx_trader.sources import SourceRejected
from fx_trader.sources.book_feeds import BoardUpdate, Trade

log = logging.getLogger("fx_trader.book")
# 失敗の応答で接続し直すことを、続けて行う回数の上限
_MAX_REFUSED_CONNECTIONS = 3
# 接続したまま、最後の失敗の応答からこの秒数がたてば、回数を0に戻す
_CLEAN_RUN_S = 600
# 接続を保つ時のERRORのログを残す間隔(秒)
_REFUSED_LOG_S = 600


# {
#   "責務": {"_now_ms": "現在の時刻を返す"},
#   "処理": ["UTCのエポックミリ秒にする"],
#   "引数": {},
#   "戻り値": {"now_ms": "現在の時刻"}
# }
def _now_ms() -> int:
    return time.time_ns() // 1_000_000


# {
#   "責務": {"_Refusals": "1つの取得元の失敗の応答に、接続し直すか保つかを決める"},
#   "フィールド": {
#     "_label": "ログに出す接続の名前", "_monotonic": "単調時刻を返す関数",
#     "_count": "失敗の応答で接続し直した、続いている回数",
#     "_clean_since": "今の接続の開始か最後の失敗の応答の時刻。接続していなければNone",
#     "_next_log": "次にERRORを残せる時刻"
#   },
#   "処理": [
#     "失敗の応答は接続の失敗にして、購読し直させる",
#     "続けて3回になったら、次からは接続を保ち、ERRORのログを間隔を空けて残す",
#     "接続したまま、失敗の応答のない時間が10分続けば、回数を0に戻す"
#   ],
#   "補足": ["常に断られる銘柄が1つあっても、他の銘柄の記録を止め続けないためです"]
# }
class _Refusals:
    # {
    #   "責務": {"__init__": "回数がない状態にする"},
    #   "処理": ["状態を空にする"],
    #   "引数": {"label": "ログに出す接続の名前", "monotonic": "単調時刻を返す関数"},
    #   "戻り値": []
    # }
    def __init__(self, label: str, monotonic: Callable[[], float]) -> None:
        self._label = label
        self._monotonic = monotonic
        self._count = 0
        self._clean_since: float | None = None
        self._next_log: float | None = None

    # {
    #   "責務": {"connected": "接続の開始を記録する"},
    #   "処理": ["失敗の応答のない時間を、ここから数える"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def connected(self) -> None:
        self._clean_since = self._monotonic()

    # {
    #   "責務": {"disconnected": "接続の終わりを記録する"},
    #   "処理": ["失敗の応答のない時間が長ければ回数を戻し、接続していない状態にする"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def disconnected(self) -> None:
        self._forget_if_clean()
        self._clean_since = None

    # {
    #   "責務": {"refuse": "失敗の応答を1件受け取る"},
    #   "処理": [
    #     "失敗の応答のない時間が長ければ回数を戻し、今から数え直す",
    #     "回数が上限より少なければ増やして、待ちを倍にした接続の失敗にする",
    #     "上限に達していれば接続を保ち、間隔を空けてERRORのログを残す"
    #   ],
    #   "引数": {"error": "失敗の応答の例外"},
    #   "戻り値": [],
    #   "エラー": {"StreamFault": "接続し直す場合"}
    # }
    def refuse(self, error: SourceRejected) -> None:
        self._forget_if_clean()
        self._clean_since = self._monotonic()
        if self._count < _MAX_REFUSED_CONNECTIONS:
            self._count += 1
            raise StreamFault(str(error), 2 ** (self._count - 1)) from error
        now = self._monotonic()
        if self._next_log is None or now >= self._next_log:
            log.error(
                "%sの失敗の応答が続くため、接続を保って記録を続けます。"
                "一部の銘柄が購読できていない可能性があります: %s",
                self._label,
                error,
            )
            self._next_log = now + _REFUSED_LOG_S

    # {
    #   "責務": {"_forget_if_clean": "接続中の失敗の応答のない時間が10分以上なら、回数を0に戻す"},
    #   "処理": ["接続の開始か最後の失敗の応答からの経過を調べる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _forget_if_clean(self) -> None:
        # 接続していない時間は数えない
        if self._clean_since is None:
            return
        if self._monotonic() - self._clean_since >= _CLEAN_RUN_S:
            self._count = 0


# {
#   "責務": {"record_book_stream": "1つの取得元の板と約定を受信し続け、切れたら接続し直す"},
#   "処理": [
#     "receive_streamで接続と購読をする",
#     "受信した通知を出来事にして、受信した時刻で集計に渡す",
#     "区切りの終わり以後にも受信できたことを確かめた行を保存する",
#     "失敗の応答は、回数の上限まで接続の失敗にして、購読し直す",
#     "切れた時は、その取得元の板、約定、まだ確かめていない行を捨てる"
#   ],
#   "引数": {
#     "connect": "接続の非同期context managerを返す関数", "source": "取得元",
#     "commands": "購読の要求", "parse": "通知を出来事の一覧にする関数",
#     "books": "集計。他の取得元と共有する", "store": "保存先", "stop": "停止の指示",
#     "subscribe_interval_s": "購読の送信の前に空ける秒数", "recv_timeout_s": "無言とみなす秒数",
#     "sleep": "待つ関数", "clock": "受信した時刻(UTCのミリ秒)を返す関数",
#     "monotonic": "接続の長さとログの間隔を測る単調時刻(秒)を返す関数",
#     "live": "記録中の約定の1分足を作る集計。Noneは作らない。他の取得元と共有する",
#     "live_sink": "確定した約定の足の行を保存する関数。例外を出さないもの(LiveBarWriter.write)"
#   },
#   "戻り値": [],
#   "エラー": {"sqlite3.Error": "板の保存の失敗はそのまま送出する"},
#   "補足": ["約定の足の失敗は、ログに残して板の記録を続けます"]
# }
async def record_book_stream(
    connect: Callable,
    source: str,
    commands: Sequence[dict],
    parse: Callable[[str], list[BoardUpdate | Trade]],
    books: BookAggregator,
    store: BookStore,
    stop: asyncio.Event,
    *,
    subscribe_interval_s: float,
    recv_timeout_s: float = 60.0,
    sleep: Callable = asyncio.sleep,
    clock: Callable[[], int] = _now_ms,
    monotonic: Callable[[], float] = time.monotonic,
    live: LiveBarBuilder | None = None,
    live_sink: Callable[[list[LiveMinute]], None] | None = None,
) -> None:
    label = f"{source}の板"
    refusals = _Refusals(label, monotonic)
    # 約定の足の失敗のERRORを次に残せる時刻
    next_live_log: list[float | None] = [None]

    # {
    #   "責務": {"live_step": "受信した約定を約定の足の集計に渡し、確定した行を保存する"},
    #   "処理": [
    #     "約定を渡す", "確定した行を保存する",
    #     "失敗は間隔を空けてログに残し、例外を出さない"
    #   ],
    #   "引数": {"events": "受信した出来事", "now_ms": "受信した時刻"},
    #   "戻り値": []
    # }
    def live_step(events: list[BoardUpdate | Trade], now_ms: int) -> None:
        if live is None:
            return
        try:
            for event in events:
                if isinstance(event, Trade):
                    live.accept(event, now_ms)
            rows = live.confirm(source, now_ms)
            if live_sink is not None:
                live_sink(rows)
        except Exception:
            # 約定の足の失敗で、板の記録を止めない
            now = monotonic()
            if next_live_log[0] is None or now >= next_live_log[0]:
                log.exception("%sの記録中の約定の足を作れません。板の記録は続けます", source)
                next_live_log[0] = now + _REFUSED_LOG_S

    # {
    #   "責務": {"handle": "受信した1通を集計に渡し、確かめた行を保存する"},
    #   "処理": [
    #     "出来事にする。失敗の応答は接続し直すか保つかを決める",
    #     "受信した時刻で渡し、この受信で確かめた行を保存する"
    #   ],
    #   "引数": {"message": "受信した1通"},
    #   "戻り値": [],
    #   "エラー": {
    #     "SourceError": "通知の形が違うか、接続を保つ時の失敗の応答",
    #     "StreamFault": "失敗の応答で接続し直す"
    #   }
    # }
    def handle(message: str) -> bool:
        try:
            events = parse(message)
        except SourceRejected as error:
            refusals.refuse(error)
            raise
        now_ms = clock()
        for event in events:
            books.accept(event, now_ms)
        # 出来事がない通知も、接続が生きている証拠になる
        store.insert(books.confirm(source, now_ms))
        live_step(events, now_ms)
        # 実データ(出来事)がある時だけ真。心拍などは無言の判定に数えない
        return bool(events)

    # {
    #   "責務": {"cut": "受信が途切れた取得元の状態を捨てる"},
    #   "処理": [
    #     "接続の終わりを記録する", "その取得元の板、約定、保留した行を捨てる",
    #     "約定の足の確定していない分を捨てる"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def cut() -> None:
        refusals.disconnected()
        # 切れたと分かるまでに終わった区切りは約定が欠けるため、保存しない
        books.reset(source)
        if live is not None:
            # 切断をまたぐ分は、そろった分にしない
            live.reset(source)

    await receive_stream(
        connect,
        commands,
        handle,
        stop,
        label=label,
        recv_timeout_s=recv_timeout_s,
        subscribe_interval_s=subscribe_interval_s,
        sleep=sleep,
        on_connect=refusals.connected,
        on_disconnect=cut,
    )


# {
#   "責務": {"flush_books": "受信がなくても、終わった区切りを閉じ続ける"},
#   "処理": ["一定の間隔を待つ", "終わった区切りを閉じる"],
#   "引数": {
#     "books": "集計", "stop": "停止の指示", "interval_s": "調べる間隔(秒)",
#     "sleep": "待つ関数", "clock": "現在の時刻(UTCのミリ秒)を返す関数"
#   },
#   "戻り値": [],
#   "補足": ["閉じた区切りの行は、その取得元の次の受信の時に保存します"]
# }
async def flush_books(
    books: BookAggregator,
    stop: asyncio.Event,
    *,
    interval_s: float = 1.0,
    sleep: Callable = asyncio.sleep,
    clock: Callable[[], int] = _now_ms,
) -> None:
    while not stop.is_set():
        await pause(stop, interval_s, sleep)
        books.flush(clock())
