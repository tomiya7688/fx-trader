# {
#   "責務": {"recorder": "現在の気配を受け取り続け、気配と1分足を保存する"}
# }
import asyncio
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from websockets.exceptions import WebSocketException

from fx_trader.bars import MinuteBarBuilder
from fx_trader.http import FetchError, HttpStatusError
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.sources import SourceError, SourceRejected
from fx_trader.sources.gmo import parse_ws_ticker
from fx_trader.sources.yahoo import THROTTLE_WAITS_S, Chart, YahooThrottled
from fx_trader.storage import Store

log = logging.getLogger("fx_trader.recorder")
# 接続し直すまでの待ちの上限(秒)
_MAX_DELAY_S = 60
# 同じ種類の受信の失敗を、ログに残す間隔(秒)
_BAD_MESSAGE_LOG_S = 60
# 上限の待ちで切れ続ける時に、接続の切断をログに残す間隔(秒)
_CUT_LOG_S = 600
_FETCH_ERRORS = (FetchError, HttpStatusError, SourceError, OSError)


# {
#   "責務": {"SilentFeed": "実データが無言の秒数を超えて届かず、接続をやり直すことを表す"},
#   "フィールド": {}
# }
class SilentFeed(OSError):
    pass


# {
#   "責務": {"StreamFault": "受信の側が、接続をやり直すと決めたことを表す"},
#   "フィールド": {"delay_s": "接続し直すまでの待ちの下限(秒)。受信で1秒に戻った待ちより優先する"}
# }
class StreamFault(OSError):
    # {
    #   "責務": {"__init__": "理由と待ちの下限を持つ"},
    #   "処理": ["理由を例外に渡し、待ちの下限を残す"],
    #   "引数": {"reason": "理由", "delay_s": "待ちの下限(秒)"},
    #   "戻り値": []
    # }
    def __init__(self, reason: str, delay_s: float) -> None:
        super().__init__(reason)
        self.delay_s = delay_s


# {
#   "責務": {"QuoteSink": "気配を間引いて保存し、1分足を作って保存する"},
#   "フィールド": {
#     "received": "(取得元, 銘柄)ごとの最後に受け取った単調時刻",
#     "_store": "保存先", "_min_interval_ms": "気配を保存する最小の間隔",
#     "_builder": "1分足の作成", "_saved": "銘柄ごとの最後に保存した気配の時刻"
#   },
#   "処理": ["確定した足を保存する", "間隔を空けて気配を保存する"]
# }
class QuoteSink:
    # {
    #   "責務": {"__init__": "保存先と間引きの間隔を設定する"},
    #   "処理": ["状態を空にする"],
    #   "引数": {"store": "保存先", "min_interval_ms": "気配を保存する最小の間隔"},
    #   "戻り値": []
    # }
    def __init__(self, store: Store, min_interval_ms: int) -> None:
        self._store = store
        self._min_interval_ms = min_interval_ms
        self._builder = MinuteBarBuilder()
        self._saved: dict[tuple[str, str], int] = {}
        self.received: dict[tuple[str, str], float] = {}

    # {
    #   "責務": {"accept": "気配を1件受け取る"},
    #   "処理": [
    #     "受信時刻を記録する", "確定した足を保存する", "前の保存から間隔が空いていれば保存する"
    #   ],
    #   "引数": {"quote": "気配"},
    #   "戻り値": [],
    #   "副作用": {"データベース": "足と気配を追加する"}
    # }
    def accept(self, quote: Quote) -> None:
        key = (quote.source, quote.symbol)
        self.received[key] = time.monotonic()
        finished = self._builder.add(quote)
        if finished:
            self._store.upsert_bars(finished)
        last = self._saved.get(key)
        if last is None or quote.ts_ms - last >= self._min_interval_ms:
            self._store.insert_quotes([quote])
            self._saved[key] = quote.ts_ms


# {
#   "責務": {"pause": "指定の秒数を待つ。停止の指示があればすぐ戻る"},
#   "処理": ["待ちと停止の早い方を待つ", "残りを取り消す"],
#   "引数": {"stop": "停止の指示", "seconds": "秒数", "sleep": "待つ関数"},
#   "戻り値": []
# }
async def pause(stop: asyncio.Event, seconds: float, sleep: Callable) -> None:
    tasks = [asyncio.ensure_future(sleep(seconds)), asyncio.ensure_future(stop.wait())]
    _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()


# {
#   "責務": {"_subscribe": "購読の要求を1件ずつ、間隔を空けて送る"},
#   "処理": ["待ってから要求を送ることを、順に繰り返す"],
#   "引数": {
#     "socket": "接続", "commands": "購読の要求", "interval_s": "送信の前に空ける秒数",
#     "sleep": "待つ関数"
#   },
#   "戻り値": [],
#   "副作用": {"socket": "購読の要求を送る"},
#   "補足": [
#     "GMOコインは、同じIPからの購読を1秒に1件までにします",
#     "最初の送信の前にも待つため、接続し直した直後も間隔が空きます"
#   ]
# }
async def _subscribe(socket, commands: Sequence[dict], interval_s: float, sleep: Callable) -> None:
    for command in commands:
        await sleep(interval_s)
        await socket.send(json.dumps(command))


# {
#   "責務": {"_check_seconds": "無言とみなす秒数が、正の有限の値であることを確かめる"},
#   "処理": ["0以下、NaN、無限大を拒む"],
#   "引数": {"name": "引数の名前", "value": "秒数"},
#   "戻り値": [],
#   "エラー": {"ValueError": "正の有限の秒数ではない"}
# }
def _check_seconds(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name}は正の有限の秒数にしてください: {value!r}")


# {
#   "責務": {"receive_stream": "WebSocketを受信し続け、実データが途絶えたら接続し直す"},
#   "処理": [
#     "接続し、受信と並行して購読の要求を間隔を空けて送る",
#     "受信した1通を渡す。実データと判断された時だけ、最後に届いた時刻を更新する",
#     "心拍や購読の応答では時刻を更新せず、無言の時間を超えたら接続し直す",
#     "失敗の応答と壊れた1通は警告か件数にまとめて残し、接続は閉じずに読み続ける",
#     "購読の送信に失敗したら接続し直し、接続を終える時は残りの送信を取り消す",
#     "切断か無言の時間切れで、待ちを倍にしながら接続し直す。実データで1秒に戻す",
#     "接続できた時はon_connectを、切れた時はon_disconnectを呼ぶ"
#   ],
#   "引数": {
#     "connect": "接続の非同期context managerを返す関数", "commands": "購読の要求",
#     "handle": "受信した1通を受け取る関数。実データならTrue、それ以外はFalse",
#     "stop": "停止の指示", "label": "ログに出す接続の名前",
#     "recv_timeout_s": "実データが届かないとみなす秒数(正の有限の値だけ受け付ける)",
#     "subscribe_interval_s": "購読の送信の前に空ける秒数", "sleep": "待つ関数",
#     "on_connect": "接続できたことを伝える関数。なければ呼ばない",
#     "on_disconnect": "受信が途切れたことを伝える関数。なければ呼ばない"
#   },
#   "戻り値": [],
#   "エラー": {"Exception": "SourceError・SourceRejected以外の、handleと通知の関数の失敗"},
#   "補足": [
#     "handleのSourceErrorは無視し、SourceRejected(購読の失敗の応答)は警告して読み続けます",
#     "心拍と購読の応答だけが届く接続は、実データがないため無言として接続し直します",
#     "休場などで実データが来ない時は、待ちが上限(60秒)まで延びます"
#   ]
# }
async def receive_stream(
    connect: Callable,
    commands: Sequence[dict],
    handle: Callable[[str], bool],
    stop: asyncio.Event,
    *,
    label: str,
    recv_timeout_s: float,
    subscribe_interval_s: float,
    sleep: Callable,
    on_connect: Callable[[], None] | None = None,
    on_disconnect: Callable[[], None] | None = None,
) -> None:
    _check_seconds("recv_timeout_s", recv_timeout_s)
    delay = 1
    ignored = 0
    next_log = 0.0
    next_rejected_log = 0.0
    next_cut_log = 0.0
    while not stop.is_set():
        try:
            async with connect() as socket:
                if on_connect is not None:
                    on_connect()
                # 実データが届いた時刻。心拍や購読の応答では更新しない
                last_data = time.monotonic()
                # 購読が多いと送り終えるまで長いので、受信を止めずに送る
                sender = asyncio.create_task(
                    _subscribe(socket, commands, subscribe_interval_s, sleep)
                )
                try:
                    while not stop.is_set():
                        left = recv_timeout_s - (time.monotonic() - last_data)
                        if left <= 0:
                            raise SilentFeed(f"{recv_timeout_s:g}秒、実データが届きません")
                        try:
                            message = await asyncio.wait_for(socket.recv(), left)
                        except TimeoutError:
                            raise SilentFeed(
                                f"{recv_timeout_s:g}秒、実データが届きません"
                            ) from None
                        if sender.done():
                            # 送信の失敗は、ここで送出して接続し直す
                            sender.result()
                        try:
                            real = handle(message)
                        except SourceRejected as error:
                            # 1件の拒否で接続を閉じない。他の銘柄の受信を続ける
                            now = time.monotonic()
                            if now >= next_rejected_log:
                                log.warning(
                                    "%sの購読が拒否されました。記録は続けます: %s", label, error
                                )
                                next_rejected_log = now + _BAD_MESSAGE_LOG_S
                            continue
                        except SourceError as error:
                            # 大量に届いてもログがあふれないように、件数をまとめて残す
                            ignored += 1
                            if time.monotonic() >= next_log:
                                log.warning(
                                    "%sの受信内容を無視します(%d件): %s", label, ignored, error
                                )
                                ignored = 0
                                next_log = time.monotonic() + _BAD_MESSAGE_LOG_S
                            continue
                        if real:
                            last_data = time.monotonic()
                            delay = 1
                finally:
                    sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
        except (OSError, WebSocketException) as error:
            # 時間切れと無言(SilentFeed)はOSErrorに含まれる。上限の待ちでは間隔を空けて記録する
            if isinstance(error, StreamFault):
                # 失敗の応答で決めた待ちの下限は、無言の判定で短くしない
                delay = max(delay, error.delay_s)
            if delay < _MAX_DELAY_S:
                log.warning("%sの接続が切れました: %r", label, error)
            elif time.monotonic() >= next_cut_log:
                log.warning("%sの接続が切れました(待ちは上限): %r", label, error)
                next_cut_log = time.monotonic() + _CUT_LOG_S
        if stop.is_set():
            break
        if on_disconnect is not None:
            on_disconnect()
        await pause(stop, delay, sleep)
        delay = min(delay * 2, _MAX_DELAY_S)


# {
#   "責務": {"record_stream": "FXのWebSocketの気配を受け取り続ける"},
#   "処理": [
#     "銘柄ごとの気配の購読の要求を作る",
#     "receive_streamで受信し、受信した気配を渡す"
#   ],
#   "引数": {
#     "connect": "接続の非同期context managerを返す関数", "symbols": "購読する銘柄",
#     "sink": "気配の受け取り先", "stop": "停止の指示", "recv_timeout_s": "無言とみなす秒数",
#     "subscribe_interval_s": "購読の送信の前に空ける秒数", "sleep": "待つ関数"
#   },
#   "戻り値": [],
#   "エラー": {"sqlite3.Error": "保存の失敗はそのまま送出する"}
# }
async def record_stream(
    connect: Callable,
    symbols: Sequence[str],
    sink: QuoteSink,
    stop: asyncio.Event,
    *,
    recv_timeout_s: float = 60.0,
    subscribe_interval_s: float = 1.1,
    sleep: Callable = asyncio.sleep,
) -> None:
    # {
    #   "責務": {"handle": "受信した1通の気配を渡す"},
    #   "処理": ["気配にする", "気配でない通知は何もしない"],
    #   "引数": {"message": "受信した1通"},
    #   "戻り値": {"real": "気配なら真。心拍などの気配でない通知は偽"},
    #   "エラー": {"SourceError": "通知の形が違う"}
    # }
    def handle(message: str) -> bool:
        quote = parse_ws_ticker(message)
        if quote is None:
            return False
        sink.accept(quote)
        return True

    commands = [{"command": "subscribe", "channel": "ticker", "symbol": s} for s in symbols]
    await receive_stream(
        connect,
        commands,
        handle,
        stop,
        label="FX",
        recv_timeout_s=recv_timeout_s,
        subscribe_interval_s=subscribe_interval_s,
        sleep=sleep,
    )


# {
#   "責務": {"poll_tickers": "現在価格を一定の間隔で取得し続ける"},
#   "処理": ["別のスレッドで取得する", "失敗は記録する", "気配を渡して間隔を待つ"],
#   "引数": {
#     "fetch": "気配の一覧を返す関数", "sink": "気配の受け取り先", "stop": "停止の指示",
#     "interval_s": "間隔(秒)", "sleep": "待つ関数"
#   },
#   "戻り値": []
# }
async def poll_tickers(
    fetch: Callable[[], list[Quote]],
    sink: QuoteSink,
    stop: asyncio.Event,
    *,
    interval_s: float,
    sleep: Callable = asyncio.sleep,
) -> None:
    while not stop.is_set():
        try:
            quotes = await asyncio.to_thread(fetch)
        except _FETCH_ERRORS as error:
            log.warning("現在価格を取得できません: %s", error)
        else:
            for quote in quotes:
                sink.accept(quote)
        await pause(stop, interval_s, sleep)


# {
#   "責務": {"stale_keys": "一定の時間、気配が届いていない銘柄を返す"},
#   "処理": ["最後の受信(なければ開始)からの経過を調べる"],
#   "引数": {
#     "received": "銘柄ごとの最後の受信時刻", "expected": "記録する銘柄",
#     "started": "開始の時刻", "now": "現在の時刻", "limit_s": "届いていないとみなす秒数"
#   },
#   "戻り値": {"keys": "(取得元, 銘柄)の一覧"}
# }
def stale_keys(
    received: dict,
    expected: Sequence[tuple[str, str]],
    *,
    started: float,
    now: float,
    limit_s: float = 60.0,
) -> list[tuple[str, str]]:
    return [key for key in expected if now - received.get(key, started) >= limit_s]


# {
#   "責務": {"watch_stale": "届かない銘柄と、再び届いた銘柄をログに残す"},
#   "処理": ["一定の間隔で調べる", "状態が変わった銘柄だけを記録する"],
#   "引数": {
#     "sink": "受信時刻を持つ受け取り先", "expected": "記録する銘柄", "stop": "停止の指示",
#     "interval_s": "調べる間隔", "sleep": "待つ関数"
#   },
#   "戻り値": []
# }
async def watch_stale(
    sink: QuoteSink,
    expected: Sequence[tuple[str, str]],
    stop: asyncio.Event,
    *,
    interval_s: float = 60.0,
    sleep: Callable = asyncio.sleep,
) -> None:
    started = time.monotonic()
    previous: set = set()
    while not stop.is_set():
        await pause(stop, interval_s, sleep)
        current = set(stale_keys(sink.received, expected, started=started, now=time.monotonic()))
        for source, symbol in sorted(current - previous):
            log.warning("60秒以上届いていません: %s %s", source, symbol)
        for source, symbol in sorted(previous - current):
            log.info("受信が再開しました: %s %s", source, symbol)
        previous = current


# {
#   "責務": {"poll_products": "bitFlyerの現在価格を、銘柄ごとに取得し続ける"},
#   "処理": [
#     "銘柄の数のスレッドを用意し、銘柄ごとの取得を並行して繰り返す",
#     "1銘柄を取り終えるごとに気配を渡す。失敗はその銘柄だけを記録して続ける",
#     "間隔から取得にかかった時間を引いた分(0以上)を待つ",
#     "終わる時は、始まっていない取得を取り消す"
#   ],
#   "引数": {
#     "products": "銘柄", "fetch_one": "1銘柄の気配かNoneを返す関数。呼び出し間隔の制限を含む",
#     "sink": "気配の受け取り先", "stop": "停止の指示",
#     "interval_s": "1銘柄の取得を始めてから、次を始めるまでの最小の秒数",
#     "sleep": "待つ関数", "clock": "経過を測る時計"
#   },
#   "戻り値": [],
#   "エラー": {"ExceptionGroup": "気配の受け取りの失敗などを含む。他の銘柄の取得も止める"},
#   "補足": [
#     "呼び出しの回数の上限は、fetch_oneの間隔の制限が守ります",
#     "銘柄が多く一巡が間隔より長い時は、待たずに次を始めます",
#     "応答しない銘柄が他を待たせないように、専用のスレッドを銘柄の数だけ持ちます"
#   ]
# }
async def poll_products(
    products: Sequence[str],
    fetch_one: Callable[[str], Quote | None],
    sink: QuoteSink,
    stop: asyncio.Event,
    *,
    interval_s: float,
    sleep: Callable = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max(len(products), 1), thread_name_prefix="poll_products")

    # {
    #   "責務": {"poll": "1銘柄の取得と受け渡しを、停止まで繰り返す"},
    #   "処理": ["別のスレッドで取得する", "取得できた気配を渡す", "残りの時間を待つ"],
    #   "引数": {"product": "銘柄"},
    #   "戻り値": []
    # }
    async def poll(product: str) -> None:
        while not stop.is_set():
            started = clock()
            try:
                quote = await loop.run_in_executor(executor, fetch_one, product)
            except _FETCH_ERRORS as error:
                log.warning("bitFlyer %s を取得できません: %s", product, error)
            else:
                # 保存先の接続は作ったスレッドでだけ使えるため、イベントループの側で渡す
                if quote is not None:
                    sink.accept(quote)
            await pause(stop, max(0.0, interval_s - (clock() - started)), sleep)

    try:
        async with asyncio.TaskGroup() as group:
            for product in products:
                group.create_task(poll(product))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


# {
#   "責務": {"poll_yahoo": "株式とETFの1分足を、立会の間は一定の間隔で取り直して保存し続ける"},
#   "処理": [
#     "銘柄ごとに、前の取得の後に立会があった場合だけ取得する(最初は必ず取得する)",
#     "取得した足のうち、1分が終わった足を保存する",
#     "429は60、120、240秒と待って取り直し、それでも続けば取得を止めて戻る",
#     "他の失敗は、その銘柄だけを記録して続け、間隔を待つ"
#   ],
#   "引数": {
#     "symbols": "銘柄", "fetch": "銘柄を受けて足を返す関数(呼び出し間隔を含む)",
#     "store": "保存先", "stop": "停止の指示", "exchange_of": "銘柄の取引所を返す関数",
#     "now_ms": "現在の時刻を返す関数", "interval_s": "取り直す間隔(秒)",
#     "sleep": "待つ関数", "waits": "429の後に待つ秒数"
#   },
#   "戻り値": [],
#   "エラー": {"sqlite3.Error": "保存の失敗はそのまま送出する"},
#   "補足": [
#     "429が続いても例外にしません。FXと暗号資産の記録を止めないためです",
#     "取得は別のスレッドで行い、保存はイベントループの側で行います"
#   ]
# }
async def poll_yahoo(
    symbols: Sequence[str],
    fetch: Callable[[str], Chart],
    store: Store,
    stop: asyncio.Event,
    *,
    exchange_of: Callable[[str], Exchange],
    now_ms: Callable[[], int],
    interval_s: float,
    sleep: Callable = asyncio.sleep,
    waits: Sequence[float] = THROTTLE_WAITS_S,
) -> None:
    last_ok: dict[str, int] = {}
    while not stop.is_set():
        for symbol in symbols:
            now = now_ms()
            since = last_ok.get(symbol)
            exchange = exchange_of(symbol)
            if since is not None and not exchange.opened_between(since - MINUTE_MS, now):
                continue
            chart = None
            for wait in (*waits, None):
                try:
                    chart = await asyncio.to_thread(fetch, symbol)
                    break
                except YahooThrottled:
                    if wait is None:
                        log.error("Yahoo Financeが429を続けるため、取得を止めます: %s", symbol)
                        return
                    log.warning("Yahoo Financeが429です。%s秒待ちます: %s", wait, symbol)
                    await pause(stop, wait, sleep)
                    if stop.is_set():
                        return
                except _FETCH_ERRORS as error:
                    log.warning("Yahoo Financeの%sを取得できません: %s", symbol, error)
                    break
            if chart is None:
                continue
            store.upsert_bars([bar for bar in chart.bars if bar.start_ms + MINUTE_MS <= now])
            last_ok[symbol] = now
        await pause(stop, interval_s, sleep)
