# {
#   "責務": {"recorder": "Binanceの約定とGMOコインの板・約定を受け取り続け、保存先に書く"},
#   "補足": [
#     "接続が切れたら、間を空けてつなぎ直します。GMOコインは購読もし直します",
#     "書き込みは1秒ごとにまとめます",
#     "注文はしません。公開の配信だけを使います"
#   ]
# }
import asyncio
import logging
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any

import websockets

from fx_trader.leadlag.feeds import (
    GMO_WS_URL,
    Fill,
    Tick,
    TickBucketer,
    Top,
    binance_stream_url,
    gmo_subscriptions,
    parse_binance_trade,
    parse_gmo,
)
from fx_trader.leadlag.store import LeadLagStore

log = logging.getLogger("fx_trader.leadlag")
# GMOコインの購読の電文の間隔(秒)。公開の配信は1秒に1回までのため
_GMO_SUBSCRIBE_GAP_S = 1.1
# つなぎ直す前に待つ秒数の上限
_MAX_BACKOFF_S = 60.0


# 接続を開く関数の型。接続先を受け取り、with文で使える接続を返す
Connect = Callable[[str], AbstractAsyncContextManager[Any]]


# {
#   "責務": {"RecorderStats": "記録の進み具合の数"},
#   "フィールド": {
#     "ticks": "保存した先行する側の区切りの数", "tops": "受け取った気配の数",
#     "fills": "受け取った約定の数", "reconnects": "つなぎ直した回数", "written": "保存した行の数",
#     "pending": "まだ保存していない行"
#   }
# }
@dataclass
class RecorderStats:
    ticks: int = 0
    tops: int = 0
    fills: int = 0
    reconnects: int = 0
    written: int = 0
    pending: list[Tick | Top | Fill] = field(default_factory=list)


# {
#   "責務": {"_now_ms": "手元の時刻をエポックミリ秒で返す"},
#   "処理": ["ナノ秒の時刻をミリ秒にする"],
#   "引数": {},
#   "戻り値": {"ms": "今の時刻"}
# }
def _now_ms() -> int:
    return time.time_ns() // 1_000_000


# {
#   "責務": {"_default_connect": "実際の配信へつなぐ"},
#   "処理": ["websocketsで接続を開く。開くまでの待ちを10秒にする"],
#   "引数": {"url": "接続先"},
#   "戻り値": {"connection": "with文で使える接続"}
# }
def _default_connect(url: str) -> AbstractAsyncContextManager[Any]:
    return websockets.connect(url, open_timeout=10, user_agent_header="fx-trader")


# {
#   "責務": {"_forever": "1つの接続を、止める合図まで、切れるたびにつなぎ直す"},
#   "処理": [
#     "接続して、受け取る処理を動かす",
#     "失敗したら記録して、1秒から倍にしながら最大60秒待つ",
#     "10分以上つながっていた場合は、待ちを1秒に戻す"
#   ],
#   "引数": {
#     "label": "ログの名前", "url": "接続先", "connect": "接続を開く関数",
#     "session": "接続を受け取って処理する関数", "stop": "止める合図", "stats": "進み具合"
#   },
#   "戻り値": []
# }
async def _forever(
    label: str,
    url: str,
    connect: Connect,
    session: Callable[[Any], Awaitable[None]],
    stop: asyncio.Event,
    stats: RecorderStats,
) -> None:
    backoff = 1.0
    while not stop.is_set():
        started = time.monotonic()
        try:
            async with connect(url) as socket:
                log.info("%sにつなぎました", label)
                await session(socket)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # 配信の失敗は種類を問わず、つなぎ直す
            log.warning("%sの接続が切れました: %s", label, error)
        if stop.is_set():
            return
        stats.reconnects += 1
        if time.monotonic() - started > 600:
            backoff = 1.0
        try:
            await asyncio.wait_for(stop.wait(), timeout=backoff)
        except TimeoutError:
            pass
        backoff = min(backoff * 2, _MAX_BACKOFF_S)


# {
#   "責務": {"run_recorder": "先行遅行の記録を、止める合図か指定の秒数まで続ける"},
#   "処理": [
#     "Binanceの約定とGMOコインの板・約定の2つの接続を動かす",
#     "Binanceは区切りに束ね、GMOコインはそのまま行にする",
#     "1秒ごとに閉じた区切りと行をまとめて保存する",
#     "終わる時に残りの行を保存する",
#     "保存が失敗で終わったら受信も止めて、その例外を送出する"
#   ],
#   "引数": {
#     "store": "保存先", "pairs": "GMOコインの銘柄からBinanceの銘柄への対応",
#     "duration_s": "記録する秒数。Noneなら止める合図まで", "bucket_ms": "Binanceの区切りの長さ",
#     "connect": "接続を開く関数(試験で差し替える)", "stop": "止める合図(Noneなら作る)",
#     "now_ms": "手元の時刻を返す関数", "progress": "進み具合を知らせる関数"
#   },
#   "戻り値": {"stats": "進み具合の数"},
#   "副作用": {"保存先": "行を足す", "通信": "公開の配信へつなぐ"},
#   "エラー": {"sqlite3.Error": "保存できない(他が書き込み中の場合は待ちます)"}
# }
async def run_recorder(
    store: LeadLagStore,
    pairs: Mapping[str, str],
    *,
    duration_s: float | None = None,
    bucket_ms: int = 100,
    connect: Connect = _default_connect,
    stop: asyncio.Event | None = None,
    now_ms: Callable[[], int] = _now_ms,
    progress: Callable[[str], None] | None = None,
) -> RecorderStats:
    stop = stop or asyncio.Event()
    stats = RecorderStats()
    bucketer = TickBucketer(bucket_ms)

    # Binanceの約定を受け取り、区切りに束ねる
    async def binance_session(socket: Any) -> None:
        async for raw in socket:
            parsed = parse_binance_trade(raw)
            if parsed is None:
                continue
            symbol, exch_ms, price, qty, is_buy = parsed
            closed = bucketer.add(symbol, now_ms(), exch_ms, price, qty, is_buy)
            if closed is not None:
                stats.pending.append(closed)
                stats.ticks += 1

    # GMOコインの板と約定を受け取る。つなぐたびに購読し直す
    async def gmo_session(socket: Any) -> None:
        async def subscribe() -> None:
            for message in gmo_subscriptions(list(pairs)):
                await socket.send(message)
                await asyncio.sleep(_GMO_SUBSCRIBE_GAP_S)

        sender = asyncio.create_task(subscribe())
        try:
            async for raw in socket:
                row = parse_gmo(raw, now_ms())
                if row is None:
                    continue
                stats.pending.append(row)
                if isinstance(row, Top):
                    stats.tops += 1
                else:
                    stats.fills += 1
        finally:
            sender.cancel()

    # 1秒ごとに保存する。区切りは受け取りが途絶えても閉じる
    async def writer() -> None:
        last_report = time.monotonic()
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=1.0)
            except TimeoutError:
                pass
            stats.pending.extend(bucketer.flush(now_ms()))
            rows, stats.pending = stats.pending, []
            if rows:
                try:
                    stats.written += store.write(rows)
                except sqlite3.OperationalError as error:
                    # 他が書き込み中の場合だけ、行を残して次の回に回す
                    if "locked" not in str(error):
                        raise
                    log.warning("保存先が使用中のため、次に回します: %s", error)
                    stats.pending = rows + stats.pending
            if progress is not None and time.monotonic() - last_report >= 60:
                last_report = time.monotonic()
                progress(
                    f"区切り {stats.ticks} 気配 {stats.tops} 約定 {stats.fills} "
                    f"保存 {stats.written} つなぎ直し {stats.reconnects}"
                )

    tasks = [
        asyncio.create_task(
            _forever(
                "Binance",
                binance_stream_url(list(pairs.values())),
                connect,
                binance_session,
                stop,
                stats,
            )
        ),
        asyncio.create_task(_forever("GMOコイン", GMO_WS_URL, connect, gmo_session, stop, stats)),
        asyncio.create_task(writer()),
    ]
    saving = tasks[2]
    # 保存の処理が失敗で終わったら、受信だけを続けずに全体を止める
    saving.add_done_callback(lambda _: stop.set())
    try:
        if duration_s is not None:
            try:
                await asyncio.wait_for(stop.wait(), timeout=duration_s)
            except TimeoutError:
                pass
            stop.set()
        else:
            await stop.wait()
    finally:
        stop.set()
        for task in tasks[:2]:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        failed = saving.done() and not saving.cancelled() and saving.exception() is not None
        # 残った区切りと行を保存する。保存が壊れて止まった場合は、書き直さない
        if not failed:
            rows = stats.pending + bucketer.flush(2**62)
            stats.pending = []
            if rows:
                stats.written += store.write(rows)
    if failed:
        raise saving.exception()
    return stats
