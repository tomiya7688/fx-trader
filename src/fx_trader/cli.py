# {
#   "責務": {"cli": "コマンドの引数を読み、各処理を実行する"}
# }
import argparse
import asyncio
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Coroutine
from contextlib import closing, suppress
from dataclasses import asdict, replace
from datetime import date, timedelta
from functools import partial
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

import websockets

from fx_trader import respawn
from fx_trader.backfill import (
    TimeBasisError,
    backfill_executions,
    backfill_fxcm,
    backfill_klines,
    backfill_yahoo,
    clamp_start,
    kline_jobs,
    rebuild_execution_bars,
)
from fx_trader.book import BookAggregator
from fx_trader.book_recorder import flush_books, record_book_stream
from fx_trader.book_storage import BookStore
from fx_trader.config import Config, ConfigError, UnrecoverableError, load_config
from fx_trader.dbcheck import check_databases
from fx_trader.equities import all_symbols, build_exchanges, exchange_name
from fx_trader.http import (
    FetchError,
    Getter,
    HttpStatusError,
    RateLimiter,
    get_bytes,
    limited_get,
)
from fx_trader.live_bars import LiveBarBuilder, LiveBarWriter
from fx_trader.live_check import LIVE_CHECK_FILE, run_live_check
from fx_trader.locks import AlreadyRunning, single_instance
from fx_trader.macro import macro_store
from fx_trader.probe import run_probe, sample_saver
from fx_trader.reconcile import is_check_day, next_reconcile_ms, reconcile
from fx_trader.recorder import (
    QuoteSink,
    poll_products,
    poll_tickers,
    poll_yahoo,
    record_stream,
    watch_stale,
)
from fx_trader.reports import write_quality, write_stats
from fx_trader.sources import SourceError, bitflyer, book_feeds, fxcm, gmo, histdata, yahoo
from fx_trader.sources.yahoo import YahooThrottled
from fx_trader.storage import Store

# 呼び出し間隔(秒)
_GMO_INTERVAL_S = 1.0
_BITFLYER_HISTORY_INTERVAL_S = 1.5
# bitFlyerの公開APIは同じIPから5分間で500回まで。現在価格は5分で250回までにし、
# 約定履歴(1.5秒の間隔で5分に200回)と同時に動いても超えないようにする
_BITFLYER_TICKER_INTERVAL_S = 1.2
# 板の配信で、購読の送信の前に空ける秒数。GMOコインは同じIPから1秒に1件まで
_GMO_BOOK_SUBSCRIBE_S = 1.1
_BITFLYER_BOOK_SUBSCRIBE_S = 0.05
# bitFlyerの板の全体は段が多いため、受信の上限を既定(1MiB)より大きくする
_BITFLYER_BOOK_MAX_BYTES = 8 * 1024 * 1024
_FXCM_INTERVAL_S = 1.0
# Yahoo Financeの足の長さの選択肢
_YAHOO_INTERVALS = tuple(yahoo.RANGES)
# 仮想口座の設定の既定の場所。ファイルがなければ識別子mainの1口座
_DEFAULT_ACCOUNTS = Path("config/accounts.toml")
# CFTCの公式APIの呼び出し間隔(秒)と時間切れ(秒)
_CFTC_INTERVAL_S = 1.0
_CFTC_TIMEOUT_S = 30
# 建玉を取得する開始の報告日の既定値
_COT_SINCE = date(2011, 1, 1)
# 銘柄の一覧で表示する種類の名前
_KIND_NAMES = {"fx": "FX", "spot": "現物", "margin": "証拠金", "futures": "先物"}
# ファイルの取得の時間切れ(秒)
_DOWNLOAD_TIMEOUT_S = 90
# 記録が失敗した時に、再開するまでの待ちの上限と、安定とみなす実行時間(秒)
_MAX_RESTART_DELAY_S = 60
# メンテナンス中に取り直す間隔と、1回の実行で待つ上限(合計12時間)
_MAINTENANCE_WAIT_S = 300
_MAINTENANCE_WAITS = 144
# 取り込みは長く動くため、記録などの書き込みを長めに待つ。短いと途中で落ちる
_IMPORT_BUSY_TIMEOUT_S = 60
_STABLE_RUN_S = 600
# 設定ファイルの既定の場所
_DEFAULT_CONFIG = Path("config/default.toml")
# 呼び出し元がなくなった保存先の確認の終了コード
_ORPHANED_CODE = 3


# {
#   "責務": {"Context": "コマンドが使う設定、時刻、取得関数をまとめる"},
#   "フィールド": {
#     "config": "設定", "config_path": "設定ファイルの場所。別プロセスに渡す",
#     "now_ms": "現在の時刻を返す関数", "gmo_get": "GMOコインの取得関数",
#     "history_get": "bitFlyerの履歴の取得関数", "ticker_get": "bitFlyerの現在価格の取得関数",
#     "download": "FXCMのファイルの取得関数", "cot_download": "CFTCの建玉の取得関数"
#   }
# }
class Context:
    # {
    #   "責務": {"__init__": "取得関数を用意する。テストでは差し替える"},
    #   "処理": ["差し替えがなければ、間隔を守る取得関数を作る"],
    #   "引数": {
    #     "config": "設定", "get": "差し替える取得関数", "now_ms": "固定の現在時刻",
    #     "download": "差し替えるファイル取得関数", "sleep": "差し替える待つ関数",
    #     "config_path": "設定ファイルの場所", "argv": "コマンドに渡した引数。入れ替えに使う"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        config: Config,
        get: Getter | None,
        now_ms: int | None,
        download: Callable[[str], bytes] | None = None,
        sleep: Callable[[float], None] | None = None,
        *,
        config_path: Path = _DEFAULT_CONFIG,
        argv: list[str] | None = None,
    ) -> None:
        self.config = config
        self.argv = list(argv or [])
        self.config_path = config_path
        self.sleep = sleep or time.sleep
        self.now_ms: Callable[[], int] = (
            (lambda: time.time_ns() // 1_000_000) if now_ms is None else (lambda: now_ms)
        )
        self.gmo_get = get or limited_get(RateLimiter(_GMO_INTERVAL_S))
        self.history_get = get or limited_get(RateLimiter(_BITFLYER_HISTORY_INTERVAL_S))
        self.ticker_get = get or limited_get(RateLimiter(_BITFLYER_TICKER_INTERVAL_S))
        # 429のあとの待ちは取得の側で決めるため、その場では再試行しない
        self.yahoo_get = get or limited_get(
            RateLimiter(config.yahoo_symbol_gap_s), user_agent=yahoo.USER_AGENT, retries=0
        )
        self.download = download or partial(
            get_bytes, limiter=RateLimiter(_FXCM_INTERVAL_S), timeout_s=_DOWNLOAD_TIMEOUT_S
        )
        self.cot_download = download or partial(
            get_bytes, limiter=RateLimiter(_CFTC_INTERVAL_S), timeout_s=_CFTC_TIMEOUT_S
        )

    # {
    #   "責務": {"get": "呼び出し先に応じた間隔で取得する"},
    #   "処理": ["約定履歴とbitFlyerとGMOコインで取得関数を選ぶ"],
    #   "引数": {"url": "呼び出し先", "params": "query"},
    #   "戻り値": {"payload": "応答"}
    # }
    def get(self, url: str, params: dict[str, str]) -> object:
        if url.endswith("executions"):
            return self.history_get(url, params)
        if url.startswith(bitflyer.BASE_URL):
            return self.ticker_get(url, params)
        return self.gmo_get(url, params)

    # {
    #   "責務": {"data_dir": "データを置くフォルダを返す"},
    #   "処理": ["データベースの親フォルダを返す"],
    #   "引数": {},
    #   "戻り値": {"path": "フォルダ"}
    # }
    @property
    def data_dir(self) -> Path:
        return self.config.db_path.parent


# {
#   "責務": {"_probe": "実データの確認を実行して表示する"},
#   "処理": ["見本を保存しながら確認する", "結果を表示する"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "全部成功なら0、失敗があれば1"}
# }
def _probe(context: Context, args: argparse.Namespace) -> int:
    samples = context.data_dir / "samples"
    results = run_probe(context.config, sample_saver(context.get, samples), context.now_ms())
    if args.json:
        print(json.dumps([asdict(result) for result in results], ensure_ascii=False, indent=1))
    else:
        for result in results:
            print(f"{'OK ' if result.ok else 'NG '} {result.name}: {result.detail}")
    return 0 if all(result.ok for result in results) else 1


# {
#   "責務": {"_markets": "取得元ごとの取り扱いの全銘柄を表示し、指定があればJSONに保存する"},
#   "処理": [
#     "取得元ごとに一覧を取得する。失敗は理由を表示して次へ進む",
#     "銘柄名と種類を表示する",
#     "指定があれば、取得できた一覧と失敗の理由をJSONに書く"
#   ],
#   "引数": {"context": "実行の情報", "args": "JSONの保存先を含む引数"},
#   "戻り値": {"code": "全部の取得と保存が成功なら0、失敗があれば1"},
#   "副作用": {"ファイル": "指定した場合だけJSONを書く"},
#   "補足": ["失敗した取得元は一覧に入れません。取り扱いがないことと区別するためです"]
# }
def _markets(context: Context, args: argparse.Namespace) -> int:
    fetchers = (
        (gmo.FX_SOURCE, gmo.fetch_fx_symbols),
        (gmo.CRYPTO_SOURCE, gmo.fetch_crypto_symbols),
        (bitflyer.SOURCE, bitflyer.fetch_markets),
    )
    markets: dict[str, list[dict[str, str]]] = {}
    errors: dict[str, str] = {}
    for source, fetch in fetchers:
        try:
            found = fetch(context.get)
        except (FetchError, HttpStatusError, SourceError) as error:
            errors[source] = str(error)
            print(f"{source}: 取得できません: {error}", file=sys.stderr, flush=True)
            continue
        markets[source] = [{"symbol": item.symbol, "kind": item.kind} for item in found]
        print(f"{source}: {len(found)}銘柄", flush=True)
        for item in found:
            print(f"  {item.symbol}  {_KIND_NAMES.get(item.kind, item.kind)}")
    if args.json:
        content = {"fetched_ms": context.now_ms(), "markets": markets, "errors": errors}
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(
                json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        except OSError as error:
            print(f"一覧を保存できません: {args.json}: {error}", file=sys.stderr)
            return 1
        print(f"JSON: {args.json}")
    return 1 if errors else 0


# {
#   "責務": {"_backfill_bitflyer": "bitFlyerの約定履歴を取り込み、1分足を作る"},
#   "処理": [
#     "排他ロックを取る", "銘柄ごとに取り込む。失敗しても次へ進む",
#     "最新の約定が古い銘柄は、理由を表示して取り込みを続ける",
#     "約定が1件もない銘柄は、理由を表示して飛ばす", "足を作り直して件数を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "全部成功なら0、失敗があれば1"},
#   "エラー": {"AlreadyRunning": "約定の取り込みが実行中"}
# }
def _backfill_bitflyer(context: Context, args: argparse.Namespace) -> int:
    code = 0
    with single_instance(context.data_dir / "backfill.lock"):
        with Store(context.config.db_path, busy_timeout_s=_IMPORT_BUSY_TIMEOUT_S) as store:
            for product in context.config.bitflyer_products:
                try:
                    count = backfill_executions(
                        partial(bitflyer.fetch_executions, get=context.history_get),
                        store,
                        product,
                        context.now_ms(),
                        notify=partial(print, flush=True),
                    )
                except (FetchError, HttpStatusError, SourceError, TimeBasisError) as error:
                    print(f"{product}: 失敗: {error}", file=sys.stderr, flush=True)
                    code = 1
                    continue
                if store.execution_time_range(bitflyer.SOURCE, product) is None:
                    print(f"{product}: 約定がないため飛ばしました", flush=True)
                    continue
                bars = rebuild_execution_bars(store, product, context.now_ms())
                print(f"{product}: 約定 {count}件を追加、1分足 {bars}件を更新", flush=True)
    return code


# {
#   "責務": {"_record": "現在価格の記録を、停止されるまで続ける"},
#   "処理": ["気配の記録のロック、ログ、処理番号のファイルで記録を実行する"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "停止の操作で0"},
#   "エラー": {"AlreadyRunning": "記録が実行中"}
# }
def _record(context: Context, args: argparse.Namespace) -> int:
    return _keep_recording(
        context, _run_recorder, lock="recorder.lock", log="record.log", pid="recorder.pid"
    )


# {
#   "責務": {"_record_book": "板と約定の記録を、停止されるまで続ける"},
#   "処理": ["板の記録のロック、ログ、処理番号のファイルで記録を実行する"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "停止の操作で0"},
#   "エラー": {"AlreadyRunning": "板の記録が実行中"}
# }
def _record_book(context: Context, args: argparse.Namespace) -> int:
    return _keep_recording(
        context, _run_book_recorder, lock="book.lock", log="book.log", pid="book.pid"
    )


# {
#   "責務": {"_paper": "仮想取引の常駐を、停止されるまで続ける。注文は送らない"},
#   "処理": [
#     "予測の設定を読む。読めなければ起動しない",
#     "仮想取引のロック、ログ、処理番号のファイルで実行する。失敗したら再開する"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "停止の操作で0"},
#   "エラー": {"AlreadyRunning": "仮想取引が実行中", "ConfigError": "予測の設定が不正"},
#   "補足": ["模型のライブラリは大きいので、使うコマンドの中だけで読み込みます"]
# }
def _paper(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config

    config = load_predict_config(args.predict_config)
    return _keep_recording(
        context,
        partial(_run_paper, config=config),
        lock="paper.lock",
        log="paper.log",
        pid="paper.pid",
    )


# {
#   "責務": {"_run_paper": "資源を抑えて、仮想取引を1回の実行分だけ動かす"},
#   "処理": ["優先度を下げてGPUを隠す", "常駐の本体を実行する"],
#   "引数": {"context": "実行の情報", "config": "予測の設定"},
#   "戻り値": []
# }
async def _run_paper(context: Context, config) -> None:
    from fx_trader.paper import runner

    runner.limit_resources()
    await runner.run_paper(context, config, asyncio.Event())


# {
#   "責務": {"_keep_recording": "同じ記録が1つだけ動くようにして、記録を続ける"},
#   "処理": [
#     "排他ロックを取る", "ログを用意する", "処理番号を書く", "記録を実行する",
#     "保存先の失敗が続いたら、ロックを放してから新しいプロセスに入れ替えて終わる"
#   ],
#   "引数": {
#     "context": "実行の情報", "run": "記録を実行する非同期の関数",
#     "lock": "ロックファイルの名前", "log": "ログファイルの名前",
#     "pid": "処理番号のファイルの名前"
#   },
#   "戻り値": {"code": "停止の操作か、入れ替えの後で0"},
#   "エラー": {"AlreadyRunning": "同じ記録が実行中"}
# }
def _keep_recording(
    context: Context, run: Callable[[Context], Coroutine], *, lock: str, log: str, pid: str
) -> int:
    try:
        with single_instance(context.data_dir / lock):
            _setup_log(context.data_dir / "logs" / log)
            (context.data_dir / pid).write_text(str(os.getpid()), encoding="ascii")
            _record_until_stopped(context, run)
            return 0
    except respawn.NeedsFreshProcess:
        respawn.replace_process(context.data_dir, context.argv)
        return 0


# {
#   "責務": {"_record_until_stopped": "記録が失敗しても、理由を残して再開し続ける"},
#   "処理": [
#     "記録を実行する", "停止の操作なら終わる",
#     "人が直すまで直らない失敗(記録の形が合わないなど)は、再開せずに理由を1回残して送出する",
#     "他の失敗はログに残し、待ちを倍にしながら再開する。長く動いた後は待ちを戻す",
#     "保存先の失敗が続いた場合は、同じプロセスでは直らないので、入れ替えを求める"
#   ],
#   "引数": {"context": "実行の情報", "run": "記録を実行する非同期の関数"},
#   "戻り値": [],
#   "エラー": {
#     "UnrecoverableError": "記録の形が合わないなど、人の対応が要る",
#     "NeedsFreshProcess": "保存先の失敗が続いた"
#   }
# }
def _record_until_stopped(context: Context, run: Callable[[Context], Coroutine]) -> None:
    logger = logging.getLogger("fx_trader")
    delay = 1
    storage_failures = 0
    while True:
        started = time.monotonic()
        try:
            asyncio.run(run(context))
            return
        except KeyboardInterrupt:
            logger.info("停止の操作を受けました")
            return
        except UnrecoverableError as error:
            # 直すまで同じ失敗になるので、再開を繰り返さない
            logger.error("直すまで再開できないため、終了します: %s", error)
            raise
        except Exception as error:
            # 現在の価格と板は後から取れないため、保存の失敗などでも止めたままにしない
            logger.exception("記録が失敗しました。再開します")
            if time.monotonic() - started >= _STABLE_RUN_S:
                storage_failures = 0
            storage_failures = storage_failures + 1 if respawn.is_storage_failure(error) else 0
            if storage_failures >= respawn.STORAGE_FAILURE_LIMIT:
                raise respawn.NeedsFreshProcess(str(error)) from error
        if time.monotonic() - started >= _STABLE_RUN_S:
            delay = 1
        time.sleep(delay)
        delay = min(delay * 2, _MAX_RESTART_DELAY_S)


# {
#   "責務": {"_setup_log": "日ごとのログファイルと画面への出力を設定する"},
#   "処理": ["フォルダを作る", "0時で切り替えるログを追加する"],
#   "引数": {"path": "ログファイル"},
#   "戻り値": [],
#   "副作用": {"logging": "全体のログの設定を変える"}
# }
def _setup_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = TimedRotatingFileHandler(path, when="midnight", backupCount=30, encoding="utf-8")
    # 別プロセスでは画面がないため、ログの二重の書き込みを避ける
    console = [logging.StreamHandler()] if sys.stderr and sys.stderr.isatty() else []
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[file_handler, *console],
    )
    # 接続の詳細な通知は残さない
    logging.getLogger("websockets").setLevel(logging.WARNING)


# {
#   "責務": {"_run_recorder": "FX、bitFlyer、GMOコインの暗号資産の記録を同時に動かす"},
#   "処理": ["保存先を開く", "受信と取得と監視を起動する", "どれかが失敗したら全部止める"],
#   "引数": {"context": "実行の情報"},
#   "戻り値": []
# }
async def _run_recorder(context: Context) -> None:
    config = context.config
    stop = asyncio.Event()
    expected = (
        [(gmo.FX_SOURCE, s) for s in config.gmo_fx_symbols]
        + [(gmo.CRYPTO_SOURCE, s) for s in config.gmo_crypto_symbols]
        + [(bitflyer.SOURCE, s) for s in config.bitflyer_products]
    )
    with Store(config.db_path) as store:
        sink = QuoteSink(store, config.quote_min_interval_ms)
        logging.getLogger("fx_trader").info("記録を開始します: %d銘柄", len(expected))
        async with asyncio.TaskGroup() as group:
            group.create_task(
                record_stream(
                    lambda: websockets.connect(gmo.FX_WS_URL, user_agent_header="fx-trader"),
                    config.gmo_fx_symbols,
                    sink,
                    stop,
                )
            )
            group.create_task(
                poll_products(
                    config.bitflyer_products,
                    partial(bitflyer.fetch_ticker, get=context.ticker_get),
                    sink,
                    stop,
                    interval_s=config.bitflyer_poll_s,
                )
            )
            group.create_task(
                poll_tickers(
                    partial(gmo.fetch_crypto_tickers, config.gmo_crypto_symbols, context.gmo_get),
                    sink,
                    stop,
                    interval_s=config.gmo_crypto_poll_s,
                )
            )
            if all_symbols(config):
                exchanges = build_exchanges(config)
                group.create_task(
                    poll_yahoo(
                        all_symbols(config),
                        partial(_fetch_yahoo, context, exchanges),
                        store,
                        stop,
                        exchange_of=lambda symbol: exchanges[exchange_name(symbol)],
                        now_ms=context.now_ms,
                        interval_s=config.yahoo_poll_s,
                    )
                )
            group.create_task(watch_stale(sink, expected, stop))
            group.create_task(_daily_reconcile(context, stop))


# {
#   "責務": {"_fetch_yahoo": "株式かETFの1分足を1銘柄分取得する"},
#   "処理": ["銘柄の取引所で時刻の基準を確かめながら取得する"],
#   "引数": {"context": "実行の情報", "exchanges": "取引所の表", "symbol": "銘柄"},
#   "戻り値": {"chart": "足と飛ばした件数"}
# }
def _fetch_yahoo(context: Context, exchanges: dict, symbol: str) -> yahoo.Chart:
    return yahoo.fetch_chart(
        symbol, "1m", get=context.yahoo_get, exchange=exchanges[exchange_name(symbol)]
    )


# {
#   "責務": {"_run_book_recorder": "GMOコインの暗号資産とbitFlyerの板と約定の記録を同時に動かす"},
#   "処理": [
#     "板の保存先を開き、2つの取得元で共有する集計を用意する",
#     "記録中の約定の1分足の集計と、失敗しても例外を出さない書き込みを用意する",
#     "取得元ごとの受信、区切りを閉じる処理、届かない銘柄の監視を起動する",
#     "どれかが失敗したら全部止める"
#   ],
#   "引数": {"context": "実行の情報"},
#   "戻り値": [],
#   "エラー": {"ExceptionGroup": "保存の失敗などを含む"}
# }
async def _run_book_recorder(context: Context) -> None:
    config = context.config
    stop = asyncio.Event()
    expected = [(gmo.CRYPTO_SOURCE, s) for s in config.gmo_crypto_symbols] + [
        (bitflyer.SOURCE, s) for s in config.bitflyer_products
    ]
    live = LiveBarBuilder()
    writer = LiveBarWriter(config.live_bar_db_path)
    with BookStore(config.book_db_path) as store, closing(writer):
        books = BookAggregator(config.book_interval_s, config.book_stale_s)
        logging.getLogger("fx_trader").info("板の記録を開始します: %d銘柄", len(expected))
        async with asyncio.TaskGroup() as group:
            group.create_task(
                record_book_stream(
                    lambda: websockets.connect(
                        book_feeds.GMO_WS_URL, user_agent_header="fx-trader"
                    ),
                    gmo.CRYPTO_SOURCE,
                    book_feeds.gmo_subscriptions(config.gmo_crypto_symbols),
                    book_feeds.parse_gmo_book,
                    books,
                    store,
                    stop,
                    subscribe_interval_s=_GMO_BOOK_SUBSCRIBE_S,
                    live=live,
                    live_sink=writer.write,
                )
            )
            group.create_task(
                record_book_stream(
                    lambda: websockets.connect(
                        book_feeds.BITFLYER_WS_URL,
                        user_agent_header="fx-trader",
                        max_size=_BITFLYER_BOOK_MAX_BYTES,
                    ),
                    bitflyer.SOURCE,
                    book_feeds.bitflyer_subscriptions(config.bitflyer_products),
                    book_feeds.parse_bitflyer_book,
                    books,
                    store,
                    stop,
                    subscribe_interval_s=_BITFLYER_BOOK_SUBSCRIBE_S,
                    live=live,
                    live_sink=writer.write,
                )
            )
            group.create_task(flush_books(books, stop))
            group.create_task(watch_stale(books, expected, stop))


# {
#   "責務": {"_maintenance_wait": "メンテナンスの終了を、上限の回数まで待つ関数を作る"},
#   "処理": ["待ち始めを表示し、決まった秒数だけ待つ。上限を超えたら待たない"],
#   "引数": {"sleep": "待つ関数"},
#   "戻り値": {"wait": "待ったらTrue、上限を超えたらFalseを返す関数"}
# }
def _maintenance_wait(sleep: Callable[[float], None]) -> Callable[[], bool]:
    waited = 0

    def wait() -> bool:
        nonlocal waited
        if waited >= _MAINTENANCE_WAITS:
            return False
        if waited == 0:
            print(
                f"取得元がメンテナンス中です。{_MAINTENANCE_WAIT_S // 60}分ごとに取り直します",
                flush=True,
            )
        waited += 1
        sleep(_MAINTENANCE_WAIT_S)
        return True

    return wait


# {
#   "責務": {"_positive_days": "日数の引数を、1以上の整数として読む"},
#   "引数": {"text": "引数の文字列"},
#   "戻り値": {"days": "日数"},
#   "エラー": {"ArgumentTypeError": "1より小さい"}
# }
def _positive_days(text: str) -> int:
    days = int(text)
    if days < 1:
        raise argparse.ArgumentTypeError("1以上の日数を指定してください")
    return days


# {
#   "責務": {"_backfill": "GMOコインの過去の足を取り込む"},
#   "処理": [
#     "排他ロックを取る", "系列ごとに開始日を決めて取り込む",
#     "メンテナンス中は、実行全体で最大12時間まで待って続ける",
#     "件数、飛ばした理由、失敗を表示する。失敗した系列があっても次へ進む"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "全部成功なら0、失敗があれば1"},
#   "エラー": {"AlreadyRunning": "足の取り込みが実行中"}
# }
def _backfill(context: Context, args: argparse.Namespace) -> int:
    code = 0
    wait = _maintenance_wait(context.sleep)
    with single_instance(context.data_dir / "klines.lock"):
        with Store(context.config.db_path, busy_timeout_s=_IMPORT_BUSY_TIMEOUT_S) as store:
            jobs = kline_jobs(context.config, context.gmo_get)
            for source, symbol, price_type, fetch in jobs:
                now_ms = context.now_ms()
                end = gmo.business_date(now_ms)
                days = args.days or context.config.history_days
                start = clamp_start(source, end - timedelta(days=days))
                result = backfill_klines(
                    fetch,
                    store,
                    key=f"{source}:{symbol}:{price_type}",
                    start=start,
                    end=end,
                    now_ms=now_ms,
                    wait=wait,
                )
                print(
                    f"{source} {symbol} {price_type}: {result.days}日、{result.bars}件、"
                    f"失敗{len(result.errors)}件",
                    flush=True,
                )
                for note in result.notes:
                    print(note, flush=True)
                for error in result.errors:
                    print(error, file=sys.stderr, flush=True)
                    code = 1
    return code


# {
#   "責務": {"_settled_ms": "--settled-hours を確定までのミリ秒にする。指定がなければ None"},
#   "引数": {"args": "取り込みの引数"},
#   "戻り値": {"ms": "確定までのミリ秒、または None"}
# }
def _settled_ms(args: argparse.Namespace) -> int | None:
    hours = getattr(args, "settled_hours", None)
    return None if hours is None else int(hours * 3_600_000)


# {
#   "責務": {"_backfill_yahoo": "Yahoo Financeの株式とETFの足を取り込む"},
#   "処理": [
#     "排他ロックを取る", "1分足は足の保存先、補助の5分足と日足は別の保存先を開く",
#     "日足は、銘柄の省略時に外部市場の系列(設定のmacro)も取る。取引所の確認なし、range=20y",
#     "銘柄ごとに取得して保存する。429は60、120、240秒待ち、続けば次の銘柄へ進まず止める",
#     "他の失敗は、理由を表示して次の銘柄へ進む"
#   ],
#   "引数": {"context": "実行の情報", "args": "足の長さと、銘柄の指定を含む引数"},
#   "戻り値": {"code": "全部成功なら0、失敗か止めた場合は1"},
#   "エラー": {"AlreadyRunning": "Yahoo Financeの取り込みが実行中"}
# }
def _backfill_yahoo(context: Context, args: argparse.Namespace) -> int:
    config = context.config
    # 外部市場の系列は日足だけで、長い期間(range=20y)を取る
    macro = config.macro if args.interval == "1d" else {}
    known = [*all_symbols(config), *macro]
    symbols = args.symbol or known
    unknown = sorted(set(symbols) - set(known))
    if unknown:
        print(f"設定にない銘柄です: {', '.join(unknown)}", file=sys.stderr)
        return 1
    exchanges = build_exchanges(config)
    path = config.db_path if args.interval == "1m" else config.yahoo_aux_db_path
    code = 0

    # {
    #   "責務": {"fetch": "429のあとは待って取り直して、1銘柄を取得する"},
    #   "処理": ["取得を、待ちを挟んで繰り返す"],
    #   "引数": {"symbol": "銘柄", "interval": "足の長さ"},
    #   "戻り値": {"chart": "足と飛ばした件数"}
    # }
    def fetch(symbol: str, interval: str) -> yahoo.Chart:
        exchange = None if symbol in macro else exchanges[exchange_name(symbol)]
        return yahoo.fetch_with_backoff(
            lambda: yahoo.fetch_chart(
                symbol,
                interval,
                get=context.yahoo_get,
                exchange=exchange,
                range_=yahoo.MACRO_RANGE if symbol in macro else None,
            ),
            sleep=context.sleep,
        )

    with single_instance(context.data_dir / "yahoo.lock"):
        with Store(path, busy_timeout_s=_IMPORT_BUSY_TIMEOUT_S) as store:
            for symbol in symbols:
                try:
                    result = backfill_yahoo(
                        fetch,
                        store,
                        symbol,
                        context.now_ms(),
                        interval=args.interval,
                        settled_ms=_settled_ms(args),
                    )
                except YahooThrottled as error:
                    print(f"429が続くため止めます: {error}", file=sys.stderr, flush=True)
                    return 1
                except (FetchError, SourceError) as error:
                    print(f"yahoo {symbol}: {error}", file=sys.stderr, flush=True)
                    code = 1
                    continue
                print(
                    f"yahoo {symbol} {args.interval}: {result.bars}件、"
                    f"飛ばした足{result.skipped}件",
                    flush=True,
                )
    return code


# {
#   "責務": {"_backfill_fxcm": "FXCMの2012年以降の1分足を取り込む"},
#   "処理": ["排他ロックを取る", "銘柄ごとに取り込む", "件数と失敗を表示する"],
#   "引数": {"context": "実行の情報", "args": "開始の年を含む引数"},
#   "戻り値": {"code": "失敗がなければ0、あれば1"},
#   "エラー": {"AlreadyRunning": "FXCMの取り込みが実行中"}
# }
def _backfill_fxcm(context: Context, args: argparse.Namespace) -> int:
    code = 0

    # {
    #   "責務": {"fetch": "1週間分のファイルを取得する"},
    #   "処理": ["URLを作って取得する"],
    #   "引数": {"symbol": "銘柄", "year": "年", "week": "週"},
    #   "戻り値": {"body": "圧縮ファイル"}
    # }
    def fetch(symbol: str, year: int, week: int) -> bytes:
        return context.download(fxcm.candle_url(symbol, year, week))

    with single_instance(context.data_dir / "fxcm.lock"):
        with Store(context.config.db_path, busy_timeout_s=_IMPORT_BUSY_TIMEOUT_S) as store:
            for symbol in context.config.gmo_fx_symbols:
                result = backfill_fxcm(fetch, store, symbol, args.from_year, context.now_ms())
                print(
                    f"fxcm {symbol}: {result.weeks}週、{result.bars}件、"
                    f"ファイルなし{result.missing}週、失敗{len(result.errors)}件",
                    flush=True,
                )
                for error in result.errors:
                    print(error, file=sys.stderr, flush=True)
                    code = 1
    return code


# {
#   "責務": {"_fetch_cot": "CFTCの通貨先物の建玉を取得して保存する"},
#   "処理": [
#     "予測の設定から保存先を読み、指定の日からの行を取得して保存する",
#     "取得、検査、保存の失敗は、理由を表示して前のファイルを残す",
#     "行がない通貨がある結果と、前のファイルより後から始まる結果は保存しない"
#   ],
#   "引数": {"context": "実行の情報", "args": "開始の日を含む引数"},
#   "戻り値": {"code": "保存したら0、失敗は1"},
#   "副作用": {"ファイル": "成功した時だけ建玉のCSVを置き換える"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"},
#   "補足": ["模型のライブラリは大きいので、使うコマンドの中だけで読み込みます"]
# }
def _fetch_cot(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.cot import check_replacement, fetch_cot, save_cot

    path = Path(load_predict_config(args.predict_config).orchestration.cot_path)
    try:
        rows = fetch_cot(context.cot_download, args.since)
        # 欠けた結果や短い結果で前の内容を消さない
        check_replacement(path, rows)
        save_cot(path, rows, context.now_ms())
    except (FetchError, HttpStatusError, ValueError, OSError) as error:
        print(f"建玉を更新できません。前のファイルは変えていません: {error}", file=sys.stderr)
        return 1
    days = [row.report_date for row in rows]
    print(f"建玉: {len(rows)}件、報告日 {min(days)} から {max(days)}: {path}")
    return 0


# {
#   "責務": {"_import_histdata": "HistDataの1分足ファイルを取り込む"},
#   "処理": ["ファイルを取り込み、件数を表示する"],
#   "引数": {"context": "実行の情報", "args": "ファイルの場所を含む引数"},
#   "戻り値": {"code": "成功は0、失敗は1"}
# }
def _import_histdata(context: Context, args: argparse.Namespace) -> int:
    with Store(context.config.db_path) as store:
        try:
            count = histdata.import_file(store, args.path)
        except SourceError as error:
            print(error, file=sys.stderr)
            return 1
    print(f"{args.path.name}: {count}件を取り込みました")
    return 0


# {
#   "責務": {"_quality": "品質を判定してレポートを出力する"},
#   "処理": ["判定してCSVに書き、要約を表示する"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"}
# }
def _quality(context: Context, args: argparse.Namespace) -> int:
    directory = context.data_dir / "reports"
    with Store(context.config.db_path) as store:
        for line in write_quality(store, context.config, directory, context.now_ms()):
            print(line)
    print(f"レポート: {directory}")
    return 0


# {
#   "責務": {"_stats": "時間帯ごとの統計を出力する"},
#   "処理": ["統計を書いて場所を表示する"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"}
# }
def _stats(context: Context, args: argparse.Namespace) -> int:
    with Store(context.config.db_path) as store:
        path = write_stats(store, context.config, context.data_dir / "reports", context.now_ms())
    print(f"統計: {path}")
    return 0


# {
#   "責務": {"_run_reconcile": "専用の接続で照合を1回実行する"},
#   "処理": ["保存先を開いて照合する"],
#   "引数": {"context": "実行の情報"},
#   "戻り値": {"failures": "失敗の一覧"}
# }
def _run_reconcile(context: Context) -> list[str]:
    with Store(context.config.db_path) as store:
        return reconcile(context.config, store, context.get, context.now_ms())


# {
#   "責務": {"_reconcile": "照合を実行して失敗を表示する"},
#   "処理": ["照合して結果を表示する"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "失敗がなければ0、あれば1"}
# }
def _reconcile(context: Context, args: argparse.Namespace) -> int:
    failures = _run_reconcile(context)
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"照合が終わりました。失敗{len(failures)}件")
    return 1 if failures else 0


# {
#   "責務": {"_daily_reconcile": "記録の実行中に、毎日7時10分に照合する"},
#   "処理": [
#     "次の時刻まで待つ",
#     "別のスレッドで照合する",
#     "失敗を記録して記録は続ける",
#     "土曜の照合の後は、照合が失敗しても保存先が壊れていないか別プロセスで確認する",
#     "停止の指示の後は、確認を始めない"
#   ],
#   "引数": {"context": "実行の情報", "stop": "停止の指示"},
#   "戻り値": []
# }
async def _daily_reconcile(context: Context, stop: asyncio.Event) -> None:
    logger = logging.getLogger("fx_trader.reconcile")
    while not stop.is_set():
        scheduled_ms = next_reconcile_ms(context.now_ms())
        wait_s = (scheduled_ms - context.now_ms()) / 1000
        try:
            await asyncio.wait_for(stop.wait(), wait_s)
            return
        except TimeoutError:
            pass
        try:
            failures = await asyncio.to_thread(_run_reconcile, context)
        except Exception:
            # 照合の失敗で価格の記録を止めない
            logger.exception("照合に失敗しました")
        else:
            logger.info("照合が終わりました。失敗%d件", len(failures))
            for failure in failures:
                logger.warning(failure)
        if is_check_day(scheduled_ms) and not stop.is_set():
            await _weekly_check(context, logger, stop)


# {
#   "責務": {"_check_command": "保存先の確認を別プロセスで実行するコマンドを返す"},
#   "処理": ["今のPythonで、同じ設定のcheck-dbを実行する引数にする"],
#   "引数": {"context": "実行の情報"},
#   "戻り値": {"command": "コマンド"}
# }
def _check_command(context: Context) -> list[str]:
    command = [sys.executable, "-m", "fx_trader", "--config", str(context.config_path)]
    return [*command, "check-db", "--exit-with-stdin"]


# {
#   "責務": {"_weekly_check": "保存先が壊れていないか、優先度を下げた別プロセスで確認する"},
#   "処理": [
#     "check-dbを、通常以下の優先度の別プロセスで始める",
#     "終わりか停止の指示を待つ。停止の指示と取り消しでは、別プロセスを終わらせる",
#     "掛かった時間と結果をログに残す。問題があるか失敗した場合はERRORにする"
#   ],
#   "引数": {"context": "実行の情報", "logger": "照合のログ", "stop": "停止の指示"},
#   "戻り値": [],
#   "副作用": {"process": "別プロセスを起動して、終わらせる"},
#   "補足": [
#     "確認は保存先の全部を読むので、記録の処理のイベントループでは実行しません",
#     "確認の失敗で価格の記録を止めません",
#     "標準入力は開いたままにします。記録の処理が強制終了されると閉じ、確認も終わります"
#   ]
# }
async def _weekly_check(context: Context, logger: logging.Logger, stop: asyncio.Event) -> None:
    if sys.platform == "win32":
        priority = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    else:
        priority = {"preexec_fn": partial(os.nice, 5)}
    started = time.monotonic()
    try:
        process = await asyncio.create_subprocess_exec(
            *_check_command(context),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=os.environ | {"PYTHONIOENCODING": "utf-8"},
            **priority,
        )
    except OSError:
        logger.exception("保存先の確認を始められません")
        return
    output = asyncio.create_task(process.stdout.read())
    stopped = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait((output, stopped), return_when=asyncio.FIRST_COMPLETED)
        if output.done():
            code = await process.wait()
            logger.log(
                logging.INFO if code == 0 else logging.ERROR,
                "保存先の確認が終わりました: %.1f秒、終了コード%d\n%s",
                time.monotonic() - started,
                code,
                output.result().decode("utf-8", errors="replace").strip(),
            )
    finally:
        stopped.cancel()
        if process.returncode is None:
            logger.warning(
                "停止するため、保存先の確認を中止します: %.1f秒", time.monotonic() - started
            )
            with suppress(ProcessLookupError):
                process.kill()
        process.stdin.close()
        # 出力を最後まで読み、終わりを待って、接続を残さない
        await output
        await process.wait()


# {
#   "責務": {"_exit_when_stdin_closes": "呼び出し元がなくなったら、処理を終わるようにする"},
#   "処理": ["別のスレッドで標準入力を読み、閉じられたら終了コード3で終わる"],
#   "引数": {},
#   "戻り値": [],
#   "副作用": {"process": "標準入力が閉じると、処理を終わらせる"},
#   "補足": [
#     "強制終了された呼び出し元は別プロセスを止められないので、確認の側で終わります",
#     "終了の時に止まらないように、Pythonの入力の入れ物を使わずに読みます"
#   ]
# }
def _exit_when_stdin_closes() -> None:
    # {
    #   "責務": {"watch": "標準入力の終わりを待って、処理を終わらせる"},
    #   "処理": ["終わりか読み込みの失敗まで読む", "処理を終わらせる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def watch() -> None:
        with suppress(OSError):
            while os.read(0, 1024):
                pass
        os._exit(_ORPHANED_CODE)

    threading.Thread(target=watch, daemon=True).start()


# {
#   "責務": {"_check_db": "保存先が壊れていないか確認して、結果を表示する"},
#   "処理": [
#     "指定があれば、標準入力が閉じた時に処理を終わるようにする",
#     "価格、板と約定、仮想取引の記録、記録中の約定の足の保存先を読み取り専用で調べる",
#     "問題がない結果は標準出力、問題は標準エラーに表示する",
#     "問題があれば、何も削除も修復もしていないことと、手順の場所を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "問題がなければ0、壊れているか確認できなければ1"}
# }
def _check_db(context: Context, args: argparse.Namespace) -> int:
    if args.exit_with_stdin:
        _exit_when_stdin_closes()
    results = check_databases(context.config)
    for result in results:
        stream = sys.stdout if result.ok else sys.stderr
        print(f"{result.name} {result.path}: {result.message}", file=stream, flush=True)
    if all(result.ok for result in results):
        return 0
    print(
        "保存先の削除も修復もしていません。"
        "手順は docs/features/data-collection.md の「保存先の確認」を見てください",
        file=sys.stderr,
    )
    return 1


# {
#   "責務": {"_check_live_bars": "記録中の約定の足を確かめ、銘柄ごとの合否を表示して書く"},
#   "処理": [
#     "価格の保存先を読み取り専用で開いて確かめる",
#     "結果を価格の保存先と同じフォルダに書き、銘柄ごとに表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"},
#   "補足": ["毎日の照合も同じ確認をします。合格した銘柄は、仮想取引の判定の口座が使えます"]
# }
def _check_live_bars(context: Context, args: argparse.Namespace) -> int:
    with Store.read_only(context.config.db_path) as market:
        checks = run_live_check(context.config, market, context.now_ms())
    for check in checks:
        verdict = "合格" if check.passed else "不合格"
        print(
            f"{check.source} {check.symbol}: {verdict} そろった分{check.covered_minutes}"
            f" 足がある分{check.bar_minutes} 一致{check.matched} 割合{check.ratio:.4f}"
        )
    print(f"結果: {context.data_dir / LIVE_CHECK_FILE}")
    return 0


# {
#   "責務": {"_paper_report": "仮想取引の分析と判断の材料のレポートを書く"},
#   "処理": [
#     "記録と価格を読み取り専用で開く",
#     "終了の日の指定がなければ締めた最後の取引日、開始の日の指定がなければ最初の記録の日にする",
#     "レポートを作って、仮想の判定の結果、除いた日の負けの注意、保存先を表示する"
#   ],
#   "引数": {
#     "context": "実行の情報",
#     "args": "開始の日と終了の日(取引日。指定なしはNone)を含む引数"
#   },
#   "戻り値": {"code": "成功は0、記録を読めないか期間が不正なら1"},
#   "エラー": {"ConfigError": "予測の設定が不正"},
#   "補足": ["注文と設定は変えません。保存先はレポートのフォルダのanalysis-終了の日です"]
# }
def _paper_report(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.paper import analysis
    from fx_trader.paper.store import PaperStore, day_text
    from fx_trader.predict.config import load_predict_config

    config = load_predict_config(args.predict_config)
    epoch = date(1970, 1, 1)
    from_day = None if args.from_date is None else (args.from_date - epoch).days
    to_day = None if args.to_date is None else (args.to_date - epoch).days
    try:
        with (
            PaperStore.read_only(context.config.paper_db_path) as paper,
            Store.read_only(context.config.db_path) as market,
        ):
            last_day = paper.latest_daily_day() if to_day is None else to_day
            if last_day is None:
                print(
                    "締めた取引日の記録がありません。--toで終了の日を指定してください",
                    file=sys.stderr,
                )
                return 1
            first_day = from_day
            if first_day is None:
                found = paper.first_day()
                first_day = last_day if found is None else min(found, last_day)
            if first_day > last_day:
                print("開始の日が終了の日より後です", file=sys.stderr)
                return 1
            report = analysis.build_report(paper, market, config, first_day, last_day)
    except (sqlite3.Error, ConfigError) as error:
        print(f"仮想取引の記録か価格を読めません: {error}", file=sys.stderr)
        return 1
    directory = context.data_dir / "reports" / "paper" / f"analysis-{day_text(last_day)}"
    analysis.write_analysis(report, directory)
    print(f"仮想取引の分析: 取引日 {day_text(first_day)} から {day_text(last_day)}(仮想)")
    evidence = report["evidence"]
    minimum = evidence["criteria_values"]["min_days"]
    for name, period in (("全期間", evidence["main"]), ("今の組み合わせ", evidence["current"])):
        if period is None:
            print(f"仮想の判定の口座の{name}: 採用された組み合わせがありません")
            continue
        caution = "" if period["caution"] is None else f" {period['caution']}"
        print(
            f"仮想の判定の口座の{name}: {period['result']}{caution}"
            f" 対象の日{period['days']}(必要{minimum}) 除いた日{len(period['excluded'])}"
            f" 仮想の損益{period['total_yen']:+,.2f}円"
            f" 除いた日の仮想の損益{period['excluded_pnl_yen']:+,.2f}円"
        )
    print(f"出力: {directory}")
    print("注文と設定は変えません")
    return 0


# {
#   "責務": {"_train": "指定の手法と全部の方式の版を学習して検証し、組ごとの要約を表示する"},
#   "処理": [
#     "予測の設定を読む。特徴の群の指定があれば、設定の群より優先する",
#     "進み具合を表示しながら学習する",
#     "成功した組ごとに1行の要約を表示し、その後で失敗した試行ごとに理由を表示する",
#     "試行を保存できない場合は、理由と、保存できなかった内容を表示する"
#   ],
#   "引数": {
#     "context": "実行の情報",
#     "args": "銘柄、時間幅、取得元、手法の一覧、特徴の群(指定なしはNone)を含む引数"
#   },
#   "戻り値": {"code": "全部成功は0、1件でも失敗があるか保存の失敗は1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"},
#   "補足": ["模型のライブラリは大きいので、使うコマンドの中だけで読み込みます"]
# }
def _train(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.evaluate import ResultNotSaved, train

    config = load_predict_config(args.predict_config)
    if args.feature_groups is not None:
        config = replace(config, feature_groups=args.feature_groups)
    with (
        Store(context.config.db_path) as store,
        macro_store(context.config.yahoo_aux_db_path) as macro,
    ):
        try:
            records = train(
                store,
                config,
                context.data_dir / "models",
                symbol=args.symbol,
                horizon_min=args.horizon,
                source=args.source,
                methods=args.method,
                now_ms=context.now_ms(),
                progress=partial(print, flush=True),
                feature_groups=args.feature_groups,
                data_config=context.config,
                shuffle_runs=args.shuffle_runs,
                macro_store=macro,
            )
        except ResultNotSaved as error:
            return _show_unsaved(error, error.records)
    for record in (record for record in records if record["status"] == "ok"):
        results = record["results"]
        trades, ratio = results["trades"], results["daily"]["win_day_ratio"]
        print(
            f"{record['method']} {record['decision']} 取引 {trades['count']}件、"
            f"費用後の損益の合計 {trades['total_pnl_rate']:+.4%}、"
            f"勝ちの日 {'なし' if ratio is None else f'{ratio:.1%}'}、"
            f"採用 {'する' if record['adopted'] else 'しない'}、版: {record['version']}"
        )
        failed_names = [
            name
            for name, passed in results["criteria"].items()
            if name != "adopted" and passed is False
        ]
        if failed_names:
            guard = results["guard"]
            print(f"  満たさない基準: {', '.join(failed_names)}(試行数 {guard['trial_count']})")
    failed = [record for record in records if record["status"] != "ok"]
    for record in failed:
        # 途中で除いた手法の失敗は、手法の名前を持つ
        method = f"{record['method']}: " if "method" in record else ""
        print(f"学習に失敗しました: {method}{record['reason']}", file=sys.stderr)
    return 1 if failed else 0


# {
#   "責務": {"_names": "カンマ区切りの名前を、空でない一覧にする"},
#   "処理": ["カンマで分けて前後の空白を除く", "空の名前と重複を断る"],
#   "引数": {"text": "カンマ区切りの名前"},
#   "戻り値": {"names": "指定の順の名前"},
#   "エラー": {"ArgumentTypeError": "空の名前、重複"}
# }
def _names(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",")]
    if not all(names):
        raise argparse.ArgumentTypeError(f"空の名前があります: {text!r}")
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"名前が重複しています: {text}")
    return names


# {
#   "責務": {"_print_random": "組の乱数基準と、試行数の補正つきの判定を表示する"},
#   "処理": ["前と後の乱数の上位5%と比べた結果を出す", "補正した水準での差の判定を出す"],
#   "引数": {"pair": "比較の行。randomとguardがなければ何も出さない"},
#   "戻り値": {},
#   "副作用": {"標準出力": "乱数基準の行を出す"}
# }
def _print_random(pair: dict) -> None:
    def show(value: float | None) -> str:
        return "なし" if value is None else f"{value:+.4%}"

    for label in ("before", "after"):
        drawn = pair[label].get("random")
        if drawn:
            mark = "超えた" if drawn["beats"] else "超えない"
            print(f"  {label}: 乱数の上位5%({drawn['runs']}回) {show(drawn['p95'])} {mark}")
    guard = pair.get("guard")
    if guard:
        verdict = "超えた" if guard["difference_exceeds"] else "超えない"
        print(
            f"  試行数 {guard['trial_count']}の補正(水準 {guard['level']:.4f}): "
            f"差 {show(guard['difference'])} が乱数の差の点 "
            f"{show(guard['difference_threshold'])} を{verdict}、"
            f"後は補正した乱数を{'超えた' if guard['after_beats_random'] else '超えない'}"
        )


# {
#   "責務": {"_compare_guard": "前と後の版を乱数基準と試行数の補正つきで比べ、結果を表示する"},
#   "処理": ["設定を読む", "比べて試行を記録する", "組ごとに前と後の1日の平均損益を表示する"],
#   "引数": {"context": "実行の情報", "args": "前と後の版の名前を含む引数"},
#   "戻り値": {"code": "成功は0、比べられなければ1"}
# }
def _compare_guard(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.compare_guard import run_compare
    from fx_trader.predict.config import load_predict_config

    config = load_predict_config(args.predict_config)
    with Store(context.config.db_path) as store:
        try:
            record = run_compare(
                store,
                context.data_dir / "models",
                config,
                args.before,
                args.after,
                context.now_ms(),
                build_exchanges(context.config),
                args.random_runs,
                weight_before=args.ignore_weight != "before",
                weight_after=args.ignore_weight != "after",
            )
        except (ValueError, FileNotFoundError) as error:
            print(f"比べられません: {error}", file=sys.stderr)
            return 1
    print(f"試した組: {record['pair_count']}")
    for pair in record["pairs"]:
        before, after = pair["before"]["mean"], pair["after"]["mean"]

        def show(value: float | None) -> str:
            return "なし" if value is None else f"{value:+.4%}"

        print(
            f"{pair['symbol']} {pair['horizon_min']}分 {pair['method']} {pair['decision']}: "
            f"前 {show(before)} 後 {show(after)}"
        )
        _print_random(pair)
    return 0


# {
#   "責務": {"_methods": "学習のコマンドの手法の指定を、手法の一覧にする"},
#   "処理": [
#     "allは全部の手法にする",
#     "それ以外はカンマで分けて前後の空白を除く",
#     "知らない名前と重複を断る"
#   ],
#   "引数": {"text": "カンマ区切りの手法か、all"},
#   "戻り値": {"methods": "指定の順の手法の一覧"},
#   "エラー": {"ArgumentTypeError": "知らない名前、空の名前、重複"},
#   "補足": ["他のコマンドで模型のライブラリを読まないように、手法の一覧はここで読み込みます"]
# }
def _methods(text: str) -> list[str]:
    from fx_trader.predict.models import METHODS

    if text.strip() == "all":
        return list(METHODS)
    names = [name.strip() for name in text.split(",")]
    unknown = [name for name in names if name not in METHODS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"知らない手法です: {unknown}。使える手法: {', '.join(METHODS)}、all"
        )
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"手法が重複しています: {text}")
    return names


# {
#   "責務": {"_feature_groups": "学習のコマンドの特徴の群の指定を、群の一覧にする"},
#   "処理": [
#     "noneは空の一覧にする",
#     "それ以外はカンマで分けて前後の空白を除く",
#     "重複と知らない名前を断り、列を作る順に並べる"
#   ],
#   "引数": {"text": "カンマ区切りの群の名前か、none"},
#   "戻り値": {"groups": "群の名前の一覧"},
#   "エラー": {"ArgumentTypeError": "知らない名前、空の名前、重複"},
#   "補足": ["他のコマンドで計算のライブラリを読まないように、群の一覧はここで読み込みます"]
# }
def _feature_groups(text: str) -> tuple[str, ...]:
    from fx_trader.predict.features import ordered_groups

    if text.strip() == "none":
        return ()
    names = [name.strip() for name in text.split(",")]
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"特徴の群が重複しています: {text}")
    try:
        return ordered_groups(names)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


# {
#   "責務": {"_show_unsaved": "保存できなかった試行の理由と内容を表示する"},
#   "処理": ["理由を標準エラーに、内容の一覧をJSONで標準出力に表示する"],
#   "引数": {"error": "保存の失敗の例外", "records": "保存できなかった試行の内容の一覧"},
#   "戻り値": {"code": "1"}
# }
def _show_unsaved(error: Exception, records: list[dict]) -> int:
    print(error, file=sys.stderr)
    print(json.dumps(records, ensure_ascii=False, indent=1))
    return 1


# {
#   "責務": {"_final_check": "版の最終確認を1回だけ実行して、結果を表示する"},
#   "処理": [
#     "確認して記録を表示する",
#     "拒否と使用済みは理由を表示する",
#     "結果を保存できない場合も、理由と結果を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "版を含む引数"},
#   "戻り値": {"code": "成功は0、拒否、使用済み、失敗、保存の失敗は1"}
# }
def _final_check(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.evaluate import FinalCheckRejected, ResultNotSaved, final_check
    from fx_trader.predict.trials import HoldoutUsed

    with (
        Store(context.config.db_path) as store,
        macro_store(context.config.yahoo_aux_db_path) as macro,
    ):
        try:
            record = final_check(
                store,
                context.data_dir / "models",
                args.version,
                now_ms=context.now_ms(),
                fx_holidays=context.config.fx_holidays,
                exchanges=build_exchanges(context.config),
                macro_store=macro,
            )
        except ResultNotSaved as error:
            return _show_unsaved(error, error.records)
        except (FinalCheckRejected, HoldoutUsed, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
    print(json.dumps(record, ensure_ascii=False, indent=1))
    return 0 if record["status"] == "ok" else 1


# {
#   "責務": {"_freeze_version": "版と、確かめる開始と、必要な取引の数を固定して表示する"},
#   "処理": ["開始の日の0時(UTC)を時刻にして固定する", "できない場合は理由を表示する"],
#   "引数": {"context": "実行の情報", "args": "版、開始の日、取引の数を含む引数"},
#   "戻り値": {"code": "固定できれば0、できなければ1"},
#   "副作用": {"データベース": "試行を1件保存する"}
# }
def _freeze_version(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.forward import ForwardCheckRejected, freeze_version

    since_ms = (args.since - date(1970, 1, 1)).days * 86_400_000
    with Store(context.config.db_path) as store:
        try:
            record = freeze_version(
                store,
                context.data_dir / "models",
                args.version,
                since_ms=since_ms,
                min_trades=args.min_trades,
                now_ms=context.now_ms(),
            )
        except ForwardCheckRejected as error:
            print(error, file=sys.stderr)
            return 1
    print(json.dumps(record, ensure_ascii=False, indent=1))
    return 0


# {
#   "責務": {"_forward_check": "固定した版を確かめて、途中の値か判定を表示する"},
#   "処理": ["確かめて表示する", "できない場合は理由を表示する"],
#   "引数": {"context": "実行の情報", "args": "版を含む引数"},
#   "戻り値": {"code": "途中の値か判定を表示できれば0、できなければ1"},
#   "副作用": {"データベース": "判定した時だけ試行を1件保存する"}
# }
def _forward_check(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.forward import ForwardCheckRejected, forward_check

    with (
        Store(context.config.db_path) as store,
        macro_store(context.config.yahoo_aux_db_path) as macro,
    ):
        try:
            record = forward_check(
                store,
                context.data_dir / "models",
                args.version,
                now_ms=context.now_ms(),
                fx_holidays=context.config.fx_holidays,
                exchanges=build_exchanges(context.config),
                macro_store=macro,
            )
        except ForwardCheckRejected as error:
            print(error, file=sys.stderr)
            return 1
    print(json.dumps(record, ensure_ascii=False, indent=1))
    return 0


# {
#   "責務": {"_predict": "保存した版の最新の予測をJSONで表示する"},
#   "処理": [
#     "最新の予測を作る",
#     "予測がなければ理由を表示する",
#     "有限でない値はJSONのnullにして表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "版を含む引数"},
#   "戻り値": {"code": "予測を表示したら0、できなければ1"}
# }
def _predict(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.registry import ModelMismatch, predict_latest

    with (
        Store(context.config.db_path) as store,
        macro_store(context.config.yahoo_aux_db_path) as macro,
    ):
        try:
            prediction = predict_latest(
                store,
                context.data_dir / "models",
                args.version,
                context.now_ms(),
                build_exchanges(context.config),
                macro_store=macro,
            )
        except (ModelMismatch, ValueError, KeyError, OSError) as error:
            print(f"予測できません: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
    if prediction is None:
        print(
            "予測できません: 最新の足が古いか、予測の時刻の特徴に必要な足がそろっていないか、"
            "版の時間幅で予想しない時刻です",
            file=sys.stderr,
        )
        return 1
    values = {
        name: None if isinstance(value, float) and not math.isfinite(value) else value
        for name, value in asdict(prediction).items()
    }
    print(json.dumps(values, ensure_ascii=False, indent=1, allow_nan=False))
    return 0


# {
#   "責務": {"_portfolio": "版の組み合わせを選び、確かめる期間で判定して試行を記録する"},
#   "処理": [
#     "候補を集め、品質の判定を通る銘柄の版から選び、試行を1件記録する",
#     "選んだ版の数、選ぶ期間と確かめる期間の勝ちの日の割合と1日の平均、採用の可否を表示する",
#     "失敗した場合は理由を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "取得元のカンマ区切りを含む引数"},
#   "戻り値": {"code": "記録の状態がokなら0、失敗は1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _portfolio(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.portfolio import run_portfolio

    config = load_predict_config(args.predict_config)
    with Store(context.config.db_path) as store:
        record = run_portfolio(
            store,
            context.data_dir / "models",
            config,
            args.source,
            context.now_ms(),
            exchanges=build_exchanges(context.config),
            data_config=context.config,
        )
    if record["status"] != "ok":
        print(f"組み合わせを選べません: {record['reason']}", file=sys.stderr)
        return 1

    # {
    #   "責務": {"text": "期間の成績を1行の文にする"},
    #   "処理": ["勝ちの日の割合と1日の平均を、ない場合はなしにする"],
    #   "引数": {"summary": "期間の成績"},
    #   "戻り値": {"text": "文"}
    # }
    def text(summary: dict) -> str:
        ratio, mean = summary["win_day_ratio"], summary["mean"]
        ratio_text = "なし" if ratio is None else f"{ratio:.1%}"
        mean_text = "なし" if mean is None else f"{mean:+,.0f}円"
        return f"勝ちの日 {ratio_text}、1日の平均 {mean_text}、取引 {summary['trades']}件"

    print(f"選んだ版: {len(record['chosen'])}件(候補 {len(record['candidates'])}件)")
    print(f"選ぶ期間: {text(record['select'])}")
    print(f"確かめる期間: {text(record['confirm'])}")
    print(f"採用: {'する' if record['adopted'] else 'しない'}")
    return 0


# {
#   "責務": {"_orchestrate": "予想役を3方式で合算し、選ぶ期間で比べて試行を記録する"},
#   "処理": [
#     "銘柄と時間幅ごとに比べて、試行を1件ずつ記録する",
#     "方式ごとの1日の平均、取引、採用の印を表示する",
#     "版がない場合は理由を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "取得元と建てる判定の方式を含む引数"},
#   "戻り値": {"code": "全部の試行がokなら0、版がないか失敗があれば1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _orchestrate(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.orchestrate_blend import run_orchestration

    config = load_predict_config(args.predict_config)
    with (
        Store(context.config.db_path) as store,
        macro_store(context.config.yahoo_aux_db_path) as macro,
    ):
        records = run_orchestration(
            store,
            context.data_dir / "models",
            config,
            args.source,
            context.now_ms(),
            decision=args.decision,
            progress=print,
            exchanges=build_exchanges(context.config),
            strategies=args.strategies,
            macro_store=macro,
        )
    if not records:
        print("合算できる版がありません。先に学習します", file=sys.stderr)
        return 1
    names = {"equal": "均等", "performance": "成績で重み付け", "learned": "学習で重み付け"}
    for record in records:
        label = f"{record['symbol']} {record['horizon_min']}分"
        if record["status"] != "ok":
            print(f"{label}: 比べられません: {record['reason']}", file=sys.stderr)
            continue
        print(f"{label}: 選ぶ期間の行 {record['rows']}件、予想役 {len(record['experts_list'])}個")
        for key, text in names.items():
            row = record["methods"][key]
            mean = row["summary"]["mean"]
            mean_text = "なし" if mean is None else f"{mean:+,.0f}円"
            mark = {None: "基準", True: "採用", False: "採用しない"}[row["adopted"]]
            print(f"  {text}: 1日の平均 {mean_text}、取引 {row['summary']['trades']}件 ({mark})")
    return 0 if all(record["status"] == "ok" for record in records) else 1


# {
#   "責務": {"_strategies": "生成戦略と乱数売買を過去データで回し、基準と場面ごとの表を表示する"},
#   "処理": [
#     "最終確認の境目より前の足で、乱数売買の分布と各戦略の成績を求める",
#     "--recordの時だけ、取引と試した数を保存する。実口座には流さない"
#   ],
#   "引数": {"context": "実行の情報", "args": "取得元、銘柄、時間幅、日数、回数を含む引数"},
#   "戻り値": {"code": "成功は0、回せなければ1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _strategies(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config
    from fx_trader.strategies.command import render, run_strategies

    config = load_predict_config(args.predict_config)
    with Store(context.config.db_path) as store:
        try:
            result = run_strategies(
                store,
                config,
                source=args.source,
                symbol=args.symbol,
                horizon_min=args.horizon,
                days=args.days,
                runs=args.runs,
                names=args.names,
                seed=args.seed,
                trades_per_day=args.trades_per_day,
                record=args.record,
                now_ms=context.now_ms(),
                exchanges=build_exchanges(context.config),
                progress=print,
                from_ledger=args.from_ledger,
            )
        except ValueError as error:
            print(f"回せません: {error}", file=sys.stderr)
            return 1
    print(render(result))
    return 0


# {
#   "責務": {"_compare": "前と後の版を同じ期間で比べ、組と群の結果を表示して試行を記録する"},
#   "処理": [
#     "予測の設定を読み、比べて試行を1件記録する",
#     "失敗した場合は理由を表示する",
#     "比べた組の数、組ごとの前と後の成績、群ごとの判定を表示する",
#     "試行を保存できない場合は、理由と、保存できなかった内容を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "前と後の版の一覧を含む引数"},
#   "戻り値": {"code": "記録の状態がokなら0、失敗と保存の失敗は1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _compare(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.compare import run_compare
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.evaluate import ResultNotSaved
    from fx_trader.predict.report import adoption_text, horizon_text

    config = load_predict_config(args.predict_config)
    with Store(context.config.db_path) as store:
        try:
            record = run_compare(
                store,
                context.data_dir / "models",
                config,
                args.before,
                args.after,
                context.now_ms(),
                build_exchanges(context.config),
                args.random_runs,
                args.seed,
                weight_before=args.weight in ("both", "before"),
                weight_after=args.weight in ("both", "after"),
            )
        except ResultNotSaved as error:
            return _show_unsaved(error, error.records)
    if record["status"] != "ok":
        print(f"比べられません: {record['reason']}", file=sys.stderr)
        return 1

    # {
    #   "責務": {"change": "前の値と後の値を、1つの文にする"},
    #   "処理": ["値がない場合は、なしにする"],
    #   "引数": {"pair": "比較の行", "key": "成績の項目", "form": "値の表示の形式"},
    #   "戻り値": {"text": "文"}
    # }
    def change(pair: dict, key: str, form: str) -> str:
        values = (pair[side][key] for side in ("before", "after"))
        return " → ".join("なし" if value is None else format(value, form) for value in values)

    pairs = record["pairs"]
    higher = sum((pair["difference"]["mean"] or 0) > 0 for pair in pairs)
    print(f"比べた組: {len(pairs)}件(後の1日の平均損益が上の組: {higher}件)")
    for pair in pairs:
        print(
            f"{pair['symbol']} {horizon_text(pair['horizon_min'])} {pair['source']} "
            f"{pair['method']} {pair['decision']}: "
            f"1日の平均 {change(pair, 'mean', '+.4%')}、"
            f"勝ちの日 {change(pair, 'win_day_ratio', '.1%')}、"
            f"取引 {change(pair, 'trades', 'd')}、"
            f"最悪の日 {change(pair, 'worst', '+.4%')}、"
            f"行の数 {change(pair, 'rows', 'd')}"
        )
        _print_random(pair)
    for group in record["groups"]:
        print(
            f"群 {group['group']}: 上回った組 {group['wins']}/{group['tested']}、"
            f"採用 {adoption_text(group)}"
        )
    return 0


# {
#   "責務": {"_compare_exits": "版ごとの決済の方式を比べ、選んだ方式を表示して試行を記録する"},
#   "処理": [
#     "予測の設定を読み、比べて試行を1件記録する",
#     "版ごとに、選んだ方式と、選ぶ期間と確かめる期間の成績を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "版の一覧を含む引数"},
#   "戻り値": {"code": "記録の状態がokなら0、失敗と保存の失敗は1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _compare_exits(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.compare import run_compare_exits
    from fx_trader.predict.report import exit_text, horizon_text

    record = _run_method_comparison(context, args, run_compare_exits)
    if record is None:
        return 1
    print(f"試した条件: {record['tried_conditions']}件")
    for row in record["compared"]:
        chosen = row["chosen"]
        widths = (chosen["take_profit_atr"], chosen["trail_start_atr"], chosen["trail_gap_atr"])
        print(
            f"{row['symbol']} {horizon_text(row['horizon_min'])} {row['version']}: "
            f"選んだ方式 {exit_text(chosen['exit_rule'])}"
            f"(利益確定、開始、幅のATRの倍率 {', '.join(f'{width:g}' for width in widths)})"
        )
        print(f"  選ぶ期間: {_account_text(chosen)}")
        print(f"  確かめる期間: {_account_text(row['confirm'])}")
    _print_carry_note(record)
    return 0


# {
#   "責務": {"_compare_positions": "2つの建玉の数え方を比べ、結果を表示して試行を記録する"},
#   "処理": [
#     "予測の設定を読み、比べて試行を1件記録する",
#     "数え方ごとの選ぶ期間の成績と、反対の向きの割合を表示する",
#     "選んだ数え方の確かめる期間の成績と、設定に残すposition_modeを表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "版の一覧を含む引数"},
#   "戻り値": {"code": "記録の状態がokなら0、失敗と保存の失敗は1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"},
#   "補足": ["設定ファイルは書き換えません"]
# }
def _compare_positions(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.compare import run_compare_positions
    from fx_trader.predict.report import mode_text

    record = _run_method_comparison(context, args, run_compare_positions)
    if record is None:
        return 1
    print(f"試した条件: {record['tried_conditions']}件")
    for mode, row in record["modes"].items():
        share = row["opposite_share"]
        share_text = "なし" if share is None else f"{share:.1%}"
        print(f"{mode_text(mode)}: {_account_text(row)}、反対の向きの割合 {share_text}")
    chosen = record["chosen_mode"]
    print(f"選んだ数え方: {mode_text(chosen)}")
    print(f"確かめる期間: {_account_text(record['confirm'])}")
    current = record["config"]["position_mode"]
    advice = "今の値のままです" if chosen == current else f"{chosen} に変えます(今は {current})"
    print(f"config/predict.toml の position_mode: {advice}")
    _print_carry_note(record)
    return 0


# {
#   "責務": {
#     "_compare_orchestration": "予想の合算を比べ、選んだ条件と判定を表示して試行を記録する"
#   },
#   "処理": [
#     "予測の設定を読み、比べて試行を1件記録する。--allow-missing-extrasを渡す",
#     "試した条件の数、外した版、組ごとの追加の予想役、条件ごとの選ぶ期間の成績を表示する",
#     "選んだ条件、偶然の確率(判定の値と2通りの値)、確かめる期間の成績、採用の印を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "版の一覧と、準備の不足を許す印を含む引数"},
#   "戻り値": {"code": "記録の状態がokなら0、失敗と保存の失敗は1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"},
#   "補足": [
#     "設定ファイルは書き換えず、最終確認の期間は使いません",
#     "追加の予想役の準備の不足は、許す印がなければ重い処理の前に失敗にします"
#   ]
# }
def _compare_orchestration(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.compare import run_compare_orchestration
    from fx_trader.predict.report import condition_text, overfit_text

    run = partial(run_compare_orchestration, allow_missing_extras=args.allow_missing_extras)
    record = _run_method_comparison(context, args, run)
    if record is None:
        return 1
    print(f"試した条件: {record['tried_conditions']}件")
    for row in record["dropped"]:
        print(f"外した版: {row['version']}: {row['reason']}")
    for group in record["groups"]:
        _print_extra_experts(group)
    for row in record["conditions"]:
        print(f"{condition_text(row['name'])}(選ぶ期間): {_account_text(row['select'])}")
    print(f"選んだ条件: {condition_text(record['selected'])}")
    overfit = record["overfit"]
    limit = record["orchestration"]["pbo_max"]
    probability = overfit["probability"]
    shown = "" if probability is None else f"{probability:.1%}、"
    print(f"偶然の確率: {shown}{overfit_text(overfit, limit)}")
    for key, label in (("all", "全部の条件"), ("selectable", "合算の条件だけ")):
        part = overfit[key]["probability"]
        text = "判定できません" if part is None else f"{part:.1%}"
        print(f"  {label}: {text}")
    for row in record["conditions"]:
        if row["confirm"] is not None:
            print(f"{condition_text(row['name'])}(確かめる期間): {_account_text(row['confirm'])}")
    print(f"採用: {'する' if record['adopted'] else 'しない'}")
    _print_carry_note(record)
    return 0


# {
#   "責務": {"_print_extra_experts": "合算の比較の組の、追加の予想役の状態を表示する"},
#   "処理": [
#     "使った予想役と、表の行のうち値がある割合を1行にする",
#     "値なしの予想役は、理由を1行ずつにする"
#   ],
#   "引数": {"group": "組の記録"},
#   "戻り値": [],
#   "補足": ["追加の予想役の記録がない組は、何も表示しません"]
# }
def _print_extra_experts(group: dict) -> None:
    extra = group.get("extra")
    if not extra:
        return
    used = "、".join(f"{name} {extra['value_share'][name]:.1%}" for name in extra["experts"])
    head = f"追加の予想役: {group['venue_symbol']} {group['horizon_min']}分"
    print(f"{head}: 使用 {used or 'なし'}")
    for name, reason in extra["unavailable"].items():
        print(f"{head}: 値なし {name}: {reason}")


# {
#   "責務": {"_run_method_comparison": "方式の比較を実行して、失敗の理由を表示する"},
#   "処理": [
#     "予測の設定を読み、指定の比較を実行する",
#     "失敗と、試行を保存できない場合は、理由を表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "版の一覧を含む引数", "run": "記録する比較の関数"},
#   "戻り値": {"record": "成功した試行。失敗はNone"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _run_method_comparison(
    context: Context, args: argparse.Namespace, run: Callable[..., dict]
) -> dict | None:
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.evaluate import ResultNotSaved

    config = load_predict_config(args.predict_config)
    with Store(context.config.db_path) as store:
        try:
            record = run(
                store, context.data_dir / "models", config, args.versions, context.now_ms()
            )
        except ResultNotSaved as error:
            _show_unsaved(error, error.records)
            return None
    if record["status"] != "ok":
        print(f"比べられません: {record['reason']}", file=sys.stderr)
        return None
    return record


# {
#   "責務": {"_account_text": "口座の成績を1行の文にする"},
#   "処理": ["日の平均、勝ちの日の割合、合計、最悪の日を、ない場合はなしにして並べる"],
#   "引数": {"row": "成績(円)"},
#   "戻り値": {"text": "文"}
# }
def _account_text(row: dict) -> str:
    # {
    #   "責務": {"shown": "値を指定の形式にする"},
    #   "処理": ["値がなければなしにする"],
    #   "引数": {"key": "成績の項目", "form": "表示の形式"},
    #   "戻り値": {"text": "文字"}
    # }
    def shown(key: str, form: str) -> str:
        return "なし" if row[key] is None else format(row[key], form)

    return (
        f"1日の平均 {shown('mean', '+,.0f')}円、勝ちの日 {shown('win_day_ratio', '.1%')}、"
        f"損益の合計 {shown('total', '+,.0f')}円、最悪の日 {shown('worst', '+,.0f')}円、"
        f"取引 {row['trades']}件"
    )


# {
#   "責務": {"_print_carry_note": "持ち越しの費用を確かめていない比較に、注意を表示する"},
#   "処理": ["確認の印がFalseの場合だけ表示する"],
#   "引数": {"record": "比較の試行"},
#   "戻り値": []
# }
def _print_carry_note(record: dict) -> None:
    if record.get("carry_verified") is False:
        print("1日後の版を含みます。持ち越しの費用は未確認です。")


# {
#   "責務": {"_versions": "比較のコマンドの版の指定を、版の一覧にする"},
#   "処理": ["カンマで分けて前後の空白を除く", "空の名前と重複を断る"],
#   "引数": {"text": "カンマ区切りの版の名前"},
#   "戻り値": {"versions": "指定の順の版の名前"},
#   "エラー": {"ArgumentTypeError": "空の名前か重複"}
# }
def _versions(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",")]
    if not all(names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"版の名前が空か重複しています: {text}")
    return names


# {
#   "責務": {"_external_experts": "公開手法の予想役を過去データで測り、結果を表示する"},
#   "処理": ["最終確認の境目より前の足で測る。--recordの時だけ試した数を保存する"],
#   "引数": {"context": "実行の情報", "args": "取得元、銘柄、時間幅、日数、回数を含む引数"},
#   "戻り値": {"code": "成功は0、測れなければ1"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _external_experts(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.external.command import run_externals
    from fx_trader.external.evaluate import render
    from fx_trader.predict.config import load_predict_config

    config = load_predict_config(args.predict_config)
    with Store(context.config.db_path) as store:
        try:
            result = run_externals(
                store,
                config,
                source=args.source,
                symbol=args.symbol,
                horizon_min=args.horizon,
                days=args.days,
                runs=args.runs,
                names=args.names,
                record=args.record,
                now_ms=context.now_ms(),
                exchanges=build_exchanges(context.config),
                progress=print,
            )
        except ValueError as error:
            print(f"測れません: {error}", file=sys.stderr)
            return 1
    print(render(result))
    return 0


# {
#   "責務": {"_compare_adaptive": "従来の適応と、階層的な縮めを使う新しい適応を、複数銘柄で比べる"},
#   "処理": [
#     "最終確認の境目より前の足で比べる。--recordの時だけ試した数を保存する",
#     "表を表示し、--jsonがあればJSONを書く(-は標準出力)"
#   ],
#   "引数": {"context": "実行の情報", "args": "取得元、銘柄、時間幅、手法などを含む引数"},
#   "戻り値": {"code": "成功は0、比べられなければ1"},
#   "副作用": {"ファイル": "--jsonのファイルを書く"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _compare_adaptive(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.adaptive_command import render_compare, run_compare_adaptive
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.diagnose import to_json

    config = load_predict_config(args.predict_config)
    with Store(context.config.db_path) as store:
        try:
            result = run_compare_adaptive(
                store,
                config,
                source=args.source,
                symbols=args.symbols,
                horizon_min=args.horizon,
                now_ms=context.now_ms(),
                from_year=args.from_year,
                hl_days=args.hl_days,
                methods=args.methods,
                max_rows=args.max_rows,
                carry=not args.no_carry,
                record=args.record,
                exchanges=build_exchanges(context.config),
                progress=print,
                feature_groups=args.feature_groups,
            )
        except ValueError as error:
            print(f"比べられません: {error}", file=sys.stderr)
            return 1
    print(render_compare(result))
    if args.json == "-":
        print(to_json(result))
    elif args.json:
        Path(args.json).write_text(to_json(result), encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0


# {
#   "責務": {"_diagnose_options": "--sharesの文字列から診断の設定を作る"},
#   "引数": {"shares": "割合の文字列の一覧かNone", "delays": "約定の遅れ(分)の文字列の一覧かNone"},
#   "戻り値": {"options": "DiagnoseOptions。Noneなら既定(None)"},
#   "エラー": {"ValueError": "数にできない、0から1の外"}
# }
def _diagnose_options(shares, delays=None):
    from dataclasses import replace

    from fx_trader.predict.diagnose import DiagnoseOptions

    if not shares and not delays:
        return None
    options = DiagnoseOptions()
    if shares:
        values = tuple(float(item) for item in shares)
        if not all(0 < value <= 1 for value in values):
            raise ValueError("--shares は0より大きく1以下にします")
        options = DiagnoseOptions(shares=values)
    if delays:
        late = tuple(int(item) for item in delays)
        if any(value < 0 for value in late):
            raise ValueError("--delays は0以上にします")
        options = replace(options, delays=late)
    return options


# {
#   "責務": {"_diagnose": "診断(IC、十分位、場面、適応運用)を過去データで行い、表とJSONで出す"},
#   "処理": [
#     "最終確認の境目より前の足で診断する。--recordの時だけ試した数を保存する",
#     "表を表示し、--jsonがあればJSONを書く(-は標準出力)"
#   ],
#   "引数": {"context": "実行の情報", "args": "取得元、銘柄、時間幅、段階、手法などを含む引数"},
#   "戻り値": {"code": "成功は0、診断できなければ1"},
#   "副作用": {"ファイル": "--jsonのファイルを書く"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _diagnose(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config
    from fx_trader.predict.diagnose import render, to_json
    from fx_trader.predict.diagnose_command import run_diagnose

    config = load_predict_config(args.predict_config)
    # 学習の標本重み(時間減衰)。診断の手法が参照する既定を設定する
    from fx_trader.predict import timeweight

    train_halflife = args.train_halflife
    if train_halflife in ("none", "auto"):
        halflife = None if train_halflife == "none" else train_halflife
    else:
        halflife = float(train_halflife)
    timeweight.set_default_halflife(halflife)
    with Store(context.config.db_path) as store:
        try:
            result = run_diagnose(
                store,
                config,
                source=args.source,
                symbol=args.symbol,
                horizon_min=args.horizon,
                now_ms=context.now_ms(),
                stages=() if args.stage == "all" else (args.stage,),
                from_year=args.from_year,
                hl_days=args.hl_days,
                methods=args.methods,
                max_rows=args.max_rows,
                record=args.record,
                exchanges=build_exchanges(context.config),
                progress=print,
                feature_groups=args.feature_groups,
                options=_diagnose_options(args.shares, args.delays),
            )
        except ValueError as error:
            print(f"診断できません: {error}", file=sys.stderr)
            return 1
    print(render(result))
    if args.json == "-":
        print(to_json(result))
    elif args.json:
        Path(args.json).write_text(to_json(result), encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0


# {
#   "責務": {"_report": "予測の試行のレポートを出力する"},
#   "処理": ["全部の試行と、設定の銘柄の段階をHTMLにして場所を表示する"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"}
# }
def _report(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.predict.report import write_report

    with Store(context.config.db_path) as store:
        directory = context.data_dir / "reports"
        path = write_report(store, directory, context.now_ms(), context.config)
    print(f"レポート: {path}")
    return 0


# {
#   "責務": {"_ledger_report": "記録と成績のレポートを出力し、記録のファイルを複製する"},
#   "処理": ["HTMLとCSVのレポートを書く", "記録のファイルのバックアップを作る"],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"}
# }
def _ledger_report(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.ledger.backup import backup_ledger
    from fx_trader.ledger.report import write_ledger_report

    with Store(context.config.db_path) as store:
        path = write_ledger_report(store, context.data_dir / "reports", context.now_ms())
    backup = backup_ledger(context.config.db_path, context.data_dir / "backups", context.now_ms())
    print(f"記録のレポート: {path}")
    print(f"バックアップ: {backup}")
    return 0


# {
#   "責務": {"_pnl_report": "記録から口座ごとの円の損益と落ち込みを表示する(読むだけ)"},
#   "処理": [
#     "保存先が無ければ、記録が無い旨を表示して終える。ファイル・親フォルダは作らない",
#     "保存先があれば読み取り専用で開き、損益の文字を表示する。内容は変えない"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"},
#   "副作用": {"表示": "損益の文字、または保存先が無い旨"},
#   "エラー": {"sqlite3.OperationalError": "保存先があるが開けない(壊れている等)"}
# }
def _pnl_report(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.ledger.report import pnl_summary_text

    # 読むだけの命令なので、無い保存先を新しく作らない(Store() は作ってしまう)
    db_path = context.config.db_path
    if not Path(db_path).exists():
        shown = Path(db_path).as_posix()
        print(f"記録がありません: 保存先 {shown} が無いため、ファイルは作りません")
        return 0
    with Store.read_only(db_path) as store:
        print(pnl_summary_text(store))
    return 0


# {
#   "責務": {"_status": "状態の画面を開くか、コマンドで緊急停止する"},
#   "処理": [
#     "stopなら、画面と同じ仕組みで緊急停止を依頼する",
#     "serveはPySide6の画面を開く(設計書の方式)",
#     "webは127.0.0.1だけでHTMLの画面を配る(補助)"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0は成功、1は受け付けられなかった"}
# }
def _status(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.status.server import StatusApp, run_stop, serve

    status_path = context.data_dir / "status.sqlite3"
    if args.action == "stop":
        return run_stop(context.config.db_path, status_path, context.now_ms())
    if args.action == "serve":
        from fx_trader.status.gui import run_gui

        return run_gui(context.config.db_path, status_path)
    serve(StatusApp(context.config.db_path, status_path, context.now_ms), args.port)
    return 0


# {
#   "責務": {"_services": "常駐する処理の状態の確認・起動・停止・再起動・見張りを行う"},
#   "処理": ["services/runner.run に操作を渡す"],
#   "引数": {"context": "実行の文脈", "args": "action・names・--loop"},
#   "戻り値": ["終了コード"],
#   "副作用": ["プロセスを起動・終了する"]
# }
def _services(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.services.runner import run

    return run(
        args.action,
        args.names,
        Path("config/services.toml"),
        Path.cwd(),
        context.data_dir,
        args.loop,
    )


# {
#   "責務": {"_modes": "保存したモード変更から、今の運用モードを表示する"},
#   "処理": [
#     "モード変更の記録を読み、口座の識別子ごとに状態を復元して、1行ずつ表示する",
#     "口座が複数ある時は、識別子の見出しを付ける"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"}
# }
def _modes(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.ledger.analytics import account_ids
    from fx_trader.ledger.journal import load
    from fx_trader.ledger.records import ACCOUNT_MAIN, ModeChange
    from fx_trader.modes.state import changes_for, restore
    from fx_trader.modes.status import describe

    with Store(context.config.db_path) as store:
        changes = load(store, ModeChange)
    names = account_ids(changes) or [ACCOUNT_MAIN]
    for name in names:
        # 口座が複数ある時は、口座の識別子を見出しにして、口座ごとに表示する
        if len(names) > 1:
            print(f"[{name}]")
        print("\n".join(describe(restore(changes_for(changes, name)))))
    return 0


# {
#   "責務": {"_allocation": "今の商品の順位と割合を表示する。--reviewで時期なら見直して保存する"},
#   "処理": [
#     "保存した見直しを復元する",
#     "--review なら、取引と予測の結果を読み、見直しの時期なら順位と割合を決めて保存する",
#     "今の順位と割合を、1行ずつ表示する"
#   ],
#   "引数": {"context": "実行の情報", "args": "引数"},
#   "戻り値": {"code": "0"}
# }
def _allocation(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.allocation.config import load_allocation_config
    from fx_trader.allocation.state import (
        known_symbols,
        restore,
        restore_reviews,
        review_if_due,
    )
    from fx_trader.allocation.status import describe
    from fx_trader.ledger.analytics import join_outcomes
    from fx_trader.ledger.journal import load
    from fx_trader.ledger.records import Outcome, Prediction, Trade

    config = load_allocation_config(args.allocation_config)
    with Store(context.config.db_path) as store:
        state = restore(*restore_reviews(store))
        if args.review:
            trades = load(store, Trade)
            pairs = join_outcomes(load(store, Prediction), load(store, Outcome))
            review_if_due(
                store, state, context.now_ms(), known_symbols(config, trades), trades, pairs, config
            )
    print("\n".join(describe(state, config)))
    return 0


# {
#   "責務": {"_live_inner": "保存した鍵から実口座の業者の接続を作る。呼ばれた時だけ部品に触れる"},
#   "処理": [
#     "設定が有効な時だけ wire_live から呼ばれる。それ以前は鍵の保存先と通信の関数に触れない",
#     "鍵が揃えば GMO コインFX の接続を作り、揃わなければ None を返す"
#   ],
#   "戻り値": {"broker": "業者の接続。鍵が無ければNone"},
#   "補足": ["有効・無効は設定ファイル(config/live.toml)だけで決まる。コマンドの引数では決めない"]
# }
def _live_inner():
    from fx_trader.brokers.gmo_https import https_get
    from fx_trader.runtime.live_wire import gmo_fx_inner
    from fx_trader.status.credentials import WindowsCredentialStore

    # 鍵の保存先は、ここで初めて作る(呼ばれるまで Windows の部品に触れない)
    return gmo_fx_inner(WindowsCredentialStore(), https_get)()


# {
#   "責務": {"_run_virtual": "採用した版で、仮想口座の運用を停止の操作まで続ける"},
#   "処理": [
#     "二重起動を防ぐロックを取り、ログと処理番号のファイルを用意する",
#     "版の指定が無ければ(常駐)、固定した版を調べる。無くても運転へ進み、後で調べ直す",
#     "設定を読み、実口座の設定(設定と同じ場所の live.toml)を渡して仮想運用の常駐を実行する"
#   ],
#   "引数": {
#     "context": "実行の情報",
#     "args": "版の名前(複数)、運用モード、口座、決済日の脚(任意)の設定ファイルを含む引数"
#   },
#   "戻り値": {"code": "停止の操作で0"},
#   "エラー": {"AlreadyRunning": "仮想運用が実行中", "ConfigError": "設定が読めないか不正"}
# }
def _run_virtual(context: Context, args: argparse.Namespace) -> int:
    from fx_trader.modes.config import load_modes_config
    from fx_trader.paper import runner
    from fx_trader.predict.config import load_predict_config
    from fx_trader.runtime import app
    from fx_trader.runtime.accounts import load_accounts_config
    from fx_trader.runtime.live_wire import LiveSettings
    from fx_trader.runtime.settlement_sell import load_settlement_settings

    # 決済日の脚は指定した時だけ。設定の誤りはロックや記録の前に止める
    settlement = None if args.settlement is None else load_settlement_settings(args.settlement)
    # 実口座の設定は設定と同じ場所の live.toml。有効かは運転の組み立てがこのファイルを読んで決める
    live = LiveSettings(
        path=context.config_path.parent / "live.toml",
        inner=_live_inner,
        clock=context.now_ms,
    )
    # 口座の設定は、指定がなければ既定のファイルがある時だけ読む。なければmainの1口座
    accounts_path = args.accounts or _DEFAULT_ACCOUNTS
    accounts = (
        load_accounts_config(accounts_path)
        if args.accounts is not None or accounts_path.is_file()
        else None
    )
    with single_instance(context.data_dir / "runtime.lock"):
        _setup_log(context.data_dir / "logs" / "runtime.log")
        (context.data_dir / "runtime.pid").write_text(str(os.getpid()), encoding="ascii")
        predict_config = load_predict_config(args.predict_config)
        versions, find_versions = args.versions, None
        if not versions:
            find_versions = _version_finder(context, predict_config)
            try:
                versions = find_versions()
            except sqlite3.Error as error:
                logging.getLogger("fx_trader").warning("版を決める記録を読めません: %s", error)
        return app.run_virtual(
            db_path=context.config.db_path,
            status_path=context.data_dir / "status.sqlite3",
            models_root=context.data_dir / "models",
            versions=versions,
            clock=context.now_ms,
            sleep=context.sleep,
            predict_config=predict_config,
            modes_config=load_modes_config(args.modes_config),
            fx_holidays=context.config.fx_holidays,
            accounts=accounts,
            macro_db_path=context.config.yahoo_aux_db_path,
            paper_db_path=context.config.paper_db_path,
            idle_symbols=runner.configured_symbols(context.config),
            find_versions=find_versions,
            live=live,
            settlement=settlement,
        )


# {
#   "責務": {"_version_finder": "常駐の仮想運用の版を調べる関数を作る"},
#   "処理": ["paperと同じく優先度を下げてGPUを隠す", "固定した版、無ければ判定の口座の版を返す"],
#   "引数": {"context": "実行の情報", "predict_config": "予測の設定"},
#   "戻り値": {"find": "版の一覧(まだ無ければ空)を返す関数"}
# }
def _version_finder(context: Context, predict_config) -> Callable[[], list[str]]:
    from fx_trader.paper import runner
    from fx_trader.runtime import resident

    runner.limit_resources()

    # {
    #   "責務": {"find": "版を1回調べる"},
    #   "処理": ["固定のファイルと記録から版を求める"],
    #   "引数": {},
    #   "戻り値": {"versions": "版の一覧。まだ無ければ空"}
    # }
    def find() -> list[str]:
        return resident.pinned_versions(
            context.data_dir / "virtual_versions.json",
            db_path=context.config.db_path,
            paper_db_path=context.config.paper_db_path,
            models_root=context.data_dir / "models",
            predict_config=predict_config,
            symbols=runner.configured_symbols(context.config),
            now_ms=context.now_ms(),
        )

    return find


# {
#   "責務": {"build_parser": "コマンドと引数の定義を作る"},
#   "処理": ["共通の引数とコマンドを追加する"],
#   "引数": {},
#   "戻り値": {"parser": "引数の定義"}
# }
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m fx_trader")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument(
        "--predict-config",
        type=Path,
        default=Path("config/predict.toml"),
        help="予測の設定ファイル",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe", help="公開APIを実データで確かめる")
    probe.add_argument("--json", action="store_true", help="JSONで出力する")
    probe.set_defaults(run=_probe)
    markets = commands.add_parser("markets", help="取り扱いの全銘柄を表示する")
    markets.add_argument("--json", type=Path, metavar="パス", help="結果を保存するJSONファイル")
    markets.set_defaults(run=_markets)
    record = commands.add_parser("record", help="現在価格を記録し続ける")
    record.set_defaults(run=_record)
    book = commands.add_parser("record-book", help="板と約定を記録し続ける")
    book.set_defaults(run=_record_book)
    # 先行遅行の記録と模擬、固定した版の確かめ、発表の暦の取得。登録はそれぞれの部品に置く
    from fx_trader.brokers.check_key import add_parser as add_check_key_parser
    from fx_trader.events.fetch import add_parser as add_events_parser
    from fx_trader.leadlag.command import add_parser as add_leadlag_parser
    from fx_trader.predict.carry_command import add_parser as add_carry_parser
    from fx_trader.predict.carry_forward import add_parser as add_carry_forward_parser
    from fx_trader.predict.frozen_command import add_parser as add_frozen_parser
    from fx_trader.predict.spread_profile import add_parser as add_spread_parser

    add_leadlag_parser(commands)
    add_events_parser(commands)
    add_frozen_parser(commands)
    add_carry_parser(commands)
    add_carry_forward_parser(commands)
    add_spread_parser(commands)
    add_check_key_parser(commands)
    paper = commands.add_parser("paper", help="記録中の価格で仮想取引を続ける(注文は送らない)")
    paper.set_defaults(run=_paper)
    analysis = commands.add_parser(
        "paper-report", help="仮想取引の分析と、判断の材料のレポートを出す"
    )
    analysis.add_argument(
        "--from",
        dest="from_date",
        type=date.fromisoformat,
        help="最初の取引日(YYYY-MM-DD)。省略時は最初の記録の日",
    )
    analysis.add_argument(
        "--to",
        dest="to_date",
        type=date.fromisoformat,
        help="最後の取引日(YYYY-MM-DD)。省略時は締めた最後の取引日",
    )
    analysis.set_defaults(run=_paper_report)
    history = commands.add_parser("backfill-bitflyer", help="bitFlyerの約定履歴を取り込む")
    history.set_defaults(run=_backfill_bitflyer)
    klines = commands.add_parser("backfill", help="GMOコインの過去の足を取り込む")
    klines.add_argument(
        "--days", type=_positive_days, help="直近の日数だけを調べる(省略時は設定のhistory_days)"
    )
    klines.set_defaults(run=_backfill)
    old = commands.add_parser("backfill-fxcm", help="FXCMの過去の1分足を取り込む")
    old.add_argument("--from-year", type=int, default=fxcm.FIRST_YEAR, help="開始の年")
    old.set_defaults(run=_backfill_fxcm)
    stocks = commands.add_parser("backfill-yahoo", help="Yahoo Financeの株式とETFの足を取り込む")
    stocks.add_argument("--interval", choices=_YAHOO_INTERVALS, default="1m", help="足の長さ")
    stocks.add_argument("--symbol", action="append", help="銘柄(複数回指定できる。省略は全部)")
    stocks.add_argument(
        "--settled-hours",
        type=float,
        default=None,
        help="日足を確定とみなすまでの時間(省略は足の長さ24時間。米国株は引けの6.5時間)",
    )
    stocks.set_defaults(run=_backfill_yahoo)
    positions = commands.add_parser("fetch-cot", help="CFTCの通貨先物の建玉を取得する")
    positions.add_argument(
        "--since", type=date.fromisoformat, default=_COT_SINCE, help="開始の報告日(YYYY-MM-DD)"
    )
    positions.set_defaults(run=_fetch_cot)
    files = commands.add_parser("import-histdata", help="HistDataの1分足ファイルを取り込む")
    files.add_argument("path", type=Path)
    files.set_defaults(run=_import_histdata)
    quality = commands.add_parser("quality", help="品質を判定してレポートを出す")
    quality.set_defaults(run=_quality)
    stats = commands.add_parser("stats", help="時間帯ごとの統計を出す")
    stats.set_defaults(run=_stats)
    check = commands.add_parser("reconcile", help="直近の足と約定を取り直して照合する")
    check.set_defaults(run=_reconcile)
    database = commands.add_parser("check-db", help="保存先が壊れていないか確認する(読み取り専用)")
    database.add_argument(
        "--exit-with-stdin",
        action="store_true",
        help="標準入力が閉じたら終わる。記録の処理が別プロセスで実行する時に使う",
    )
    database.set_defaults(run=_check_db)
    live = commands.add_parser(
        "check-live-bars", help="記録中の約定の足を照合で確定した足と比べ、合否を書く"
    )
    live.set_defaults(run=_check_live_bars)
    train = commands.add_parser("train", help="予測の版を学習して過去データで検証する")
    train.add_argument("--symbol", required=True, help="銘柄")
    train.add_argument("--horizon", type=int, required=True, help="予想の時間幅(分)")
    train.add_argument("--source", required=True, help="学習の取得元")
    train.add_argument(
        "--method",
        type=_methods,
        default="all",
        help="手法。カンマ区切りかall(省略時)。全部の建てる判定の方式で評価する。"
        "allに含むtcnはPyTorchが必要",
    )
    train.add_argument(
        "--feature-groups",
        type=_feature_groups,
        default=None,
        help="追加の特徴の群。カンマ区切りかnone。指定すると設定のfeature_groupsより優先する。省略時は設定の値",
    )
    train.add_argument(
        "--shuffle-runs",
        type=int,
        default=None,
        help="ラベルのシャッフル検定の回数。0で行わない。省略時は設定の値(既定は0)。重い",
    )
    train.set_defaults(run=_train)
    compare_guard = commands.add_parser(
        "compare-guard", help="前と後の版を、乱数基準と試行数の補正つきで同じ検証の期間で比べる"
    )
    compare_guard.add_argument("--before", required=True, type=_names, help="前の版。カンマ区切り")
    compare_guard.add_argument("--after", required=True, type=_names, help="後の版。カンマ区切り")
    compare_guard.add_argument(
        "--random-runs", type=int, default=0, help="乱数売買の回数。0より大きいと上位5%%と比べる"
    )
    compare_guard.add_argument(
        "--ignore-weight",
        choices=("before", "after"),
        help="指定の側は合図の重みを使わず、重み1で建てる。同じ版を前と後に指定すると重み付けの有無を比べる",
    )
    compare_guard.set_defaults(run=_compare_guard)
    strategies = commands.add_parser(
        "strategies", help="生成戦略と乱数売買を過去データで回し、基準と表を出す"
    )
    strategies.add_argument("--source", required=True, help="取得元")
    strategies.add_argument("--symbol", required=True, help="銘柄")
    strategies.add_argument("--horizon", type=int, default=60, help="時間幅(分)")
    strategies.add_argument("--days", type=int, default=730, help="評価の日数")
    strategies.add_argument("--runs", type=int, default=1000, help="乱数売買の回数")
    strategies.add_argument(
        "--names", type=_names, default=(), help="戦略。カンマ区切り。省略は全部"
    )
    strategies.add_argument("--seed", type=int, default=0, help="乱数の種")
    strategies.add_argument("--trades-per-day", type=float, default=1.0, help="乱数売買の1日の回数")
    strategies.add_argument("--record", action="store_true", help="取引と試した数を保存する")
    strategies.add_argument(
        "--from-ledger", action="store_true", help="仮想運用の口座別の成績表を並べて出す"
    )
    strategies.set_defaults(run=_strategies)
    external = commands.add_parser(
        "external-experts", help="公開手法の予想役を過去データで測る(IC、乱数基準、関門)"
    )
    external.add_argument("--source", required=True, help="取得元")
    external.add_argument("--symbol", required=True, help="銘柄")
    external.add_argument("--horizon", type=int, default=60, help="時間幅(分)")
    external.add_argument("--days", type=int, default=730, help="測る日数")
    external.add_argument("--runs", type=int, default=None, help="乱数売買の回数。省略は設定から")
    external.add_argument(
        "--names", type=_names, default=(), help="予想役。カンマ区切り。省略は全部"
    )
    external.add_argument("--record", action="store_true", help="試した数を保存する")
    external.set_defaults(run=_external_experts)
    diagnose = commands.add_parser(
        "diagnose",
        help="特徴のIC、十分位、手法×場面、適応運用を、未来を使わず費用後で診断する",
    )
    diagnose.add_argument(
        "--source", required=True, help="取得元(FXはfxcm、暗号資産はgmo_cryptoなど)"
    )
    diagnose.add_argument("--symbol", required=True, help="銘柄")
    diagnose.add_argument("--horizon", type=int, default=60, help="時間幅(分)")
    diagnose.add_argument(
        "--stage", choices=("ic", "decile", "scene", "adaptive", "all"), default="all",
        help="段階。省略は全部",
    )  # fmt: skip
    diagnose.add_argument(
        "--from-year", type=int, default=None, help="この年(UTC)以降の価格だけを使う"
    )
    diagnose.add_argument("--hl-days", type=float, default=60.0, help="適応の半減期(日)")
    diagnose.add_argument(
        "--train-halflife", default="none",
        help="学習の標本重みの半減期。none(減衰なし)、日数、auto(内側の歩進で90/180/365/730日/なしから選ぶ)",
    )  # fmt: skip
    diagnose.add_argument(
        "--max-rows", type=int, default=None, help="新しい方から、行数をこれまでにする"
    )
    diagnose.add_argument(
        "--methods",
        type=_names,
        default=[],
        help="組み込みに加える手法。外部の予想役の名前。カンマ区切り",
    )
    diagnose.add_argument(
        "--feature-groups", type=_names, default=None, help="特徴の群。省略は設定のfeature_groups"
    )
    diagnose.add_argument(
        "--shares", type=_names, default=None,
        help="十分位の段階で建てる両端の割合。カンマ区切り(例 0.05,0.1)。省略は0.1,0.2,0.5",
    )  # fmt: skip
    diagnose.add_argument(
        "--delays", type=_names, default=None,
        help="約定の遅れ(分)。カンマ区切り(例 0,5,15)。両端の損益を、遅れて入った場合も出す",
    )  # fmt: skip
    diagnose.add_argument("--json", default=None, help="結果のJSONの書き出し先。-は標準出力")
    diagnose.add_argument("--record", action="store_true", help="試した数を保存する")
    diagnose.set_defaults(run=_diagnose)
    compare_adaptive = commands.add_parser(
        "compare-adaptive",
        help="従来の適応と、階層的な縮めを使う新しい適応を、複数銘柄で費用後に比べる",
    )
    compare_adaptive.add_argument(
        "--source", required=True, help="取得元(暗号資産はgmo_cryptoなど)"
    )
    compare_adaptive.add_argument(
        "--symbols", required=True, type=_names, help="銘柄。カンマ区切り(例 BTC,ETH)"
    )
    compare_adaptive.add_argument("--horizon", type=int, default=240, help="時間幅(分)")
    compare_adaptive.add_argument(
        "--from-year", type=int, default=None, help="この年(UTC)以降の価格だけを使う"
    )
    compare_adaptive.add_argument("--hl-days", type=float, default=60.0, help="従来の半減期(日)")
    compare_adaptive.add_argument(
        "--max-rows", type=int, default=None, help="新しい方から、行数をこれまでにする"
    )
    compare_adaptive.add_argument(
        "--methods", type=_names, default=[], help="組み込みに加える手法。カンマ区切り"
    )
    compare_adaptive.add_argument(
        "--feature-groups", type=_names, default=None, help="特徴の群。省略は設定のfeature_groups"
    )
    compare_adaptive.add_argument(
        "--no-carry", action="store_true", help="暗号資産の持ち越し費用を引かない"
    )
    compare_adaptive.add_argument(
        "--json", default=None, help="結果のJSONの書き出し先。-は標準出力"
    )
    compare_adaptive.add_argument("--record", action="store_true", help="試した数を保存する")
    compare_adaptive.set_defaults(run=_compare_adaptive)
    integrate = commands.add_parser(
        "integrate", help="手法×銘柄の日の損益の流れを選び合算し、日の勝率を測る"
    )
    from fx_trader.integration import command as integrate_command

    integrate_command.add_arguments(integrate)
    integrate.set_defaults(run=lambda _context, args: integrate_command.run(args))
    engine = commands.add_parser(
        "engine", help="全系列を横断して関連と特徴を自動で分析する(run・validate・catalog)"
    )
    from fx_trader.engine import command as engine_command

    engine_command.add_arguments(engine)
    engine.set_defaults(run=lambda _context, args: engine_command.run(args))
    analyze = commands.add_parser(
        "analyze", help="取引の一覧か予測のnpzを、あらゆる角度から分析する"
    )
    from fx_trader.analysis import command as analyze_command

    analyze_command.add_arguments(analyze)
    analyze.set_defaults(run=lambda _context, args: analyze_command.run(args))
    report = commands.add_parser("report", help="予測の試行のレポートを出す")
    report.set_defaults(run=_report)
    ledger = commands.add_parser(
        "ledger-report", help="記録と成績のレポートを出し、バックアップする"
    )
    ledger.set_defaults(run=_ledger_report)
    pnl = commands.add_parser(
        "pnl-report", help="口座ごとの円の損益、日数、最悪の日、最大の落ち込みを表示する(読むだけ)"
    )
    pnl.set_defaults(run=_pnl_report)
    modes = commands.add_parser("modes", help="保存した運用モードの状態を表示する")
    modes.set_defaults(run=_modes)
    allocation = commands.add_parser("allocation", help="商品の順位と割合を表示する")
    allocation.add_argument(
        "--allocation-config", type=Path, default=Path("config/allocation.toml"), help="設定"
    )
    allocation.add_argument(
        "--review", action="store_true", help="見直しの時期なら、見直して保存する"
    )
    allocation.set_defaults(run=_allocation)
    final = commands.add_parser("final-check", help="版を残した期間で1回だけ確認する")
    final.add_argument("--version", required=True, help="版の名前")
    final.set_defaults(run=_final_check)
    freeze = commands.add_parser(
        "freeze-version", help="版と判定の決まりを固定する(後で1回だけ判定する)"
    )
    freeze.add_argument("--version", required=True, help="版の名前")
    freeze.add_argument(
        "--since", required=True, type=date.fromisoformat, help="確かめる開始の日(UTC。YYYY-MM-DD)"
    )
    freeze.add_argument("--min-trades", type=int, default=250, help="判定に必要な取引の数")
    freeze.set_defaults(run=_freeze_version)
    forward = commands.add_parser("forward-check", help="固定した版を、固定した後の価格で確かめる")
    forward.add_argument("--version", required=True, help="版の名前")
    forward.set_defaults(run=_forward_check)
    portfolio = commands.add_parser(
        "portfolio", help="版の組み合わせを選び、確かめる期間で判定する"
    )
    portfolio.add_argument("--source", required=True, help="取得元。カンマ区切りで複数を指定できる")
    portfolio.set_defaults(run=_portfolio)
    orchestrate = commands.add_parser("orchestrate", help="予想役を3方式で合算し、選ぶ期間で比べる")
    orchestrate.add_argument(
        "--source", required=True, help="取得元。カンマ区切りで複数を指定できる"
    )
    orchestrate.add_argument(
        "--decision",
        default="direction_size",
        choices=["direction_size", "change", "agree"],
        help="予想役にする版の、建てる判定の方式",
    )
    orchestrate.add_argument(
        "--strategies",
        type=_names,
        default=(),
        help="予想役に足す生成戦略。カンマ区切り(strategiesコマンドの一覧から)",
    )
    orchestrate.set_defaults(run=_orchestrate)
    status = commands.add_parser("status", help="状態の画面を開く。stopは緊急停止する")
    status.add_argument("action", nargs="?", choices=["serve", "web", "stop"], default="serve")
    status.add_argument("--port", type=int, default=8765, help="webの画面のポート(127.0.0.1のみ)")
    status.set_defaults(run=_status)
    services = commands.add_parser(
        "services", help="常駐する処理(価格・板・先行遅行の記録、仮想取引)を操作する"
    )
    services.add_argument("action", choices=["status", "start", "stop", "restart", "watch"])
    services.add_argument("names", nargs="*", help="サービス名(省略で全部)")
    services.add_argument("--loop", type=int, default=0, help="watchの繰り返し間隔(秒)。0で1回")
    services.set_defaults(run=_services)
    virtual = commands.add_parser("run-virtual", help="採用した版で仮想口座の運用を続ける")
    virtual.add_argument(
        "--version",
        dest="versions",
        action="append",
        default=[],
        help="採用した版。複数指定できる。省略はpaperの判定の口座の版を固定して使う",
    )
    virtual.add_argument(
        "--modes-config",
        type=Path,
        default=Path("config/modes.toml"),
        help="運用モードの設定ファイル",
    )
    virtual.add_argument(
        "--accounts",
        type=Path,
        default=None,
        help="仮想口座の一覧の設定ファイル(省略時は config/accounts.toml があれば読む)",
    )
    virtual.add_argument(
        "--settlement",
        type=Path,
        default=None,
        help="決済日の売りの脚の設定(config/virtual_settlement.toml)。省略は脚を動かさない",
    )
    virtual.set_defaults(run=_run_virtual)
    compare = commands.add_parser("compare", help="前と後の版を同じ期間で比べて記録する")
    compare.add_argument("--before", type=_versions, required=True, help="前の版。カンマ区切り")
    compare.add_argument("--after", type=_versions, required=True, help="後の版。カンマ区切り")
    compare.add_argument(
        "--random-runs", type=int, default=0, help="乱数売買の回数。0より大きいと上位5%%と比べる"
    )
    compare.add_argument("--seed", type=int, default=0, help="乱数の種")
    compare.add_argument(
        "--weight",
        choices=("none", "both", "before", "after"),
        default="none",
        help="合図の重みを使う側。省略は重み1で建てる。compare-guardは両方を使う",
    )
    compare.set_defaults(run=_compare)
    for name, run, text in (
        ("compare-exits", _compare_exits, "版ごとの決済の方式を比べて記録する"),
        ("compare-positions", _compare_positions, "建玉の数え方を比べて記録する"),
        ("compare-orchestration", _compare_orchestration, "予想の合算と基準を比べて記録する"),
    ):
        method = commands.add_parser(name, help=text)
        method.add_argument("--versions", type=_versions, required=True, help="版。カンマ区切り")
        if name == "compare-orchestration":
            method.add_argument(
                "--allow-missing-extras",
                action="store_true",
                help="追加の予想役の準備の不足を、失敗にせず値なしにして続ける",
            )
        method.set_defaults(run=run)
    predict = commands.add_parser("predict", help="版の最新の予測を表示する")
    predict.add_argument("--version", required=True, help="版の名前")
    predict.set_defaults(run=_predict)
    return parser


# {
#   "責務": {"main": "コマンドを実行して終了コードを返す"},
#   "処理": ["引数と設定を読む", "コマンドを実行する", "二重起動は2にする"],
#   "引数": {
#     "argv": "引数", "get": "差し替える取得関数", "now_ms": "固定の現在時刻",
#     "download": "差し替えるファイルの取得関数"
#   },
#   "戻り値": {"code": "0は成功、1は失敗、2は二重起動"}
# }
def main(
    argv: list[str] | None = None,
    *,
    get: Getter | None = None,
    now_ms: int | None = None,
    download: Callable[[str], bytes] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        context = Context(
            config,
            get,
            now_ms,
            download,
            sleep,
            config_path=args.config,
            argv=sys.argv[1:] if argv is None else argv,
        )
        return args.run(context, args)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    except AlreadyRunning as error:
        print(error, file=sys.stderr)
        return 2
