# {
#   "責務": {"reconcile": "毎日の照合として、直近の足と約定を取り直し、レポートを作る"}
# }
import logging
import time
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from fx_trader import live_check
from fx_trader.backfill import (
    TimeBasisError,
    backfill_executions,
    backfill_klines,
    kline_jobs,
    rebuild_execution_bars,
)
from fx_trader.config import Config
from fx_trader.http import FetchError, Getter, HttpStatusError
from fx_trader.locks import AlreadyRunning, single_instance
from fx_trader.reports import JST, write_quality, write_stats
from fx_trader.sources import SourceError, bitflyer, gmo
from fx_trader.storage import Store

log = logging.getLogger("fx_trader.reconcile")
# 照合を始める日本時間
_HOUR, _MINUTE = 7, 10
# 保存先の確認をする曜日(日本時間の土曜)
_CHECK_WEEKDAY = 5
# 照合で足を直した印のファイルの名前。仮想取引が読み、価格の保持を作り直す
RECONCILE_MARKER = "reconcile.done"


# {
#   "責務": {"next_reconcile_ms": "次に照合する時刻を返す"},
#   "処理": ["当日の7時10分を作る", "過ぎていれば翌日にする"],
#   "引数": {"now_ms": "現在の時刻"},
#   "戻り値": {"ms": "次の日本時間7時10分"}
# }
def next_reconcile_ms(now_ms: int) -> int:
    now = datetime.fromtimestamp(now_ms / 1000, JST)
    target = now.replace(hour=_HOUR, minute=_MINUTE, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return int(target.timestamp()) * 1000


# {
#   "責務": {"is_check_day": "照合の時刻が、週に1回の保存先の確認をする日か調べる"},
#   "処理": ["日本時間の土曜ならTrue"],
#   "引数": {"ts_ms": "照合の予定の時刻(UTCのミリ秒)"},
#   "戻り値": {"check": "確認する日ならTrue"}
# }
def is_check_day(ts_ms: int) -> bool:
    return datetime.fromtimestamp(ts_ms / 1000, JST).weekday() == _CHECK_WEEKDAY


# {
#   "責務": {"reconcile": "直近の足と約定を取り直し、品質と統計を出力する"},
#   "処理": [
#     "直近の営業日の足を取り直す",
#     "bitFlyerの約定を追加して足を作り直す",
#     "取り込みが実行中の部分は飛ばして記録する",
#     "記録中の約定の足を確定した足と比べて、銘柄ごとの合否を書く",
#     "確認が失敗したら空の合格を書いて続ける",
#     "足を直した印を書く",
#     "品質と統計のレポートを書く"
#   ],
#   "引数": {
#     "config": "設定", "store": "保存先", "get": "取得関数", "now_ms": "現在の時刻",
#     "days": "取り直す営業日の数"
#   },
#   "戻り値": {"failures": "失敗の一覧"},
#   "副作用": {
#     "ファイル": "記録中の約定の足の確認の結果と、足を直した印を、保存先と同じフォルダに書く"
#   },
#   "補足": [
#     "確認は印の前に書きます。仮想取引は印を見て価格を作り直す時に、新しい合否を使うためです"
#   ]
# }
def reconcile(config: Config, store: Store, get: Getter, now_ms: int, days: int = 3) -> list[str]:
    data_dir = config.db_path.parent
    started = time.monotonic()
    failures: list[str] = []
    try:
        with single_instance(data_dir / "klines.lock"):
            failures += _klines(config, store, get, now_ms, days)
    except AlreadyRunning as error:
        log.warning("足の照合を飛ばします: %s", error)
    try:
        with single_instance(data_dir / "backfill.lock"):
            failures += _executions(config, store, get, now_ms)
    except AlreadyRunning as error:
        log.warning("約定の照合を飛ばします: %s", error)
    # 取り直した新しい足を比べる期間の終わりに使うため、経過した時間を足す
    checked_ms = now_ms + int((time.monotonic() - started) * 1000)
    try:
        checks = live_check.run_live_check(config, store, checked_ms)
        passed = sum(check.passed for check in checks)
        log.info("記録中の約定の足を確かめました: 合格%d銘柄、全%d銘柄", passed, len(checks))
    except Exception:
        # 確認の失敗で照合を止めない。古い合格を残さず、空の合格で書き直す
        log.exception("記録中の約定の足を確かめられません。合格の銘柄を空にします")
        try:
            live_check.write_live_check(data_dir / live_check.LIVE_CHECK_FILE, [], checked_ms)
        except OSError as error:
            log.error("記録中の約定の足の確認の結果を書けません: %s", error)
    _mark_reconciled(data_dir / RECONCILE_MARKER, now_ms)
    reports: Path = data_dir / "reports"
    write_quality(store, config, reports, now_ms)
    write_stats(store, config, reports, now_ms)
    return failures


# {
#   "責務": {"read_reconcile_marker": "最後に足を直した照合の印を読む"},
#   "処理": ["ファイルの整数を読む"],
#   "引数": {"path": "印のファイル"},
#   "戻り値": {"marker": "照合の時刻。ファイルがないか読めなければNone"}
# }
def read_reconcile_marker(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii"))
    except OSError, ValueError:
        return None


# {
#   "責務": {"_mark_reconciled": "照合で足を直した印を書く"},
#   "処理": ["照合の時刻を別の名前に書いてから、名前を変える", "失敗はログに残して照合を続ける"],
#   "引数": {"path": "印のファイル", "now_ms": "照合の時刻"},
#   "戻り値": [],
#   "副作用": {"ファイル": "印を作るか置き換える"}
# }
def _mark_reconciled(path: Path, now_ms: int) -> None:
    partial_path = path.with_name(path.name + ".part")
    try:
        partial_path.write_text(str(now_ms), encoding="ascii")
        partial_path.replace(path)
    except OSError as error:
        # 仮想取引は、印がなくても決まった時間の後に読み直す
        log.warning("照合の印を書けません: %s: %s", path, error)


# {
#   "責務": {"_klines": "GMOコインの直近の足を取り直す"},
#   "処理": ["系列ごとに、完了した日も取り直す"],
#   "引数": {
#     "config": "設定", "store": "保存先", "get": "取得関数", "now_ms": "現在の時刻",
#     "days": "営業日の数"
#   },
#   "戻り値": {"failures": "失敗の一覧"}
# }
def _klines(config: Config, store: Store, get: Getter, now_ms: int, days: int) -> list[str]:
    end = gmo.business_date(now_ms)
    failures: list[str] = []
    for source, symbol, price_type, fetch in kline_jobs(config, get):
        result = backfill_klines(
            fetch,
            store,
            key=f"{source}:{symbol}:{price_type}",
            start=end - timedelta(days=days - 1),
            end=end,
            now_ms=now_ms,
            force=True,
        )
        failures += result.errors
    return failures


# {
#   "責務": {"_executions": "bitFlyerの約定を追加して足を作り直す"},
#   "処理": [
#     "銘柄ごとに取り込む。失敗は記録して次へ進む",
#     "銘柄が多いと時間がかかるため、現在の時刻は経過した時間を足して使う"
#   ],
#   "引数": {"config": "設定", "store": "保存先", "get": "取得関数", "now_ms": "開始した時刻"},
#   "戻り値": {"failures": "失敗の一覧"}
# }
def _executions(config: Config, store: Store, get: Getter, now_ms: int) -> list[str]:
    failures: list[str] = []
    started = time.monotonic()
    for product in config.bitflyer_products:
        # 始めた時刻のままだと、後の銘柄の新しい約定が未来に見えて失敗する
        current_ms = now_ms + int((time.monotonic() - started) * 1000)
        try:
            fetch = partial(bitflyer.fetch_executions, get=get)
            backfill_executions(fetch, store, product, current_ms)
        except (FetchError, HttpStatusError, SourceError, TimeBasisError) as error:
            failures.append(f"bitflyer {product}: {error}")
            continue
        rebuild_execution_bars(store, product, current_ms)
    return failures
