# {
#   "責務": {"backfill": "過去データを、途中で止まっても抜けなく取り込む"}
# }
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import partial

from fx_trader.config import Config
from fx_trader.http import FetchError, Getter, HttpStatusError
from fx_trader.models import MINUTE_MS, Bar, Execution
from fx_trader.sources import (
    SourceError,
    SourceMaintenance,
    SourceRejected,
    bitflyer,
    fxcm,
    gmo,
    yahoo,
)
from fx_trader.sources.yahoo import Chart
from fx_trader.storage import Store

log = logging.getLogger("fx_trader.backfill")
# この日数だけ続けて失敗したら、取り込みを中断する
_MAX_CONSECUTIVE_ERRORS = 10
# 系列に足があるかを、終了日のほかに何日さかのぼって確かめるか
_RECENT_DAYS = 7
# 期間外の指定に返り得るHTTPの状態
_NO_DATA_STATUSES = (400, 404)
_FIRST_DATES = {gmo.FX_SOURCE: gmo.FX_FIRST_DATE, gmo.CRYPTO_SOURCE: gmo.CRYPTO_FIRST_DATE}
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
# bitFlyerの約定履歴をさかのぼれる期間
_HISTORY_MS = 31 * _DAY_MS
# 最新の約定が現在より未来でも許すずれと、古さを知らせる境目
_MAX_SKEW_MS = 600_000


# {
#   "責務": {"TimeBasisError": "約定の時刻の基準が確認できないことを表す"},
#   "フィールド": {}
# }
class TimeBasisError(Exception):
    pass


# {
#   "責務": {"execution_key": "約定の取り込み状態の名前を作る"},
#   "処理": ["銘柄を付けた名前にする"],
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"key": "状態の名前"}
# }
def execution_key(symbol: str) -> str:
    return f"bitflyer_exec:{symbol}"


# {
#   "責務": {"backfill_executions": "約定履歴を新しい方からたどり、未取得の分を保存する"},
#   "処理": [
#     "最新のページで時刻の基準を確かめる。未来の側のずれは失敗にする",
#     "最新の約定が古いだけの場合は、理由を知らせて続ける",
#     "前回から増えた分を区間として追加する",
#     "区間を1ページずつ取得し、約定と状態を同時に保存する",
#     "保存済みの番号か31日前に届いた区間を完了にする。400は31日の端の近くだけ完了にする",
#     "新しく保存した約定の最も古い時刻を、足の作り直しの開始として記録する"
#   ],
#   "引数": {
#     "fetch_page": "銘柄とbeforeを受け、新しい順の約定を返す関数",
#     "store": "保存先", "symbol": "銘柄", "now_ms": "現在の時刻",
#     "notify": "取り込みを続ける理由を知らせる関数。指定がなければ警告のログにする"
#   },
#   "戻り値": {"count": "新しく保存した件数"},
#   "エラー": {"TimeBasisError": "最新の約定が現在より600秒を超えて未来にある"}
# }
def backfill_executions(
    fetch_page: Callable[[str, int | None], list[Execution]],
    store: Store,
    symbol: str,
    now_ms: int,
    *,
    notify: Callable[[str], None] = log.warning,
) -> int:
    key = execution_key(symbol)
    state = store.load_checkpoint(key) or {"top": None, "segments": []}
    head = fetch_page(symbol, None)
    if not head:
        return 0
    newest = max(row.ts_ms for row in head)
    # 時刻の基準の確認。基準がUTCで正しければ約定が現在より後になることはないため、
    # 未来の側は失敗にする。起こりやすい誤りは日本時間をUTCとして読むことで、9時間
    # 未来になるため、最後の約定から8時間50分以内の銘柄で見つかる。
    # 古い側は、取引の少ない銘柄で新しい約定がないだけでも起こるため、失敗にしない。
    # UTCより遅れる誤りと、長く取引のない銘柄の誤りはここでは見分けられないため、
    # 古さを知らせる(取引の多い銘柄で続けて出る場合は、probeで基準を確かめる)
    if newest - now_ms > _MAX_SKEW_MS:
        raise TimeBasisError(f"{symbol}: 最新の約定が現在より未来です: {newest - now_ms}ms")
    if now_ms - newest > _MAX_SKEW_MS:
        notify(
            f"{symbol}: 最新の約定は{(now_ms - newest) // 60_000}分前です。"
            "新しい約定がないとみなして取り込みます"
        )

    # 未取得の範囲を区間(beforeより前、stopより後)として記録する
    oldest_id = min(row.exec_id for row in head)
    if state["top"] is None:
        state["segments"].append({"before": oldest_id, "stop": 0})
    elif oldest_id > state["top"]:
        state["segments"].append({"before": oldest_id, "stop": state["top"]})
    old_top = state["top"]
    head_top = max(row.exec_id for row in head)
    state["top"] = head_top if old_top is None else max(old_top, head_top)
    # 新しい区間は、直前のページの最も古い時刻を持つ。400の判断に使う
    for segment in state["segments"]:
        if segment["before"] == oldest_id:
            segment.setdefault("oldest_ms", min(row.ts_ms for row in head))
    _mark_dirty(state, [row for row in head if old_top is None or row.exec_id > old_top])
    count = store.save_executions(head, key, state)

    for segment in list(state["segments"]):
        done = False
        while not done:
            try:
                page = fetch_page(symbol, segment["before"])
            except HttpStatusError as error:
                # 31日より前を指定すると400が返る。端から遠い400は、残りを飛ばさず失敗にする
                oldest_ms = segment.get("oldest_ms")
                near_limit = oldest_ms is not None and oldest_ms <= now_ms - _HISTORY_MS + _DAY_MS
                if error.status != 400 or not near_limit:
                    raise
                page = []
            if page and min(row.exec_id for row in page) >= segment["before"]:
                # 同じページが返り続けると終わらないため、失敗にする
                raise SourceError(f"{symbol}: 約定履歴のページが先へ進みません")
            keep = [
                row
                for row in page
                if row.ts_ms >= now_ms - _HISTORY_MS and row.exec_id > segment["stop"]
            ]
            done = not page or len(keep) < len(page)
            if page:
                segment["before"] = min(row.exec_id for row in page)
                segment["oldest_ms"] = min(row.ts_ms for row in page)
            _mark_dirty(state, keep)
            if done:
                state["segments"].remove(segment)
            count += store.save_executions(keep, key, state)
    return count


# {
#   "責務": {"_mark_dirty": "足を作り直す必要がある最も古い時刻を状態に記録する"},
#   "処理": ["新しい約定の最も古い時刻と、記録済みの時刻の小さい方にする"],
#   "引数": {"state": "取り込みの状態", "rows": "新しく保存する約定"},
#   "戻り値": [],
#   "副作用": {"state": "dirty_msを更新する"}
# }
def _mark_dirty(state: dict, rows: list[Execution]) -> None:
    if rows:
        oldest = min(row.ts_ms for row in rows)
        state["dirty_ms"] = min(oldest, state.get("dirty_ms", oldest))


# {
#   "責務": {"rebuild_execution_bars": "保存済みの約定から1分足を作り直す"},
#   "処理": [
#     "未完了の区間があれば作らない",
#     "最も古い分、最も新しい約定の分、現在の分を除く",
#     "前回より後に増えた約定がある分から始める",
#     "メモリを抑えるため、1時間分ずつ読んで保存する"
#   ],
#   "引数": {"store": "保存先", "symbol": "銘柄", "now_ms": "現在の時刻"},
#   "戻り値": {"count": "挿入か更新をした足の件数"}
# }
def rebuild_execution_bars(store: Store, symbol: str, now_ms: int) -> int:
    state = store.load_checkpoint(execution_key(symbol))
    found = store.execution_time_range(bitflyer.SOURCE, symbol)
    if state is None or state["segments"] or found is None:
        return 0
    first, last = found
    start = first - first % MINUTE_MS + MINUTE_MS
    # 最新の分は、取得した時点で終わっていなかった可能性がある
    end = min(last - last % MINUTE_MS, now_ms - now_ms % MINUTE_MS)
    if "dirty_ms" in state:
        start = max(start, state["dirty_ms"] - state["dirty_ms"] % MINUTE_MS)
    count = 0
    while start < end:
        chunk_end = min((start // _HOUR_MS + 1) * _HOUR_MS, end)
        rows = store.executions(bitflyer.SOURCE, symbol, start, chunk_end)
        count += store.upsert_bars(bitflyer.executions_to_bars(rows))
        start = chunk_end
    # 次回は、今回除いた分から作る
    state["dirty_ms"] = end
    store.save_checkpoint(execution_key(symbol), state)
    return count


# {
#   "責務": {"KlineBackfillResult": "足の取り込みの結果をまとめる"},
#   "フィールド": {
#     "days": "取得できた日数", "bars": "保存した足の件数", "errors": "失敗の一覧",
#     "notes": "飛ばした範囲や、足がないことの理由"
#   }
# }
@dataclass
class KlineBackfillResult:
    days: int = 0
    bars: int = 0
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# {
#   "責務": {"clamp_start": "開始日を、取得元が足を提供する最初の日以降にする"},
#   "処理": ["最初の日と開始日の遅い方を返す"],
#   "引数": {"source": "取得元", "start": "希望の開始日"},
#   "戻り値": {"day": "開始日"}
# }
def clamp_start(source: str, start: date) -> date:
    return max(start, _FIRST_DATES[source])


# {
#   "責務": {"backfill_klines": "業者の1分足を1営業日ずつ取り込む。完了した日は飛ばす"},
#   "処理": [
#     "完了していない日を取得する",
#     "終了した分の足だけを保存する",
#     "メンテナンス中は待って同じ日を取り直し、待てない場合はこの系列を中断する",
#     "当日より前の営業日を完了として記録する",
#     "足を確認する前に10日続けて断られ、後の日に足があれば、足のある日まで飛ばして続ける",
#     "それ以外で10日続けて失敗したら、この系列を中断する",
#     "飛ばした範囲と、中断や足がないことの理由を残す"
#   ],
#   "引数": {
#     "fetch_day": "営業日を受けて足を返す関数", "store": "保存先",
#     "key": "取得元:銘柄:価格の種類", "start": "開始日", "end": "終了日(含む)",
#     "now_ms": "現在の時刻", "force": "完了した日も取り直す",
#     "wait": "メンテナンスの終了を待つ関数。取り直すならTrue。省略すると待たない"
#   },
#   "戻り値": {"result": "日数、件数、失敗の一覧、理由の一覧"},
#   "補足": [
#     "飛ばした日は完了にしないため、次の実行でも確かめます。一時的な失敗で足を失わないためです"
#   ]
# }
def backfill_klines(
    fetch_day: Callable[[date], list[Bar]],
    store: Store,
    *,
    key: str,
    start: date,
    end: date,
    now_ms: int,
    force: bool = False,
    wait: Callable[[], bool] | None = None,
) -> KlineBackfillResult:
    fetch_day = partial(_through_maintenance, fetch_day, wait)
    source, symbol, price_type = key.split(":")
    done = set((store.load_checkpoint(key) or {"done": []})["done"])
    today = gmo.business_date(now_ms)
    result = KlineBackfillResult()
    consecutive = 0
    # 続いた失敗のうち、取得元が断ったものの数
    rejected = 0
    # 足か完了した日を確認した
    started = False
    # 後の日に足があるので、足を確認するまで、断られた日を飛ばす
    before_data = False
    skipped: list[str] = []
    skip_reason = ""
    received = 0
    day = start
    while day <= end:
        period = day.strftime("%Y%m%d")
        if not force and period in done:
            started = True
            day += timedelta(days=1)
            continue
        try:
            rows = fetch_day(day)
        except SourceMaintenance as error:
            _stop_for_maintenance(result, store, key, period, error)
            break
        except (SourceError, FetchError, HttpStatusError) as error:
            store.log_import(source, symbol, period, 0, f"error {price_type}: {error}")
            no_data = _is_rejection(error)
            if no_data and before_data and not started:
                skipped.append(period)
                skip_reason = str(error)
                # 想定した失敗なので、離れた日の失敗を続いた失敗に数えない
                consecutive = rejected = 0
            else:
                result.errors.append(f"{key} {period}: {error}")
                consecutive += 1
                rejected = rejected + 1 if no_data else 0
            if consecutive >= _MAX_CONSECUTIVE_ERRORS:
                searchable = not started and rejected >= consecutive
                try:
                    later = searchable and _has_later_bars(fetch_day, done, day, end)
                except SourceMaintenance as maintenance:
                    _stop_for_maintenance(result, store, key, period, maintenance)
                    break
                if later:
                    # 上場の前などの期間。ここまでの失敗も、飛ばした日にする
                    before_data = True
                    first = day - timedelta(days=consecutive - 1)
                    skipped += [
                        (first + timedelta(days=i)).strftime("%Y%m%d") for i in range(consecutive)
                    ]
                    del result.errors[-consecutive:]
                    skip_reason = str(error)
                    consecutive = rejected = 0
                else:
                    reason = (
                        "最近の日にも足がありません"
                        if searchable
                        else f"{_MAX_CONSECUTIVE_ERRORS}日続けて失敗しました"
                    )
                    result.notes.append(f"{key}: {reason}。{period}より後を飛ばします")
                    break
        else:
            consecutive = rejected = 0
            started = started or bool(rows)
            finished = [bar for bar in rows if bar.start_ms + MINUTE_MS <= now_ms]
            received += len(finished)
            result.bars += store.upsert_bars(finished)
            result.days += 1
            # 当日の営業日は足が増えるため、完了にしない
            if day < today:
                done.add(period)
                store.save_checkpoint(key, {"done": sorted(done)})
            store.log_import(source, symbol, period, len(finished), f"ok {price_type}")
        day += timedelta(days=1)
    if skipped:
        result.notes.append(
            f"{key}: 足がない期間として、{skipped[0]}から{skipped[-1]}のうち{len(skipped)}日を"
            f"飛ばしました: {skip_reason}"
        )
    if result.days and not received:
        result.notes.append(f"{key}: 取得した{result.days}日に足がありません")
    return result


# {
#   "責務": {"_through_maintenance": "メンテナンス中の間は待って、同じ日を取り直す"},
#   "処理": ["メンテナンス中の失敗は、待てる限り繰り返す"],
#   "引数": {"fetch_day": "営業日を受けて足を返す関数", "wait": "待つ関数", "day": "営業日"},
#   "戻り値": {"rows": "足の一覧"},
#   "エラー": {"SourceMaintenance": "待たないか、待つ上限を超えた"}
# }
def _through_maintenance(
    fetch_day: Callable[[date], list[Bar]], wait: Callable[[], bool] | None, day: date
) -> list[Bar]:
    while True:
        try:
            return fetch_day(day)
        except SourceMaintenance:
            if wait is None or not wait():
                raise


# {
#   "責務": {"_stop_for_maintenance": "メンテナンス中のため系列を中断することを記録する"},
#   "処理": ["取り込み履歴、失敗の一覧、理由の一覧に残す"],
#   "引数": {
#     "result": "結果", "store": "保存先", "key": "系列", "period": "中断した営業日",
#     "error": "メンテナンスの失敗"
#   },
#   "戻り値": []
# }
def _stop_for_maintenance(
    result: KlineBackfillResult,
    store: Store,
    key: str,
    period: str,
    error: SourceMaintenance,
) -> None:
    source, symbol, price_type = key.split(":")
    store.log_import(source, symbol, period, 0, f"error {price_type}: {error}")
    result.errors.append(f"{key} {period}: {error}")
    result.notes.append(f"{key}: メンテナンス中のため、{period}以降は次の実行で取り込みます")


# {
#   "責務": {"_is_rejection": "取得元が要求を断った失敗か調べる"},
#   "処理": ["失敗の応答か、HTTPの400か404か調べる"],
#   "引数": {"error": "取得の失敗"},
#   "戻り値": {"rejected": "断られた失敗ならTrue。接続の失敗や形の違いはFalse"}
# }
def _is_rejection(error: Exception) -> bool:
    if isinstance(error, HttpStatusError):
        return error.status in _NO_DATA_STATUSES
    return isinstance(error, SourceRejected)


# {
#   "責務": {"_has_later_bars": "指定の日より後に、系列の足があるか調べる"},
#   "処理": [
#     "後の日が完了していればあるとする",
#     "なければ、終了日から数日さかのぼって取得し、足が返る日を探す"
#   ],
#   "引数": {
#     "fetch_day": "営業日を受けて足を返す関数", "done": "完了した日", "day": "起点の日",
#     "end": "終了日"
#   },
#   "戻り値": {"found": "足があればTrue"},
#   "エラー": {"SourceMaintenance": "メンテナンス中で確かめられない"},
#   "補足": ["確かめで取得した足は保存せず、順に取り込む時に保存します"]
# }
def _has_later_bars(
    fetch_day: Callable[[date], list[Bar]], done: set[str], day: date, end: date
) -> bool:
    period = day.strftime("%Y%m%d")
    if any(other > period for other in done):
        return True
    for back in range(_RECENT_DAYS + 1):
        recent = end - timedelta(days=back)
        if recent <= day:
            break
        try:
            if fetch_day(recent):
                return True
        except SourceMaintenance:
            # 足がないこととは区別するため、呼び出し元へ伝える
            raise
        except SourceError, FetchError, HttpStatusError:
            continue
    return False


# {
#   "責務": {"kline_jobs": "GMOコインの足を取り込む系列と取得関数の一覧を返す"},
#   "処理": ["FXは買値と売値、暗号資産は銘柄ごとに作る"],
#   "引数": {"config": "設定", "get": "取得関数"},
#   "戻り値": {"jobs": "(取得元, 銘柄, 価格の種類, 日を受ける取得関数)の一覧"}
# }
def kline_jobs(config: Config, get: Getter) -> list[tuple[str, str, str, Callable]]:
    jobs = []
    for symbol in config.gmo_fx_symbols:
        for side in ("BID", "ASK"):
            fetch = partial(gmo.fetch_fx_klines, symbol, side, get=get)
            jobs.append((gmo.FX_SOURCE, symbol, side.lower(), fetch))
    for symbol in config.gmo_crypto_symbols:
        fetch = partial(gmo.fetch_crypto_klines, symbol, get=get)
        jobs.append((gmo.CRYPTO_SOURCE, symbol, "trade", fetch))
    return jobs


# {
#   "責務": {"FxcmBackfillResult": "FXCMの取り込みの結果をまとめる"},
#   "フィールド": {
#     "weeks": "取り込めた週の数", "bars": "保存した足の件数",
#     "missing": "ファイルがなかった週の数", "errors": "失敗の一覧"
#   }
# }
@dataclass
class FxcmBackfillResult:
    weeks: int = 0
    bars: int = 0
    missing: int = 0
    errors: list[str] = field(default_factory=list)


# {
#   "責務": {"backfill_fxcm": "FXCMの週単位の1分足を取り込む。完了した週は飛ばす"},
#   "処理": [
#     "始まっている週を古い順に取得する",
#     "ファイルがない週は記録して次へ進む",
#     "更新が終わった古い週だけを完了にする",
#     "10回続けて失敗したら中断する"
#   ],
#   "引数": {
#     "fetch": "銘柄、年、週を受けて圧縮ファイルを返す関数", "store": "保存先",
#     "symbol": "銘柄", "from_year": "開始の年", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"result": "週の数、件数、失敗の一覧"}
# }
def backfill_fxcm(
    fetch: Callable[[str, int, int], bytes],
    store: Store,
    symbol: str,
    from_year: int,
    now_ms: int,
) -> FxcmBackfillResult:
    key = f"{fxcm.SOURCE}:{symbol}"
    done = set((store.load_checkpoint(key) or {"done": []})["done"])
    today = date(1970, 1, 1) + timedelta(days=now_ms // _DAY_MS)
    result = FxcmBackfillResult()
    consecutive = 0
    for year in range(from_year, today.year + 1):
        for week in range(1, 54):
            # 週のおおよその開始日
            start = date(year, 1, 1) + timedelta(weeks=week - 1)
            if start > today:
                break
            period = f"{year}-{week:02d}"
            if period in done:
                continue
            try:
                rows = fxcm.parse_candles(fetch(symbol, year, week), symbol)
            except HttpStatusError as error:
                # ファイルがない週は404だけ。403などの拒否は失敗として知らせる
                if error.status == 404:
                    result.missing += 1
                    store.log_import(fxcm.SOURCE, symbol, period, 0, f"missing: {error}")
                else:
                    result.errors.append(f"{key} {period}: {error}")
                    store.log_import(fxcm.SOURCE, symbol, period, 0, f"error: {error}")
                    consecutive += 1
            except (FetchError, SourceError) as error:
                result.errors.append(f"{key} {period}: {error}")
                store.log_import(fxcm.SOURCE, symbol, period, 0, f"error: {error}")
                consecutive += 1
            else:
                consecutive = 0
                finished = [bar for bar in rows if bar.start_ms + MINUTE_MS <= now_ms]
                result.bars += store.upsert_bars(finished)
                result.weeks += 1
                # 直近の週はファイルが更新されるため、完了にしない
                if start + timedelta(weeks=3) < today:
                    done.add(period)
                    store.save_checkpoint(key, {"done": sorted(done)})
                store.log_import(fxcm.SOURCE, symbol, period, len(finished), "ok")
            if consecutive >= _MAX_CONSECUTIVE_ERRORS:
                return result
    return result


# {
#   "責務": {"YahooBackfillResult": "Yahoo Financeの取り込みの結果をまとめる"},
#   "フィールド": {"bars": "保存した足の件数", "skipped": "矛盾のため飛ばした足の件数"}
# }
@dataclass
class YahooBackfillResult:
    bars: int = 0
    skipped: int = 0


# {
#   "責務": {"backfill_yahoo": "1銘柄の、取得できる範囲の足を保存する"},
#   "処理": [
#     "取得して、足の期間が終わった足だけを残す",
#     "足の長さごとの取得元の名前で保存する。同じ足は1件だけ残る",
#     "取り込みの履歴に残す"
#   ],
#   "引数": {
#     "fetch": "銘柄と足の長さを受けて足を返す関数", "store": "保存先", "symbol": "銘柄",
#     "now_ms": "現在の時刻", "interval": "足の長さ(1m、5m、1d)"
#   },
#   "戻り値": {"result": "保存した件数と飛ばした件数"},
#   "エラー": {"SourceError": "取得か応答の失敗。何も保存しない"},
#   "補足": ["取得できる範囲が短いため、止まっても同じコマンドを繰り返せば抜けは増えません"]
# }
def backfill_yahoo(
    fetch: Callable[[str, str], Chart],
    store: Store,
    symbol: str,
    now_ms: int,
    *,
    interval: str = "1m",
    settled_ms: int | None = None,
) -> YahooBackfillResult:
    source = yahoo.source_for(interval)
    # 足が確定したとみなす時間。省略時は足の長さの後(従来どおり)。
    # 市場の引けで確定とみなす場合は、引けまでの時間を settled_ms で渡す。
    length = yahoo.INTERVAL_MS[interval] if settled_ms is None else settled_ms
    chart = fetch(symbol, interval)
    finished = [bar for bar in chart.bars if bar.start_ms + length <= now_ms]
    saved = store.upsert_bars(finished)
    store.log_import(source, symbol, interval, len(finished), "ok")
    return YahooBackfillResult(saved, chart.skipped)
