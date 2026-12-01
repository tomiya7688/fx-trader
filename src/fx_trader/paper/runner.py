# {
#   "責務": {"paper.runner": "仮想取引の常駐。1分ずつ処理し、再起動、日の締め、記録を扱う"},
#   "補足": [
#     "注文は送りません。価格の保存先は読み取り専用で開きます",
#     "分の終わりの10秒後に、その分までの足を処理します",
#     "約定の足の始まりの2秒前までに終わらない判断は、建てずにlateにします",
#     "空き時間に、当日の版の模型と、照合の後の価格の保持を先に読みます",
#     "1回の分の結果と進み具合を、1つのトランザクションで記録します",
#     "起動より前の分は追い付きとして、決済と取消だけを進めます。予測は作りません",
#     "予想し直して決済する建玉がある版は、取引日の版の一覧になくても予測します",
#     "判定と候補の口座の日の記録を、起動の時に1回読み、以後は締めるたびにメモリに足します",
#     "記録に失敗した間は、次の分へ進まないので、新しく建てません"
#   ]
# }
import asyncio
import logging
import math
import os
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fx_trader.config import Config
from fx_trader.live_bars import LiveBarStore
from fx_trader.live_check import LIVE_CHECK_FILE, VerifiedSymbols
from fx_trader.market_hours import is_open
from fx_trader.models import MINUTE_MS
from fx_trader.modes.config import ModesConfig
from fx_trader.paper.account import (
    CANDIDATE,
    JUDGE,
    AccountSpec,
    BarRow,
    PaperAccount,
    account_specs,
    decision_deadline_ms,
)
from fx_trader.paper.modes import PaperModes
from fx_trader.paper.signals import (
    DayPlan,
    LiveRates,
    ModelCache,
    PlannedVersion,
    SeriesCache,
    combined_input,
    day_plan,
    predict_from_series,
)
from fx_trader.paper.store import (
    PaperStore,
    Row,
    day_text,
    merged_parts,
    open_market_readonly,
)
from fx_trader.predict.backtest import entry_start_ms
from fx_trader.predict.config import PredictConfig
from fx_trader.predict.portfolio import Options, price_key
from fx_trader.predict.registry import check_version, macro_window, version_macro
from fx_trader.predict.series import Series, load_series
from fx_trader.predict.sessions import (
    TRADING_DAY_SHIFT_MS,
    next_close_all,
    no_entry,
    prediction_window,
    trading_day,
    venue_market,
)
from fx_trader.reconcile import RECONCILE_MARKER, read_reconcile_marker
from fx_trader.reports import write_csv
from fx_trader.sources import bitflyer, gmo
from fx_trader.storage import Store

# 保持する価格の配列の上限
SERIES_CACHE_BYTES = 1_000_000_000
# 模型を保持するメモリの目安の初期値。実行では設定のpaper_model_cache_mbを使う
MODEL_CACHE_BYTES = 2_000_000_000
# 2つの保持の他に、この処理が使うメモリの目安
_MEMORY_OTHER_BYTES = 500_000_000
# 分の終わりから処理を始めるまでの待ち。記録の処理の書き込みを待つ
_DELAY_MS = 10_000
# 1回の分の予測に使える時間
_BUDGET_MS = 40_000
# 判断の期限より前に予測をやめて、口座の判断に残す時間
_DECIDE_RESERVE_MS = 5_000
# 次の分の処理までこれより長く空く時に、先読みをする
_PRELOAD_MARGIN_MS = 20_000
# 照合の印が変わらなくても、これを過ぎたら価格の保持を作り直す
_REBUILD_MAX_MS = 26 * 3_600_000
# 足がないと判断するまで待つ分。全決済もこの分だけ後に、残りを決済する
_GRACE_MS = 5 * MINUTE_MS
# 追い付きで、1回にまとめて書く分の数
_CATCH_UP_BATCH = 60
# 記録の失敗の後に、書き直すまでの待ちの上限(秒)
_MAX_RETRY_S = 60
_SUMMARY_MS = 3_600_000
_DAY_MS = 86_400_000
# 再起動の時に、最後に処理した足を探してさかのぼる期間
_LOOKBACK_MS = 7 * _DAY_MS
_JST = timezone(timedelta(hours=9))
# Windowsの優先度「通常以下」
_BELOW_NORMAL = 0x00004000
_logger = logging.getLogger("fx_trader.paper")


# {
#   "責務": {"RunnerState": "常駐の処理が分の間で持ち越す状態を保持する"},
#   "フィールド": {
#     "config": "予測の設定", "symbols": "対象の(取得元, 銘柄)", "fx_holidays": "FXの休日",
#     "root": "模型の保存先", "market": "読み取り専用の価格", "paper": "仮想取引の記録",
#     "clock": "現在の時刻を返す関数", "accounts": "口座の名前と口座",
#     "cursors": "価格のキーごとの、最後に処理した足の開始", "next_minute": "次に処理する分",
#     "live_from_ms": "この時刻以後の予測の分を、起動の後の分とする",
#     "series": "価格の保持", "models": "模型の保持", "rates": "円の値",
#     "marker": "照合の印のファイル", "reconciled": "最後に読んだ照合の印",
#     "rebuilt_ms": "価格の保持を最後に作り直した時刻",
#     "turns": "版ごとの、遅れずに処理した最後の予測の時刻",
#     "plans": "取引日ごとの版の一覧", "live_days": "起動の後に処理した取引日",
#     "stopped_days": "追い付きがあった取引日", "ended_days": "締めて、レポートを待つ取引日",
#     "counts": "予測の状態ごとの数(まとめの表示の後に0に戻す)",
#     "logged": "失敗を通知した(取引日, 版かplan)",
#     "steps": "版の一覧にない建玉の版の、予測の間隔(分)",
#     "history": "判定と候補の口座の日の記録(口座、取引日、状態、日の損益)。選び直しに使う",
#     "modes": "運用モードへの接続。Noneは停止ルールを使わない。あれば評価・緊急停止の銘柄は新規を建てない"
#   }
# }
@dataclass
class RunnerState:
    config: PredictConfig
    symbols: tuple[tuple[str, str], ...]
    fx_holidays: tuple[str, ...]
    root: Path
    market: Store
    paper: PaperStore
    clock: Callable[[], int]
    accounts: dict[str, PaperAccount]
    cursors: dict[str, int]
    next_minute: int
    live_from_ms: int
    series: SeriesCache
    models: ModelCache
    rates: LiveRates
    marker: Path
    reconciled: int | None
    rebuilt_ms: int
    turns: dict[str, int] = field(default_factory=dict)
    plans: dict[int, DayPlan] = field(default_factory=dict)
    live_days: set[int] = field(default_factory=set)
    stopped_days: set[int] = field(default_factory=set)
    ended_days: list[int] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    logged: set[tuple[int, str]] = field(default_factory=set)
    steps: dict[str, int] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    macro_path: Path | None = None
    modes: PaperModes | None = None


# {
#   "責務": {"configured_symbols": "仮想取引の対象の銘柄を返す"},
#   "処理": ["GMOコインのFXと暗号資産、bitFlyerの順に並べる"],
#   "引数": {"data": "アプリの設定"},
#   "戻り値": {"symbols": "(取得元, 銘柄)の一覧"}
# }
def configured_symbols(data: Config) -> tuple[tuple[str, str], ...]:
    return (
        *((gmo.FX_SOURCE, symbol) for symbol in data.gmo_fx_symbols),
        *((gmo.CRYPTO_SOURCE, symbol) for symbol in data.gmo_crypto_symbols),
        *((bitflyer.SOURCE, symbol) for symbol in data.bitflyer_products),
    )


# {
#   "責務": {"recover": "追記した記録から、口座と処理の位置を組み立て直す"},
#   "処理": [
#     "対象の銘柄の口座と、建玉が残る口座を作る",
#     "建玉がある価格は、最後に処理した足と、その1分前の足を価格の保存先から読む",
#     "最後に処理した分の次から再開する。記録がなければ、直前に終わった分から始める",
#     "現在の分より前の予測の分は、追い付きにする",
#     "判定と候補の口座の日の記録と日の損益を、組み合わせの選び直しのために1回だけ読む"
#   ],
#   "引数": {
#     "paper": "仮想取引の記録", "market": "読み取り専用の価格", "now_ms": "起動の時刻",
#     "config": "予測の設定", "symbols": "対象の銘柄", "fx_holidays": "FXの休日",
#     "root": "模型の保存先", "clock": "現在の時刻を返す関数",
#     "series_bytes": "価格の保持の上限", "model_bytes": "模型の保持の上限",
#     "reconcile_marker": "照合の印のファイル。Noneは模型の保存先と同じフォルダの印",
#     "live": "記録中の約定の足の保存先。Noneは読まない",
#     "verified": "照合で合格した(取得元, 銘柄)を返す関数",
#     "macro_path": "外部市場の日足の補助の保存先。Noneか、ファイルがなければ価格の保存先を読む"
#   },
#   "戻り値": {"state": "常駐の状態"},
#   "エラー": {
#     "sqlite3.Error": "記録か価格を読めない", "RuntimeError": "建玉の最後の足がない"
#   }
# }
def recover(
    paper: PaperStore,
    market: Store,
    now_ms: int,
    *,
    config: PredictConfig,
    symbols: Sequence[tuple[str, str]],
    fx_holidays: Sequence[str],
    root: Path,
    clock: Callable[[], int],
    series_bytes: int = SERIES_CACHE_BYTES,
    model_bytes: int = MODEL_CACHE_BYTES,
    reconcile_marker: Path | None = None,
    live: LiveBarStore | None = None,
    verified: Callable[[], frozenset] = frozenset,
    macro_path: Path | None = None,
) -> RunnerState:
    marker = reconcile_marker or Path(root).parent / RECONCILE_MARKER
    last = paper.last_progress()
    cursors = paper.last_cursors()
    specs = account_specs(config, symbols)
    names = {spec.name for spec in specs}
    for name in paper.open_accounts():
        if name not in names:
            # 設定から外した銘柄の建玉も、決済まで進める
            source, symbol = name.split(":")[1:]
            keys = frozenset((price_key(source, symbol),))
            budget = specs[0].budget_yen
            specs.append(AccountSpec(name, budget, {}, keys))
    accounts = {}
    needed: set[str] = set()
    for spec in specs:
        state = paper.open_state(spec.name)
        for order in state.positions:
            key = price_key(order["source"], order["symbol"])
            if key not in state.last_bars:
                cursors.setdefault(key, order["entry_ms"])
                state.last_bars[key] = _last_bar(market, key, cursors[key])
                previous = _bar_starting(market, key, state.last_bars[key].ts_ms - MINUTE_MS)
                if previous is not None:
                    state.previous_bars[key] = previous
        state.cursors = cursors
        accounts[spec.name] = PaperAccount(spec, config, state)
        needed |= accounts[spec.name].open_keys()
    minute = now_ms // MINUTE_MS * MINUTE_MS - MINUTE_MS if last is None else last + MINUTE_MS
    for key in needed:
        cursors.setdefault(key, minute - MINUTE_MS)
    _logger.info(
        "再開の位置: %s、建玉と待ちの注文がある銘柄: %d件",
        _time_text(minute),
        len(needed),
    )
    return RunnerState(
        config=config,
        symbols=tuple(symbols),
        fx_holidays=tuple(fx_holidays),
        root=Path(root),
        market=market,
        paper=paper,
        clock=clock,
        accounts=accounts,
        cursors={key: cursors[key] for key in needed},
        next_minute=minute,
        live_from_ms=now_ms // MINUTE_MS * MINUTE_MS,
        series=SeriesCache(market, series_bytes, live, verified),
        models=ModelCache(Path(root), model_bytes),
        rates=LiveRates(market),
        marker=marker,
        reconciled=read_reconcile_marker(marker),
        rebuilt_ms=now_ms,
        history=_load_history(paper),
        macro_path=None if macro_path is None else Path(macro_path),
    )


# {
#   "責務": {"_load_history": "判定と候補の口座の日の記録と、日に分けた損益を読む"},
#   "処理": ["口座ごとに、全部の日の記録と、その期間の日の損益と、建玉ごとの内訳を読む"],
#   "引数": {"paper": "仮想取引の記録"},
#   "戻り値": {"history": "口座、取引日、状態、日の損益(円)、建玉ごとの内訳の一覧"},
#   "補足": ["起動の時に1回だけ読みます。以後は日を締めるたびに_end_dayが足します"]
# }
def _load_history(paper: PaperStore) -> list[dict]:
    last = paper.latest_daily_day()
    if last is None:
        return []
    history = []
    for name in (JUDGE, CANDIDATE):
        records = paper.daily(name, 0, last)
        if not records:
            continue
        pnls = paper.day_pnls(name, records[0]["day"], last)
        parts = paper.day_parts(name, records[0]["day"], last)
        history += [
            _history_row(
                name,
                row["day"],
                row["status"],
                pnls.get(row["day"], Decimal(0)),
                parts.get(row["day"], {}),
            )
            for row in records
        ]
    return history


# {
#   "責務": {"_history_row": "組み合わせの選び直しに使う、日の記録の1行を作る"},
#   "処理": ["口座、取引日、状態、日の損益、建玉ごとの内訳をまとめる"],
#   "引数": {
#     "account": "口座", "day": "取引日", "status": "状態", "pnl": "日の損益(円)",
#     "parts": "(版, 予測の時刻)ごとの日の損益"
#   },
#   "戻り値": {"row": "judge_portfolioのdailyの1行"}
# }
def _history_row(
    account: str, day: int, status: str, pnl: Decimal, parts: Mapping[tuple[str, int], Decimal]
) -> dict:
    return {
        "account": account,
        "day": day,
        "status": status,
        "pnl_yen": pnl,
        "parts": dict(parts),
    }


# {
#   "責務": {"_closed_row": "締める口座の、選び直しに使う日の記録の1行をメモリの値から作る"},
#   "処理": [
#     "日の損益は、その日の決済の分と、その日の評価と費用の行の合計にする",
#     "建玉ごとの内訳も、記録のday_partsと同じ足し方で作る"
#   ],
#   "引数": {
#     "account": "口座", "day": "取引日", "status": "日の状態",
#     "rows": "この分の行。その日の評価と費用の行を含む"
#   },
#   "戻り値": {"row": "judge_portfolioのdailyの1行"},
#   "補足": ["記録は後でまとめて書くので、締めた直後の版の一覧のためにメモリから求めます"]
# }
def _closed_row(account: PaperAccount, day: int, status: str, rows: Sequence[Row]) -> dict:
    name = account.spec.name
    amounts = [
        row.values
        for row in rows
        if row.table == "marks" and row.values["account"] == name and row.values["day"] == day
    ]
    marks_total = sum((values["amount_yen"] for values in amounts), Decimal(0))
    marked: dict[tuple[str, int], Decimal] = {}
    for values in amounts:
        key = (values["version"], values["pred_ms"])
        marked[key] = marked.get(key, Decimal(0)) + values["amount_yen"]
    parts = merged_parts(account.closed_parts(day), marked)
    return _history_row(name, day, status, account.closed_pnl(day) + marks_total, parts)


# {
#   "責務": {"prepare_step": "次の分までの空き時間に、予測で使うものを1つ先に読む"},
#   "処理": [
#     "照合の印を調べる",
#     "作り直しの対象の価格があれば、1銘柄を読み直す",
#     "他は、次の予測の取引日の版の模型を1つ読む"
#   ],
#   "引数": {"state": "状態"},
#   "戻り値": {"worked": "何か読んだらTrue。読むものがなければFalse"},
#   "副作用": {"state": "価格と模型の保持を進める"}
# }
def prepare_step(state: RunnerState) -> bool:
    _check_reconcile(state)
    if state.series.refresh_stale(state.next_minute):
        return True
    plan = _plan(state, int(trading_day(state.next_minute + MINUTE_MS)))
    if plan is None:
        return False
    _want_models(state, plan)
    return state.models.preload_one()


# {
#   "責務": {"_check_reconcile": "照合の後に、価格の保持を作り直しの対象にする"},
#   "処理": [
#     "照合の印が変わったか、作り直しから26時間が過ぎたかを調べる",
#     "どちらかなら、保持している全部の銘柄を作り直しの対象にする"
#   ],
#   "引数": {"state": "状態"},
#   "戻り値": [],
#   "副作用": {"state": "価格の保持と、読んだ印を変える"},
#   "補足": [
#     "照合は直した足と後から取り込んだ足を書くので、読み直します",
#     "記録の処理が止まっていても、手で取り込んだ足を使うように、時間でも作り直します"
#   ]
# }
def _check_reconcile(state: RunnerState) -> None:
    marker = read_reconcile_marker(state.marker)
    now = state.clock()
    changed = marker is not None and marker != state.reconciled
    if not changed and now - state.rebuilt_ms < _REBUILD_MAX_MS:
        return
    if changed:
        state.reconciled = marker
    state.rebuilt_ms = now
    state.series.invalidate()
    _logger.info("価格の保持を作り直します: %s", "照合の後" if changed else "26時間ごと")


# {
#   "責務": {"_want_models": "取引日の版を、模型の保持に伝える"},
#   "処理": ["版の一覧の順(判定の口座が先)に名前を渡す"],
#   "引数": {"state": "状態", "plan": "版の一覧"},
#   "戻り値": []
# }
def _want_models(state: RunnerState, plan: DayPlan) -> None:
    state.models.want([item.version for item in plan.versions()])


# {
#   "責務": {"process_minute": "1分の足の処理、日の締め、予測と注文を進めて、追記する行を返す"},
#   "処理": [
#     "照合の印を調べる",
#     "建玉と待ちの注文がある銘柄の、この分までの足を処理する",
#     "待っても足がない注文を取り消す",
#     "3時30分から待った後は、残る建玉を全決済する。1日後の建玉は残す",
#     "決済の時刻に足が届かないままの1日後の建玉を決済する",
#     "取引日の最後の分なら、持ち越す建玉の評価と費用を残して、全部の口座を締める",
#     "起動の後の分なら、予測を作って口座に渡す",
#     "進み具合の行を最後に足す"
#   ],
#   "引数": {"state": "常駐の状態", "minute_ms": "処理する分の開始"},
#   "戻り値": {"rows": "1つのトランザクションで追記する行"},
#   "副作用": {"state": "口座と処理の位置を進める"},
#   "補足": [
#     "行を書けるまで、次の分を処理してはいけません",
#     "途中で例外が出た場合は、状態を捨ててrecoverからやり直します"
#   ]
# }
def process_minute(state: RunnerState, minute_ms: int) -> list[Row]:
    started = state.clock()
    _check_reconcile(state)
    pred_ms = minute_ms + MINUTE_MS
    day = int(trading_day(minute_ms))
    live = pred_ms >= state.live_from_ms
    (state.live_days if live else state.stopped_days).add(day)
    rows: list[Row] = []
    failed = _feed_bars(state, minute_ms, rows)
    _cancel_missing(state, minute_ms, failed, rows)
    last_of_day = int(trading_day(pred_ms)) != day
    _close_all(state, minute_ms, failed, last_of_day, rows)
    _close_stale(state, minute_ms, failed, rows)
    if last_of_day:
        marked = [
            row for account in state.accounts.values() for row in account.mark_day(day, state.rates)
        ]
        rows += marked
        _end_day(state, day, rows, bool(marked))
    if live:
        _predict(state, pred_ms, started, rows)
    held = set().union(*(account.open_keys() for account in state.accounts.values()))
    state.cursors = {key: value for key, value in state.cursors.items() if key in held}
    # まとめて書く間に後の分が位置を進めるので、写しを行に持たせる
    cursors = dict(state.cursors)
    rows.append(Row("progress", {"minute_ms": minute_ms, "live": int(live), "cursors": cursors}))
    state.next_minute = pred_ms
    return rows


# {
#   "責務": {"_feed_bars": "建玉と待ちの注文がある銘柄の足を、時刻の順に口座へ渡す"},
#   "処理": [
#     "銘柄ごとに、最後に処理した足の次から、この分までの足を読む",
#     "読めない銘柄は残して、次の分でまとめて読む",
#     "全部の銘柄の足を時刻の順にして、口座に渡す"
#   ],
#   "引数": {"state": "状態", "minute_ms": "処理する分", "rows": "行を足す一覧"},
#   "戻り値": {"failed": "読めなかった価格のキー"}
# }
def _feed_bars(state: RunnerState, minute_ms: int, rows: list[Row]) -> set[str]:
    held = set().union(*(account.open_keys() for account in state.accounts.values()))
    bars: list[tuple[int, str, BarRow]] = []
    failed: set[str] = set()
    for key in sorted(held):
        source, symbol = key.split(":", 1)
        start_ms = state.cursors.get(key, minute_ms - MINUTE_MS) + MINUTE_MS
        if start_ms > minute_ms:
            continue
        try:
            series = load_series(
                state.market, source, symbol, start_ms, minute_ms + 1, quotes_only=True
            )
        except sqlite3.Error as error:
            failed.add(key)
            _logger.warning("足を読めないため、次の分で読みます: %s: %s", key, error)
            continue
        bars.extend((bar.ts_ms, key, bar) for bar in _bar_rows(series))
    for ts_ms, key, bar in sorted(bars, key=lambda item: item[:2]):
        for account in state.accounts.values():
            if key in account.open_keys():
                made = account.on_bar(key, bar, state.rates)
                _log_fills(made)
                rows += made
        state.cursors[key] = ts_ms
    return failed


# {
#   "責務": {"_cancel_missing": "待っても足が届かない待ちの注文を取り消す"},
#   "処理": ["次に必要な足が、待つ分より古い注文を、足の欠けとして扱う"],
#   "引数": {
#     "state": "状態", "minute_ms": "処理する分", "failed": "読めなかったキー",
#     "rows": "行を足す一覧"
#   },
#   "戻り値": []
# }
def _cancel_missing(state: RunnerState, minute_ms: int, failed: set[str], rows: list[Row]) -> None:
    missing_end = minute_ms - _GRACE_MS + MINUTE_MS
    for account in state.accounts.values():
        for key, needed in account.pending_next().items():
            if key not in failed and needed < missing_end:
                made = account.on_gap(key, needed, missing_end)
                _log_fills(made)
                rows += made


# {
#   "責務": {"_close_all": "3時30分を過ぎても残る建玉と待ちの注文を全決済する"},
#   "処理": [
#     "全決済の時刻から待つ分が過ぎた分で行う",
#     "足を読めなかった銘柄は次の分に回す。取引日の最後の分は、最後に処理した足で決済する"
#   ],
#   "引数": {
#     "state": "状態", "minute_ms": "処理する分", "failed": "読めなかったキー",
#     "last_of_day": "取引日の最後の分ならTrue", "rows": "行を足す一覧"
#   },
#   "戻り値": []
# }
def _close_all(
    state: RunnerState,
    minute_ms: int,
    failed: set[str],
    last_of_day: bool,
    rows: list[Row],
) -> None:
    close_ms = _close_time(int(trading_day(minute_ms)))
    if minute_ms < close_ms + _GRACE_MS and not last_of_day:
        return
    for name, account in state.accounts.items():
        keys = account.overdue_keys(close_ms)
        if not last_of_day:
            keys -= failed
        elif keys & failed:
            _logger.error(
                "足を読めないまま、最後に処理した足で全決済します: %s %s",
                name,
                sorted(keys & failed),
            )
        if keys:
            made = account.close_all(close_ms, state.rates, keys)
            _log_fills(made)
            rows += made


# {
#   "責務": {"_close_stale": "決済の時刻に足が届かないままの1日後の建玉を決済する"},
#   "処理": ["決済の時刻から4日が過ぎた建玉を、最後の足で決済する。読めないキーは次に回す"],
#   "引数": {
#     "state": "状態", "minute_ms": "処理する分", "failed": "読めなかったキー",
#     "rows": "行を足す一覧"
#   },
#   "戻り値": []
# }
def _close_stale(state: RunnerState, minute_ms: int, failed: set[str], rows: list[Row]) -> None:
    for account in state.accounts.values():
        keys = account.stale_keys(minute_ms) - failed
        if keys:
            made = account.close_stale(minute_ms, state.rates, keys)
            _log_fills(made)
            rows += made


# {
#   "責務": {"_end_day": "取引日を締めて、全部の口座の日の記録を作る"},
#   "処理": [
#     "起動していた時に処理した分がなく、取引も持ち越しもない取引日は、記録を作らない",
#     "口座ごとに状態を決めて締める",
#     "判定と候補の口座は、状態と日の損益を選び直しの記録に足し、次の取引日の版の一覧を作り直させる"
#   ],
#   "引数": {
#     "state": "状態", "day": "取引日", "rows": "行を足す一覧",
#     "marked": "この取引日の評価と費用の行がある場合はTrue"
#   },
#   "戻り値": [],
#   "副作用": {"state": "締めた取引日を残す"}
# }
def _end_day(state: RunnerState, day: int, rows: list[Row], marked: bool) -> None:
    start_ms = _day_start(day)
    worked = (
        marked
        or day in state.live_days
        or state.paper.has_live_progress(start_ms, start_ms + _DAY_MS)
        or any(account.traded(day) for account in state.accounts.values())
    )
    if not worked:
        _logger.warning("停止していた取引日の記録は作りません: %s", day_text(day))
        return
    plan = _plan(state, day)
    seen: dict[str, bool] = {}
    statuses: Counter = Counter()
    for name, account in state.accounts.items():
        status, reason = _day_status(state, name, account, plan, day, seen)
        if day in state.stopped_days:
            reason = "。".join(filter(None, (reason, "停止していた時間があります")))
        statuses[status] += 1
        if name in (JUDGE, CANDIDATE):
            state.history.append(_closed_row(account, day, status, rows))
        rows += account.end_day(day, status, reason)
    # 先に作った次の取引日の版の一覧は、この日の記録を使っていないので作り直す
    state.plans.pop(day + 1, None)
    state.ended_days.append(day)
    if state.modes is not None:
        # 締めた日の仮想の取引で停止ルールを判定する。評価になれば、次の日から新規を建てない
        for change in state.modes.on_day_end(day):
            _logger.info("運用モード: %s %s %s", change.scope, change.mode, change.reason)
    _logger.info("取引日を締めました: %s 状態ごとの口座の数: %s", day_text(day), dict(statuses))


# {
#   "責務": {"_day_status": "口座の取引日の状態と理由を決める"},
#   "処理": [
#     "取引があればok。対応していない組み合わせの場合は、理由も残す",
#     "版の一覧がないか、版がない口座は、その状態と理由",
#     "対象の市場が1日中閉まっていればmarket_closed",
#     "対象の銘柄の足が1本もなければno_price、他はok"
#   ],
#   "引数": {
#     "state": "状態", "name": "口座の名前", "account": "口座", "plan": "版の一覧かNone",
#     "day": "取引日", "seen": "キーごとの、足があるかの使い回し"
#   },
#   "戻り値": ["状態", "理由。なければNone"]
# }
def _day_status(
    state: RunnerState,
    name: str,
    account: PaperAccount,
    plan: DayPlan | None,
    day: int,
    seen: dict[str, bool],
) -> tuple[str, str | None]:
    if account.traded(day):
        problem = None if plan is None else plan.problems.get(name)
        refused = problem is not None and problem[0] == "unsupported_portfolio"
        return "ok", problem[1] if refused else None
    if plan is None:
        return "no_model", "版の一覧を読めません"
    if name in plan.problems:
        return plan.problems[name]
    if name not in plan.accounts:
        return "no_model", "対象の銘柄ではありません"
    symbols = sorted({(item.source, item.symbol) for item in plan.accounts[name]})
    start_ms = _day_start(day)
    minutes = range(start_ms, start_ms + _DAY_MS, MINUTE_MS)
    if not any(
        is_open(source, ts_ms, state.fx_holidays)
        for source in sorted({source for source, _ in symbols})
        for ts_ms in minutes
    ):
        return "market_closed", None
    for source, symbol in symbols:
        key = price_key(source, symbol)
        if key not in seen:
            try:
                bars = state.market.iter_bars(source, symbol, "bid", start_ms, minutes.stop)
                # 読みかけを残すと記録の処理の書き込みの整理が止まるので、閉じる
                with closing(bars):
                    seen[key] = next(bars, None) is not None
            except sqlite3.Error as error:
                _logger.warning("足の有無を調べられません: %s: %s", key, error)
                return "ok", "足の有無を調べられません"
        if seen[key]:
            return "ok", None
    return "no_price", "対象の銘柄の足がありません"


# {
#   "責務": {"_plan": "取引日の版の一覧を返す"},
#   "処理": [
#     "読んでいなければ作って、内容をログに残す。失敗の内容は取引日ごとに1回だけ残す",
#     "前の取引日より古い一覧は捨てる"
#   ],
#   "引数": {"state": "状態", "day": "取引日"},
#   "戻り値": {"plan": "版の一覧。読めなければNone"}
# }
def _plan(state: RunnerState, day: int) -> DayPlan | None:
    plan = state.plans.get(day)
    if plan is not None:
        return plan
    try:
        plan = day_plan(state.market, state.root, state.config, state.symbols, day, state.history)
    except Exception:
        # 同じ失敗は毎分起きるので、内容は取引日ごとに1回だけ残す
        if (day, "plan") not in state.logged:
            state.logged.add((day, "plan"))
            _logger.exception("版の一覧を作れません。毎分やり直します: %s", day_text(day))
        return None
    state.plans = {key: value for key, value in state.plans.items() if key >= day - 1}
    state.plans[day] = plan
    problems = Counter(status for status, _ in plan.problems.values())
    _logger.info(
        "版の一覧: %s 版%d件、判定の口座%d件、候補の口座%d件、版がない口座: %s",
        day_text(day),
        len(plan.versions()),
        len(plan.accounts.get(JUDGE, ())),
        len(plan.accounts.get(CANDIDATE, ())),
        dict(problems),
    )
    for name, reason in plan.excluded.items():
        _logger.warning("使えない版を除きます: %s: %s", name, reason)
    refused = {text for status, text in plan.problems.values() if status == "unsupported_portfolio"}
    for text in sorted(refused):
        _logger.error("判定と研究の口座は新しく建てません: %s", text)
    return plan


# {
#   "責務": {"_predict": "予測の時刻の合図を作って、口座に渡す"},
#   "処理": [
#     "版の一覧に、予想し直して決済する建玉がある版を足す",
#     "版の間隔と、時間幅と取引先の市場の窓に当たる版を選ぶ",
#     "判定の口座の版を先にし、その中では遅れずに処理した時が古い版を先にする",
#     "判断の期限の5秒前か、この分の処理が40秒を超えたら、残りはlateにする",
#     "版ごとに1回だけ予測して記録する。期限を過ぎてできた合図はlateにする",
#     "期限内の合図を全部の口座に覚えさせて、予想し直す決済の判定に使う",
#     "口座ごとに版の合図をまとめて、版の一覧の建玉の数え方で渡し、",
#     "注文ができた銘柄の足の位置を残す",
#     "口座は注文ごとに判断の時刻を調べ、期限を過ぎた注文を建てない"
#   ],
#   "引数": {
#     "state": "状態", "pred_ms": "予測の時刻", "started": "この分の処理を始めた時刻",
#     "rows": "行を足す一覧"
#   },
#   "戻り値": []
# }
def _predict(state: RunnerState, pred_ms: int, started: int, rows: list[Row]) -> None:
    plan = _plan(state, int(trading_day(pred_ms)))
    if plan is not None:
        _want_models(state, plan)
    planned = [] if plan is None else plan.versions()
    planned += _held_versions(state, pred_ms, {item.version for item in planned})
    due = [
        item
        for item in planned
        if pred_ms % (item.step_min * MINUTE_MS) == 0
        and bool(
            prediction_window(np.int64(pred_ms), item.horizon_min, market=venue_market(item.source))
        )
    ]
    if not due:
        return
    # 判定の口座の版を先にする。その中では、前に遅れた版を先にして、同じ版ばかり遅れないようにする
    accounts = {} if plan is None else plan.accounts
    judged = {item.version for item in accounts.get(JUDGE, ())}
    if JUDGE in state.accounts:
        judged |= {item[0] for item in state.accounts[JUDGE].watched()}
    due.sort(key=lambda item: (item.version not in judged, state.turns.get(item.version, -1)))
    deadline = decision_deadline_ms(pred_ms)
    signals = {}
    late = 0
    for item in due:
        now = state.clock()
        if now >= deadline - _DECIDE_RESERVE_MS or now - started > _BUDGET_MS:
            late += 1
            state.counts["late"] += 1
            rows.append(_prediction_row(item, pred_ms, "late"))
            continue
        row, signal = _predict_one(state, item, pred_ms)
        if signal is not None and state.clock() >= deadline:
            # 約定の足の価格が分かり得る時刻にできた合図は、建てない
            late += 1
            signal = None
            reason = "約定の足の始まりまでに予測が終わりません"
            row = Row("predictions", row.values | {"status": "late", "reason": reason})
        else:
            state.turns[item.version] = pred_ms
        state.counts[row.values["status"]] += 1
        rows.append(row)
        if signal is not None:
            signals[item.version] = signal
    if late:
        _logger.warning("予測が遅れました: %s %d版中%d版", _time_text(pred_ms), len(due), late)
    for account in state.accounts.values():
        for signal in signals.values():
            account.observe(signal)
    late_orders = 0
    for name, versions in accounts.items():
        batch = [
            (signals[item.version], item.options)
            for item in versions
            if item.version in signals
            and (name != JUDGE or _may_enter(state, signals[item.version]))
        ]
        if not batch:
            continue
        made = state.accounts[name].on_signals(
            batch, state.rates, state.clock, position_mode=plan.modes.get(name, "symbol")
        )
        for row in made:
            rows.append(row)
            if row.table == "orders" and row.values.get("quantity") is not None:
                key = price_key(row.values["source"], row.values["symbol"])
                state.cursors[key] = min(
                    state.cursors.get(key, pred_ms - MINUTE_MS), pred_ms - MINUTE_MS
                )
            elif row.table == "order_events" and row.values["reason"] == "late":
                late_orders += 1
    if late_orders:
        _logger.warning("注文の判断が遅れました: %s %d件", _time_text(pred_ms), late_orders)


# {
#   "責務": {"_may_enter": "運用モードが、この合図の銘柄の新規を許すかを返す"},
#   "引数": {"state": "状態", "signal": "合図"},
#   "戻り値": {"ok": "許すならTrue。運用モードに接続していなければ常にTrue"}
# }
def _may_enter(state: RunnerState, signal) -> bool:
    return state.modes is None or state.modes.may_enter(signal.symbol)


# {
#   "責務": {"_held_versions": "版の一覧にない、予想し直して決済する建玉の版を返す"},
#   "処理": [
#     "口座の注文の版のうち、一覧にないものを名前の順に選ぶ",
#     "予測の間隔は版の情報から読んで覚える。読めない版は、取引日ごとに1回ログに残して除く"
#   ],
#   "引数": {"state": "状態", "pred_ms": "予測の時刻", "known": "一覧の版の名前"},
#   "戻り値": {"versions": "予測する版。条件は注文に使わない"}
# }
def _held_versions(state: RunnerState, pred_ms: int, known: set[str]) -> list[PlannedVersion]:
    held = set().union(*(account.watched() for account in state.accounts.values()))
    found = []
    for name, source, symbol, horizon_min in sorted(held):
        if name in known:
            continue
        if name not in state.steps:
            try:
                state.steps[name] = int(check_version(state.root, name)["step_min"])
            except Exception as error:
                key = (int(trading_day(pred_ms)), name)
                if key not in state.logged:
                    state.logged.add(key)
                    _logger.error("建玉の版を読めないため、予想し直せません: %s: %s", name, error)
                continue
        options = Options("market", 0.0)
        found.append(PlannedVersion(name, source, symbol, horizon_min, state.steps[name], options))
    return found


# {
#   "責務": {"_version_macro": "版が使う外部市場の日足を読み込む"},
#   "処理": [
#     "特徴の群にmacroがなければ読まない",
#     "補助の保存先があれば読み取り専用で開き、なければ価格の保存先を読む"
#   ],
#   "引数": {"state": "常駐の状態", "meta": "版の情報", "pred_ms": "予測の時刻"},
#   "戻り値": {"macro": "日足の系列の表。群にmacroがなければNone"},
#   "エラー": {"ValueError": "版の系列の日足がない", "sqlite3.Error": "保存先を読めない"}
# }
def _version_macro(state: RunnerState, meta: dict, pred_ms: int):
    if "macro" not in meta.get("feature_groups", []):
        return None
    window = macro_window(meta, pred_ms)
    path = state.macro_path
    if path is not None and path.exists():
        with Store.read_only(path) as store:
            return version_macro(meta, store, *window)
    return version_macro(meta, state.market, *window)


# {
#   "責務": {"_predict_one": "1つの版の予測を作る"},
#   "処理": [
#     "模型を読む。失敗はmodel_error",
#     "価格の保持を進める。読めないか、予測の時刻で終わる足がなければno_bar",
#     "約定の足がある取得元は、版の仮定のスプレッドを付ける。表がなければmodel_error",
#     "予測する。失敗はmodel_error、必要な足がそろわなければno_bar",
#     "建てる向きがあり、損切りの幅があって、建てる時間帯ならok、他はno_entry",
#     "全部の銘柄の入力を読めた後の行と合図に、最後の約定の足と、気配の足が混じるかを付ける"
#   ],
#   "引数": {"state": "状態", "item": "版", "pred_ms": "予測の時刻"},
#   "戻り値": ["予測の行", "口座に渡す合図。なければNone"]
# }
def _predict_one(state: RunnerState, item: PlannedVersion, pred_ms: int):
    # 入力を読むまでは、出所の列を空にする
    mark: dict[str, int | None] = {}
    try:
        models, meta = state.models.get(item.version)
        tables = meta["input"]["spread_tables"]
        try:
            series, used = state.series.load(
                item.source, item.symbol, pred_ms, tables.get(item.symbol)
            )
            loaded = {
                name: state.series.load(item.source, symbol, pred_ms, tables.get(symbol))
                for name, symbol in meta["input"]["others"].items()
            }
            others = {name: found for name, (found, _) in loaded.items()}
            used = combined_input([used, *(bars for _, bars in loaded.values())])
            mark = {"trade_ms": used.trade_ms, "quote_tail": int(used.quote_tail)}
        except sqlite3.Error as error:
            _logger.warning("価格を読めません: %s %s: %s", item.source, item.symbol, error)
            return _prediction_row(item, pred_ms, "no_bar", f"価格を読めません: {error}"), None
        if not len(series.ts_ms) or int(series.ts_ms[-1]) + MINUTE_MS != pred_ms:
            reason = "予測の時刻で終わる足がありません"
            return _prediction_row(item, pred_ms, "no_bar", reason, mark), None
        macro = _version_macro(state, meta, pred_ms)
        signal = predict_from_series(
            models, meta, series, others, pred_ms, device="cpu", macro=macro
        )
    except Exception as error:
        text = f"{type(error).__name__}: {error}"
        key = (int(trading_day(pred_ms)), item.version)
        if key not in state.logged:
            state.logged.add(key)
            _logger.error(
                "版の予測に失敗しました(この版は今日の通知を省きます): %s: %s", item.version, text
            )
        return _prediction_row(item, pred_ms, "model_error", text, mark), None
    if signal is None or signal.pred_ms != pred_ms:
        reason = "予測に必要な足がそろいません"
        return _prediction_row(item, pred_ms, "no_bar", reason, mark), None
    signal = replace(signal, trade_ms=used.trade_ms, quote_tail=used.quote_tail)
    enter = (
        signal.direction != 0 and signal.stop_width > 0 and not no_entry(entry_start_ms(pred_ms))
    )
    row = _prediction_row(item, pred_ms, "ok" if enter else "no_entry", mark=mark)
    values = {
        "direction": signal.prediction.direction,
        "confidence": _finite(signal.prediction.confidence),
        "ev": _finite(signal.ev),
        "cost": _finite(signal.cost),
        "entry": signal.direction,
        "stop_width": _finite(signal.stop_width),
        "atr": _finite(signal.atr),
    }
    return Row("predictions", row.values | values), signal


# {
#   "責務": {"_prediction_row": "予測の行の、版と状態の値を作る"},
#   "処理": ["版、銘柄、時間幅、時刻、状態、理由と、入力の出所の列をまとめる"],
#   "引数": {
#     "item": "版", "pred_ms": "予測の時刻", "status": "状態", "reason": "理由",
#     "mark": "trade_msとquote_tailの列。入力を読んでいなければNone"
#   },
#   "戻り値": {"row": "predictionsの行"}
# }
def _prediction_row(
    item: PlannedVersion,
    pred_ms: int,
    status: str,
    reason: str | None = None,
    mark: Mapping[str, int | None] | None = None,
) -> Row:
    return Row(
        "predictions",
        {
            "version": item.version,
            "pred_ms": pred_ms,
            "source": item.source,
            "symbol": item.symbol,
            "horizon_min": item.horizon_min,
            "status": status,
            "reason": reason,
        }
        | dict(mark or {}),
    )


# {
#   "責務": {"_finite": "有限でない値をNoneにする"},
#   "処理": ["有限か調べる"],
#   "引数": {"value": "小数"},
#   "戻り値": {"value": "有限の値かNone"}
# }
def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


# {
#   "責務": {"_log_fills": "約定、取消、決済をログに残す"},
#   "処理": ["状態の行のうち、約定と取消を1行ずつ残す"],
#   "引数": {"rows": "口座が作った行"},
#   "戻り値": []
# }
def _log_fills(rows: Sequence[Row]) -> None:
    for row in rows:
        values = row.values
        if row.table == "trades":
            _logger.info(
                "決済: %s %s %s %s円 理由=%s",
                values["account"],
                values["symbol"],
                _time_text(values["exit_ms"]),
                f"{values['pnl_yen']:+.2f}",
                values["reason"],
            )
        elif row.table == "order_events" and values["status"] == "cancelled":
            _logger.info(
                "取消: %s %s 理由=%s", values["account"], values["version"], values["reason"]
            )


# {
#   "責務": {"_bar_rows": "足の配列を、口座に渡す足にする"},
#   "処理": ["位置ごとに値をまとめる"],
#   "引数": {"series": "1分足"},
#   "戻り値": {"bars": "古い順の足"}
# }
def _bar_rows(series: Series) -> list[BarRow]:
    columns = (getattr(series, name).tolist() for name in Series.__dataclass_fields__)
    return [BarRow(*values) for values in zip(*columns, strict=True)]


# {
#   "責務": {"_last_bar": "指定の時刻以前の最後の気配の足を読む"},
#   "処理": ["指定の足を読み、なければ7日前まで広げて最後の足を使う"],
#   "引数": {"market": "価格", "key": "価格のキー", "ts_ms": "足の開始の上限"},
#   "戻り値": {"bar": "足"},
#   "エラー": {"RuntimeError": "足がない"}
# }
def _last_bar(market: Store, key: str, ts_ms: int) -> BarRow:
    source, symbol = key.split(":", 1)
    for start_ms in (ts_ms, ts_ms - _LOOKBACK_MS):
        series = load_series(market, source, symbol, start_ms, ts_ms + 1, quotes_only=True)
        if len(series.ts_ms):
            return _bar_rows(series)[-1]
    raise RuntimeError(f"建玉の最後の足が価格にありません: {key} {_time_text(ts_ms)}")


# {
#   "責務": {"_bar_starting": "指定の時刻に始まる気配の足を読む"},
#   "処理": ["指定の分だけを読む"],
#   "引数": {"market": "価格", "key": "価格のキー", "ts_ms": "足の開始"},
#   "戻り値": {"bar": "足。なければNone"}
# }
def _bar_starting(market: Store, key: str, ts_ms: int) -> BarRow | None:
    source, symbol = key.split(":", 1)
    series = load_series(market, source, symbol, ts_ms, ts_ms + 1, quotes_only=True)
    return _bar_rows(series)[0] if len(series.ts_ms) else None


# {
#   "責務": {"_day_start": "取引日の始まりの時刻を返す"},
#   "処理": ["日本時間7時にする"],
#   "引数": {"day": "取引日"},
#   "戻り値": {"ts_ms": "UTCのミリ秒"}
# }
def _day_start(day: int) -> int:
    return day * _DAY_MS - TRADING_DAY_SHIFT_MS


# {
#   "責務": {"_close_time": "取引日の全決済の時刻を返す"},
#   "処理": ["始まりの後の最初の日本時間3時30分にする"],
#   "引数": {"day": "取引日"},
#   "戻り値": {"ts_ms": "UTCのミリ秒"}
# }
def _close_time(day: int) -> int:
    return int(next_close_all(_day_start(day)))


# {
#   "責務": {"_time_text": "時刻を、日本時間の文字にする"},
#   "処理": ["分までの形にする"],
#   "引数": {"ts_ms": "UTCのミリ秒"},
#   "戻り値": {"text": "日本時間"}
# }
def _time_text(ts_ms: int) -> str:
    return f"{datetime.fromtimestamp(ts_ms / 1000, UTC).astimezone(_JST):%Y-%m-%d %H:%M}"


# {
#   "責務": {"write_daily_report": "取引日の、全部の口座の日の記録をCSVに書く"},
#   "処理": [
#     "日の記録を読み、時刻を日本時間にして書く",
#     "持ち越した建玉の評価と費用と、日に分けた損益の列も書く",
#     "取引数と損益を、気配の足を含む入力の建ての分と、含まない分に分けた列も書く",
#     "日に分けた損益は、PaperStore.day_pnlの値にする"
#   ],
#   "引数": {"paper": "記録", "day": "取引日", "directory": "保存先のフォルダ"},
#   "戻り値": {"path": "CSVの場所"},
#   "副作用": {"ファイル": "CSVを作るか置き換える"}
# }
def write_daily_report(paper: PaperStore, day: int, directory: Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"paper-daily-{day_text(day)}.csv"
    header = [
        "account",
        "trading_day",
        "status",
        "reason",
        "start_balance_yen",
        "realized_yen",
        "trades",
        "close_all_jst",
        "quote_tail_trades",
        "quote_tail_realized_yen",
        "no_quote_tail_trades",
        "no_quote_tail_realized_yen",
        "mark_yen",
        "carry_yen",
        "day_pnl_yen",
    ]
    marks = paper.mark_groups(day)
    zero = Decimal(0)
    groups = paper.trade_groups(day)
    empty = (0, Decimal(0))
    rows = [
        [
            row["account"],
            day_text(row["day"]),
            row["status"],
            row["reason"] or "",
            str(row["start_balance_yen"]),
            str(row["realized_yen"]),
            row["trades"],
            _time_text(row["close_all_ms"]),
            *(
                value
                for tail in (True, False)
                for count, total in (groups.get((row["account"], tail), empty),)
                for value in (count, str(total))
            ),
            str(marks.get((row["account"], "mark"), zero)),
            str(marks.get((row["account"], "carry"), zero)),
            str(paper.day_pnl(row["account"], day)),
        ]
        for row in paper.daily_for_day(day)
    ]
    write_csv(path, header, rows)
    return path


# {
#   "責務": {"write_symbol_report": "取引日の、銘柄ごとの足がない予測の割合をCSVに書く"},
#   "処理": [
#     "取引日の予測の数を銘柄ごとに数える",
#     "足がない割合と遅れの数を書き、足がない銘柄をログに表示する",
#     "気配の足を含む入力の予測の数と、含まない予測の数も書く"
#   ],
#   "引数": {"paper": "記録", "day": "取引日", "directory": "保存先のフォルダ"},
#   "戻り値": {"path": "CSVの場所"},
#   "副作用": {"ファイル": "CSVを作るか置き換える"},
#   "補足": [
#     "記録の処理は次の分の気配が届くまで足を保存しないので、取引が少ない銘柄は足がなくなります"
#   ]
# }
def write_symbol_report(paper: PaperStore, day: int, directory: Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"paper-symbols-{day_text(day)}.csv"
    start_ms = _day_start(day)
    found = paper.prediction_counts(start_ms, start_ms + _DAY_MS)
    header = [
        "source",
        "symbol",
        "predictions",
        "no_bar",
        "no_bar_rate",
        "late",
        "quote_tail",
        "no_quote_tail",
    ]
    rows = [
        [
            row["source"],
            row["symbol"],
            row["predictions"],
            row["no_bar"],
            f"{row['no_bar'] / row['predictions']:.4f}",
            row["late"],
            row["quote_tail"],
            row["no_quote_tail"],
        ]
        for row in found
    ]
    write_csv(path, header, rows)
    total = sum(row["predictions"] for row in found)
    missing = sum(row["no_bar"] for row in found)
    worst = sorted(
        (row for row in found if row["no_bar"]),
        key=lambda row: -row["no_bar"] / row["predictions"],
    )
    _logger.info(
        "足がない予測の割合: %s 全体%.1f%%(%d件中%d件)、銘柄: %s",
        day_text(day),
        100 * missing / total if total else 0.0,
        total,
        missing,
        "、".join(
            f"{row['source']} {row['symbol']} {100 * row['no_bar'] / row['predictions']:.1f}%"
            for row in worst
        )
        or "なし",
    )
    return path


# {
#   "責務": {"limit_resources": "他の処理の邪魔にならないように、常駐の使う資源を抑える"},
#   "処理": [
#     "GPUを使わないように隠す。PyTorchを読み込む前に呼ぶ",
#     "処理の優先度を通常以下にする"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": {"process": "環境変数と優先度を変える"}
# }
def limit_resources() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL):
            _logger.warning("優先度を下げられません: %d", ctypes.get_last_error())
    else:
        os.nice(5)


# {
#   "責務": {"process_memory_bytes": "この処理が使っているメモリの量を返す"},
#   "処理": [
#     "Windowsは確保しているメモリ(コミット)を調べる",
#     "他は、使った実メモリの最大を調べる"
#   ],
#   "引数": {},
#   "戻り値": {"size": "バイト数。分からなければNone"}
# }
def process_memory_bytes() -> int | None:
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    import ctypes
    from ctypes import wintypes

    # {
    #   "責務": {"Counters": "Windowsのメモリの使用量の構造体"},
    #   "フィールド": {"cb": "構造体の大きさ", "PagefileUsage": "確保しているメモリ"}
    # }
    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            *(
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    counters = Counters(cb=ctypes.sizeof(Counters))
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PagefileUsage)


# {
#   "責務": {"_log_summary": "メモリの使用量と、前回からの予測の状態をログに残す"},
#   "処理": ["使用量が目安を超えたら警告にする", "予測の数を0に戻す"],
#   "引数": {"state": "状態"},
#   "戻り値": []
# }
def _log_summary(state: RunnerState) -> None:
    used = process_memory_bytes()
    target = SERIES_CACHE_BYTES + state.models.max_bytes + _MEMORY_OTHER_BYTES
    over = used is not None and used > target
    held = sum(len(account.open_keys()) for account in state.accounts.values())
    _logger.log(
        logging.WARNING if over else logging.INFO,
        "メモリ: 全体%s、価格の保持%dMB、模型%d版(ファイル%dMB)。建玉と待ちの注文%d件。予測: %s",
        "不明" if used is None else f"{used // 1_000_000}MB",
        state.series.size_bytes // 1_000_000,
        len(state.models),
        state.models.size_bytes // 1_000_000,
        held,
        dict(state.counts),
    )
    state.counts.clear()


# {
#   "責務": {"_wait": "指定の秒数を待つ。停止の指示があればすぐ戻る"},
#   "処理": ["停止の指示と時間切れの早い方を待つ"],
#   "引数": {"stop": "停止の指示", "seconds": "秒数"},
#   "戻り値": {"stopped": "停止の指示があればTrue"}
# }
async def _wait(stop: asyncio.Event, seconds: float) -> bool:
    try:
        await asyncio.wait_for(stop.wait(), seconds)
    except TimeoutError:
        return False
    return True


# {
#   "責務": {"_write": "分の行を、成功するまで待ちを倍にしながら書く"},
#   "処理": [
#     "1つのトランザクションで書く",
#     "失敗はログに残し、1秒から60秒まで待ちを倍にして書き直す"
#   ],
#   "引数": {"paper": "記録", "run_id": "実行の番号", "rows": "行", "stop": "停止の指示"},
#   "戻り値": {"written": "書けたらTrue。停止の指示で諦めたらFalse"},
#   "エラー": {"ConflictError": "同じ組で違う内容の行がある"},
#   "補足": ["書けない間は次の分を処理しないので、新しく建てません"]
# }
async def _write(paper: PaperStore, run_id: int, rows: Sequence[Row], stop: asyncio.Event) -> bool:
    delay = 1
    failed = False
    while True:
        try:
            paper.append(run_id, rows)
        except (sqlite3.Error, OSError) as error:
            failed = True
            _logger.error(
                "記録に失敗しました。新しく建てるのを止めて、%d秒後に書き直します: %s",
                delay,
                error,
            )
            if await _wait(stop, delay):
                _logger.error("書けないまま停止します。次の起動でやり直します")
                return False
            delay = min(delay * 2, _MAX_RETRY_S)
            continue
        if failed:
            _logger.info("記録に成功しました。再開します")
        return True


# {
#   "責務": {"_finish_day": "締めた取引日のCSVと、記録の写しを作る"},
#   "処理": [
#     "口座の日のCSVと、銘柄ごとの足がない割合のCSVを書く",
#     "写しは別のスレッドで作る。分の処理は止めない",
#     "どちらの失敗もログに残して続ける"
#   ],
#   "引数": {"paper": "記録", "day": "取引日", "data_dir": "データのフォルダ"},
#   "戻り値": {"task": "写しを作るタスク"}
# }
def _finish_day(paper: PaperStore, day: int, data_dir: Path) -> asyncio.Task:
    for write in (write_daily_report, write_symbol_report):
        try:
            path = write(paper, day, data_dir / "reports" / "paper")
            _logger.info("日のレポート: %s", path)
        except Exception:
            _logger.exception("日のレポートを作れません: %s", day_text(day))

    # {
    #   "責務": {"backup": "記録の写しを作る"},
    #   "処理": ["別のスレッドで写して、結果をログに残す"],
    #   "引数": {},
    #   "戻り値": []
    # }
    async def backup() -> None:
        try:
            path = await asyncio.to_thread(paper.backup, data_dir / "backups" / "paper", day)
        except Exception:
            _logger.exception("記録の写しを作れません: %s", day_text(day))
        else:
            _logger.info("記録の写し: %s", path)

    return asyncio.create_task(backup())


# {
#   "責務": {"_code_version": "記録に残すコードの版を返す"},
#   "処理": ["パッケージの版を調べる"],
#   "引数": {},
#   "戻り値": {"version": "版。分からなければunknown"}
# }
def _code_version() -> str:
    try:
        return version("fx-trader")
    except PackageNotFoundError:
        return "unknown"


# {
#   "責務": {"run_paper": "停止の指示があるまで、仮想取引を1分ずつ続ける"},
#   "処理": [
#     "価格を読み取り専用で、記録を別のファイルで開き、開始を記録する",
#     "記録中の約定の足を読み取り専用で用意し、照合の合格の一覧を1分ごとに読み直す",
#     "記録から状態を組み立て直し、作っていないレポートと写しがあれば作る",
#     "分の終わりの10秒後まで待って、1分ずつ処理して書く。追い付きはまとめて書く",
#     "待ちが20秒より長い時は、模型と、照合の後の価格を1つずつ先に読む",
#     "締めた取引日のレポートと写しを作り、1時間ごとにメモリをログに残す"
#   ],
#   "引数": {
#     "context": "実行の情報", "config": "予測の設定", "stop": "停止の指示",
#     "clock": "現在の時刻を返す関数。Noneは実行の情報の時刻"
#   },
#   "戻り値": [],
#   "副作用": {"ファイル": "仮想取引の記録、日のレポート、写しを作る"},
#   "エラー": {
#     "sqlite3.Error": "価格か記録を開けない", "ConflictError": "記録と違う内容を書こうとした",
#     "SchemaError": "記録の表に列が足りない"
#   }
# }
async def run_paper(
    context,
    config: PredictConfig,
    stop: asyncio.Event,
    clock: Callable[[], int] | None = None,
) -> None:
    clock = clock or context.now_ms
    data: Config = context.config
    data_dir = data.db_path.parent
    symbols = configured_symbols(data)
    settings = {
        "portfolio": asdict(config.portfolio),
        "fee_rates": config.fee_rates,
        "slippage_spreads": config.slippage_spreads,
        "atr_multiple": config.atr_multiple,
        "symbols": [list(item) for item in symbols],
        "paper_model_cache_mb": data.paper_model_cache_mb,
    }
    tasks: list[asyncio.Task] = []
    with (
        threadpool_limits(limits=1),
        open_market_readonly(data.db_path) as market,
        PaperStore(data.paper_db_path) as paper,
        # 板の記録の処理が後から始まっても読めるように、最初の読み出しで開く
        LiveBarStore.read_only(data.live_bar_db_path) as live,
    ):
        run_id = paper.start_run(clock(), _code_version(), settings)
        _logger.info("仮想取引を開始します: 実行%d、%d銘柄", run_id, len(symbols))
        state = recover(
            paper,
            market,
            clock(),
            config=config,
            symbols=symbols,
            fx_holidays=data.fx_holidays,
            root=data_dir / "models",
            clock=clock,
            model_bytes=data.paper_model_cache_mb * 1_000_000,
            reconcile_marker=data_dir / RECONCILE_MARKER,
            live=live,
            verified=VerifiedSymbols(data_dir / LIVE_CHECK_FILE, clock),
            macro_path=data.yahoo_aux_db_path,
        )
        # 停止ルール(運用モード)に接続する。評価・緊急停止の銘柄は新規を建てず、結果に効果が入る
        state.modes = PaperModes.open(
            data_dir / "paper_modes.sqlite3",
            ModesConfig(),
            paper,
            symbols,
            data.fx_holidays,
            clock(),
        )
        latest = paper.latest_daily_day()
        if latest is not None:
            name = day_text(latest)
            reports = data_dir / "reports" / "paper"
            made = (
                reports / f"paper-daily-{name}.csv",
                reports / f"paper-symbols-{name}.csv",
                data_dir / "backups" / "paper" / f"paper-{name}.sqlite",
            )
            if not all(path.exists() for path in made):
                tasks.append(_finish_day(paper, latest, data_dir))
        summary_ms = 0
        try:
            while not stop.is_set():
                wait_ms = state.next_minute + MINUTE_MS + _DELAY_MS - clock()
                if wait_ms > 0:
                    if wait_ms > _PRELOAD_MARGIN_MS and prepare_step(state):
                        # 停止の指示と写しのタスクを進める
                        await asyncio.sleep(0)
                        continue
                    if await _wait(stop, wait_ms / 1000):
                        break
                    continue
                rows = process_minute(state, state.next_minute)
                count = 1
                # 起動より前の分は、まとめて書いてドライブの書き込みを減らす
                while (
                    count < _CATCH_UP_BATCH
                    and not state.ended_days
                    and state.next_minute + MINUTE_MS < state.live_from_ms
                ):
                    rows += process_minute(state, state.next_minute)
                    count += 1
                if not await _write(paper, run_id, rows, stop):
                    break
                while state.ended_days:
                    tasks.append(_finish_day(paper, state.ended_days.pop(0), data_dir))
                if clock() - summary_ms >= _SUMMARY_MS:
                    summary_ms = clock()
                    _log_summary(state)
                # 停止の指示と写しのタスクを進める
                await asyncio.sleep(0)
        finally:
            if tasks:
                await asyncio.gather(*tasks)
        _logger.info("仮想取引を停止します")
