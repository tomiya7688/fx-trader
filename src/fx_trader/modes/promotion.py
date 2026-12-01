# {
#   "責務": {"modes.promotion": "銘柄が実践に昇格、または再開できる成績かを判定する"},
#   "補足": [
#     "判定の期間は、モデルの版を固定した日と、評価に変わった日のうち、",
#     "遅い日の翌取引日から数えます",
#     "終わりは、判定の時点の前の取引日です。判定の日は、まだ終わっていないので数えません",
#     "取引日は、その銘柄の市場が開いた日だけを数えます(open_daysで渡します)",
#     "数える取引は、仮想口座の、その銘柄の、固定した版の予測から建てたものです。",
#     "データの異常による緊急停止の間に建てた取引と、決済した取引は数えません",
#     "期間と件数は、昇格は設定の値、再開は評価に入った理由で変えた値を、呼ぶ側が渡します",
#     "モデルを固定していなければ、期間が決まらないので、候補にしません"
#   ]
# }
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from fx_trader.ledger.analytics import Pair
from fx_trader.ledger.records import Trade
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.rules import day_of, symbol_day_end, symbol_live
from fx_trader.modes.state import ModeState
from fx_trader.predict.guard import wilson_lower
from fx_trader.predict.metrics import bootstrap_interval, max_drawdown

# 昇格の条件の名前。全部を満たすと候補になる
CHECKS = (
    "model_fixed",
    "days",
    "trades",
    "day_win",
    "positive_total",
    "profit_factor",
    "drawdown",
    "no_global_hit",
    "no_symbol_hit",
    "order_confirmed",
)


# {
#   "責務": {"ModeData"},
#   "フィールド": {
#     "trades": "取引の一覧(仮想と実際、全銘柄が混ざってよい)",
#     "pairs": "(予測, 結果)の一覧",
#     "open_days": "(銘柄, 始めの日, 終わりの日)から、市場が開いた取引日の一覧を返す関数"
#   }
# }
@dataclass(frozen=True)
class ModeData:
    trades: Sequence[Trade]
    pairs: Sequence[Pair]
    open_days: Callable[[str, int, int], Sequence[int]]


# {
#   "責務": {"Candidate": "昇格か再開の判定の結果を保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "eligible": "全部の条件を満たしたか", "checks": "条件ごとの真偽",
#     "start_day": "期間の始めの取引日。モデルを固定していなければNone",
#     "end_day": "期間の終わりの取引日",
#     "days": "市場が開いた取引日の数", "trades": "数えた取引の件数", "total": "損益の合計(円)",
#     "profit_factor": "利益合計÷損失合計。損失がなければNone",
#     "max_drawdown": "資産の最大の下落(円)",
#     "interval": "取引日ごとの平均損益の90%の区間。取引がなければNone",
#     "requirement": "必要な(取引日数, 件数)"
#   }
# }
@dataclass(frozen=True)
class Candidate:
    symbol: str
    eligible: bool
    checks: dict[str, bool]
    start_day: int | None
    end_day: int
    days: int
    trades: int
    total: float
    profit_factor: float | None
    max_drawdown: float
    interval: tuple[float, float] | None
    requirement: tuple[int, int]


# {
#   "責務": {"_version_of": "取引の元の予測の鍵から、モデルの版を取り出す"},
#   "引数": {"key": "予測の鍵(時刻|銘柄|時間幅|版)。なければNone"},
#   "戻り値": {"version": "版。分からなければNone"}
# }
def _version_of(key: str | None) -> str | None:
    if key is None or key.count("|") < 3:
        return None
    return key.rsplit("|", 1)[-1]


# {
#   "責務": {"_counted_trades": "期間に数える、その銘柄の仮想の取引を選ぶ"},
#   "処理": [
#     "決済の取引日が期間の中、建てた時刻も期間の中の取引にする",
#     "固定した版と違う版の予測の取引と、データの異常による緊急停止の間の取引を除く"
#   ],
#   "引数": {
#     "state": "状態", "trades": "取引の一覧", "symbol": "銘柄", "first": "始めの日",
#     "last": "終わりの日",
#     "version": "固定した版"
#   },
#   "戻り値": {"trades": "数える取引"}
# }
def _counted_trades(
    state: ModeState,
    trades: Sequence[Trade],
    symbol: str,
    first: int,
    last: int,
    version: str | None,
) -> list[Trade]:
    kept = []
    for item in trades:
        if item.account != "virtual" or item.symbol != symbol:
            continue
        if not first <= day_of(item.exit_ms) <= last or day_of(item.entry_ms) < first:
            continue
        found = _version_of(item.prediction_key)
        if found is not None and version is not None and found != version:
            continue
        if state.excluded(item.entry_ms) or state.excluded(item.exit_ms):
            continue
        kept.append(item)
    return kept


# {
#   "責務": {"evaluate_candidate": "銘柄が昇格か再開の条件を満たすかを判定する"},
#   "処理": [
#     "モデルの固定と、評価に変わった時刻のうち遅いほうの翌取引日から、前の取引日までを期間にする",
#     "期間の取引日数、仮想の取引の件数、損益の合計、利益合計÷損失合計、最大の下落を求める",
#     "期間に全体の停止ルールの該当がないか、銘柄の停止ルールが今当てはまっていないかを調べる",
#     "注文の確認が済んでいるかを調べる"
#   ],
#   "引数": {
#     "config": "設定", "state": "状態", "symbol": "銘柄", "now_ms": "判定の時刻",
#     "data": "成績の元",
#     "requirement": "必要な(取引日数, 件数)", "floor_ms": "評価に変わった時刻。なければNone"
#   },
#   "戻り値": {"candidate": "判定の結果"}
# }
def evaluate_candidate(
    config: ModesConfig,
    state: ModeState,
    symbol: str,
    now_ms: int,
    data: ModeData,
    requirement: tuple[int, int],
    floor_ms: int | None,
) -> Candidate:
    today = day_of(now_ms)
    last = today - 1
    model_ms, version = state.model_of(symbol)
    checks = dict.fromkeys(CHECKS, False)
    if model_ms is None:
        return Candidate(symbol, False, checks, None, last, 0, 0, 0.0, None, 0.0, None, requirement)
    first = day_of(max(model_ms, floor_ms if floor_ms is not None else model_ms)) + 1
    days = list(data.open_days(symbol, first, last)) if first <= last else []
    counted = _counted_trades(state, data.trades, symbol, first, last, version)
    daily: dict[int, float] = {}
    for item in counted:
        daily[day_of(item.exit_ms)] = daily.get(day_of(item.exit_ms), 0.0) + item.pnl
    series = [daily[day] for day in sorted(daily)]
    profit = sum(item.pnl for item in counted if item.pnl > 0)
    loss = -sum(item.pnl for item in counted if item.pnl < 0)
    total = float(sum(item.pnl for item in counted))
    factor = profit / loss if loss > 0 else None
    drawdown = max_drawdown(series)
    own = [item for item in data.trades if item.symbol == symbol]
    live = symbol_live(config, symbol, own, data.pairs)
    ended = symbol_day_end(config, symbol, data.pairs, last)
    needed_days, needed_trades = requirement
    checks.update(
        model_fixed=True,
        days=len(days) >= needed_days,
        trades=len(counted) >= needed_trades,
        # 日の勝率のWilson下限(取引のあった日。損益が正の日)が基準以上。偶然の勝ち越しで戻さない
        day_win=bool(series)
        and (wilson_lower(sum(v > 0 for v in series), len(series), config.g3_z) or 0.0)
        >= config.day_win_lower,
        positive_total=total > 0,
        profit_factor=bool(counted) and (factor is None or factor >= config.min_profit_factor),
        drawdown=drawdown <= config.max_drawdown_share * config.budget_yen,
        no_global_hit=not any(first <= day_of(ts) <= today for ts, _ in state.global_hits),
        no_symbol_hit=not (live or ended),
        order_confirmed=config.order_confirmed,
    )
    interval = bootstrap_interval(series) if series else None
    return Candidate(
        symbol,
        all(checks.values()),
        checks,
        first,
        last,
        len(days),
        len(counted),
        total,
        factor,
        drawdown,
        interval,
        requirement,
    )
