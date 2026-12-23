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
#     "モデルを固定していなければ、期間が決まらないので、候補にしません",
#     "昇格(strict=True)は、設計書の基準C1〜C10も全部満たす必要があります。再開には使いません",
#     "C6の試行数・C9の保留の結果は登録台帳から渡します。無い時は欠損として不合格にします"
#   ]
# }
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from fx_trader.ledger.analytics import Pair
from fx_trader.ledger.records import Trade
from fx_trader.modes import criteria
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
# 設計書(symbol-promotion.md)の基準C1〜C10。昇格のときだけ追加して判定する
STRICT_CHECKS = (
    "c1_hac",
    "c2_span",
    "c3_stable",
    "c4_drawdown",
    "c5_ruin",
    "c6_multiple",
    "c7_both_accounts",
    "c8_cost",
    "c9_holdout",
    "c10_portfolio",
)


# {
#   "責務": {"Holdout": "固定した版の、見ていない期間(確認期間)の結果を保持する"},
#   "フィールド": {
#     "version": "固定した版", "first_day": "確認期間の始めの取引日", "last_day": "確認期間の終わりの取引日",
#     "trades": "確認期間の取引の一覧(全銘柄が混ざってよい)",
#     "period": "登録台帳での確認期間ID。台帳を使わない時は空",
#     "ledger_id": "登録台帳で使う版ID(模型の情報から作ったもの)。台帳を使わない時は空"
#   }
# }
@dataclass(frozen=True)
class Holdout:
    version: str
    first_day: int
    last_day: int
    trades: Sequence[Trade]
    period: str = ""
    ledger_id: str = ""


# {
#   "責務": {"FrozenSeries": "固定した版の登録列(歩進検証の日次損益)を保持する"},
#   "フィールド": {
#     "version": "固定した版(運用モードの版の名前)",
#     "daily": "取引日の番号から費用の後の円へ(日の昇順)",
#     "others": "SPA用の、他の試行の版の系列の一覧(各系列はdailyと同じ日の順)。揃わなければNone"
#   }
# }
@dataclass(frozen=True)
class FrozenSeries:
    version: str
    daily: Mapping[int, float]
    others: tuple[tuple[float, ...], ...] | None = None


# {
#   "責務": {"ModeData": "運用モードが判定に使う成績の元を保持する"},
#   "フィールド": {
#     "trades": "取引の一覧(仮想と実際、全銘柄が混ざってよい)",
#     "pairs": "(予測, 結果)の一覧",
#     "open_days": "(銘柄, 始めの日, 終わりの日)から、市場が開いた取引日の一覧を返す関数",
#     "trials": "C6の試行の数(登録台帳)。無ければNone",
#     "var_sr": "C6の試行間のシャープの分散(登録台帳)。無ければNone",
#     "holdouts": "銘柄から、その銘柄のC9の確認期間(未消費で終わったもの)への辞書。無ければ空",
#     "frozen": "銘柄から、固定した版の登録列(C3とC6のSPAに使う)への辞書。無ければ空",
#     "c6_methods": "銘柄ごとに、版の登録で固定したC6の手法(dsr か spa)。版に無ければ dsr",
#     "paper_trades": "paperの口座の仮想の取引。C7だけが使う。記録が無い・読めない時はNone"
#   }
# }
@dataclass(frozen=True)
class ModeData:
    trades: Sequence[Trade]
    pairs: Sequence[Pair]
    open_days: Callable[[str, int, int], Sequence[int]]
    trials: int | None = None
    var_sr: float | None = None
    holdouts: Mapping[str, Holdout] = field(default_factory=dict)
    frozen: Mapping[str, FrozenSeries] = field(default_factory=dict)
    c6_methods: Mapping[str, str] = field(default_factory=dict)
    paper_trades: Sequence[Trade] | None = None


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
#     "requirement": "必要な(取引日数, 件数)",
#     "criteria": "昇格のC1〜C10の判定の文字(pass、fail、missing)。昇格以外は空"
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
    criteria: dict[str, str] = field(default_factory=dict)


# {
#   "責務": {"_version_of": "取引の元の予測の鍵から、モデルの版を取り出す"},
#   "処理": [
#     "鍵を|で分け、先頭から4番目(時刻、銘柄、時間幅の次)を版とする",
#     "main以外の口座の鍵は末尾に口座の識別子が付くが、版の位置は変わらないので読み違えない",
#     "版に|は使わない(版は16文字の16進、または戦略名)ので、この位置で一意に決まる"
#   ],
#   "引数": {"key": "予測の鍵(時刻|銘柄|時間幅|版[|口座])。なければNone"},
#   "戻り値": {"version": "版。分からなければNone"}
# }
def _version_of(key: str | None) -> str | None:
    if key is None:
        return None
    parts = key.split("|")
    if len(parts) not in (4, 5):
        return None
    return parts[3]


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
#   "戻り値": {"trades": "数える取引(決済の時刻順)"}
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
    return sorted(kept, key=lambda item: item.exit_ms)


# {
#   "責務": {"_exact": "取引のうち、予測の版が固定した版と一致するものだけを残す"},
#   "処理": [
#     "予測の鍵から版を取り出せない取引(鍵がないもの)は、版が確かめられないので除く",
#     "昇格の判定(C1〜C10)だけで使う。再開の判定は従来どおり _counted_trades の結果を使う"
#   ],
#   "引数": {"trades": "数えた取引", "version": "固定した版"},
#   "戻り値": {"trades": "版が一致した取引(順序は保つ)"}
# }
def _exact(trades: Sequence[Trade], version: str | None) -> list[Trade]:
    return [item for item in trades if _version_of(item.prediction_key) == version]


# {
#   "責務": {"_daily": "取引を決済の取引日ごとの損益の合計にする"},
#   "引数": {"trades": "数える取引"},
#   "戻り値": {"daily": "取引日の番号から損益の合計(円)へ。取引のない日は含まない"}
# }
def _daily(trades: Sequence[Trade]) -> dict[int, float]:
    daily: dict[int, float] = {}
    for item in trades:
        daily[day_of(item.exit_ms)] = daily.get(day_of(item.exit_ms), 0.0) + item.pnl
    return daily


# {
#   "責務": {"_strict": "昇格のC1〜C10を判定する"},
#   "処理": [
#     "数えた取引から、C1(HAC下限)、C2(期間の暦の日数)、C4(10%)、C5(破産)を計算する",
#     "C3(年ごとの安定)は、固定した版の登録列で判定する(列が無い、版が違う時は欠損)",
#     "C6(試行数)、C7(2口座)、C8(費用率)、C9(確認期間)、C10(全体への効き目)を計算する",
#     "データが無い条件は欠損(missing)として、合格にしない"
#   ],
#   "引数": {
#     "config": "設定", "state": "状態", "data": "成績の元", "symbol": "銘柄",
#     "first": "期間の始めの取引日", "last": "期間の終わりの取引日", "version": "固定した版",
#     "counted": "数えた取引", "practice": "実践中の銘柄の一覧(候補自身は含まない)"
#   },
#   "戻り値": {"found": "(判定の真偽, 判定の文字)の組。キーはSTRICT_CHECKS"}
# }
def _strict(
    config: ModesConfig,
    state: ModeState,
    data: ModeData,
    symbol: str,
    first: int,
    last: int,
    version: str | None,
    counted: list[Trade],
    practice: Sequence[str],
    today: int,
) -> dict[str, tuple[bool, str]]:
    days = list(data.open_days(symbol, first, last)) if first <= last else []
    daily = _daily(counted)
    series = [daily.get(day, 0.0) for day in days]
    budget = config.budget_yen
    pnls = [item.pnl for item in counted]
    c1, _ = criteria.c1_status(pnls, config.promote_hac_z)
    c2 = criteria.c2_status(first if first <= last else None, last, config.promote_span_days)
    frozen = data.frozen.get(symbol)
    if frozen is not None and frozen.version != version:
        frozen = None
    c3, _ = criteria.c3_series_status(None if frozen is None else frozen.daily)
    c4, _ = criteria.c4_status(series, budget, config.promote_max_drawdown_share)
    c5, _ = criteria.c5_status(
        series,
        budget,
        config.promote_ruin_share,
        config.promote_bootstrap_block,
        config.promote_bootstrap_runs,
        config.promote_bootstrap_seed,
    )
    c6 = _c6_status(config, data, symbol, frozen, series)
    c7 = _c7_status(config, state, data, symbol, days, first, last, version, counted)
    c8, _ = criteria.c8_status([item.cost for item in counted], pnls, config.promote_cost_share)
    c9 = _holdout_status(config, state, data, symbol, first, today, version)
    c10 = _portfolio_status(config, state, data, symbol, first, last, days, daily, practice)
    results = {
        "c1_hac": c1,
        "c2_span": c2,
        "c3_stable": c3,
        "c4_drawdown": c4,
        "c5_ruin": c5,
        "c6_multiple": c6,
        "c7_both_accounts": c7,
        "c8_cost": c8,
        "c9_holdout": c9,
        "c10_portfolio": c10,
    }
    return {name: (status == criteria.PASS, status) for name, status in results.items()}


# {
#   "責務": {"_c7_status": "C7: runtimeの仮想口座とpaperの口座の、両方がC1を満たし後半の利益が正かを判定する"},
#   "処理": [
#     "runtime側は数えた取引をまとめて1口座にする(runtimeの口座を増やしても2口座にならない)",
#     "paper側にも同じ期間、緊急停止の除外、固定した版の条件をかける",
#     "取引の無い口座は数えない。2口座そろわなければ欠損"
#   ],
#   "引数": {
#     "config": "設定", "state": "状態", "data": "成績の元", "symbol": "銘柄",
#     "days": "評価の取引日の一覧", "first": "期間の始めの取引日", "last": "期間の終わりの取引日",
#     "version": "固定した版", "counted": "runtimeの口座の数えた取引"
#   },
#   "戻り値": {"status": "pass、fail、missing"}
# }
def _c7_status(
    config: ModesConfig,
    state: ModeState,
    data: ModeData,
    symbol: str,
    days: Sequence[int],
    first: int,
    last: int,
    version: str | None,
    counted: Sequence[Trade],
) -> str:
    paper = _exact(
        _counted_trades(state, data.paper_trades or (), symbol, first, last, version), version
    )
    per_account = {}
    for name, mine in (("runtime", counted), ("paper", paper)):
        if not mine:
            continue
        account_c1, _ = criteria.c1_status([item.pnl for item in mine], config.promote_hac_z)
        second_half = criteria.second_half_total(days, _daily(mine), first, last)
        per_account[name] = account_c1 == criteria.PASS and second_half > 0
    return criteria.c7_status(per_account)


# {
#   "責務": {"_c6_status": "C6: 登録で固定した手法(DSRかSPA)だけで、試行を考えた多重検定を判定する"},
#   "処理": [
#     "銘柄の固定した手法を取る。登録が無ければ dsr",
#     "固定した手法の判定だけを criteria.c6_by_method で返す。もう一方が合格でも使わない",
#     "SPAを固定した時だけSPAを計算する(DSRを固定した時はSPAを計算しない)"
#   ],
#   "引数": {
#     "config": "設定", "data": "成績の元", "symbol": "銘柄",
#     "frozen": "固定した版の登録列(SPAの系列)。無ければNone",
#     "series": "仮想取引の日ごとの損益(DSRに使う)"
#   },
#   "戻り値": {"status": "pass、fail、missing"}
# }
def _c6_status(
    config: ModesConfig,
    data: ModeData,
    symbol: str,
    frozen: FrozenSeries | None,
    series: Sequence[float],
) -> str:
    method = data.c6_methods.get(symbol, criteria.C6_METHOD_DSR)
    dsr = criteria.MISSING
    spa = criteria.MISSING
    if method == criteria.C6_METHOD_DSR:
        dsr, _ = criteria.c6_status(series, data.trials, data.var_sr, config.promote_pvalue)
    elif method == criteria.C6_METHOD_SPA:
        spa = _spa_status(config, frozen)
    return criteria.c6_by_method(method, dsr, spa)


# {
#   "責務": {"_spa_status": "C6のSPA: 版の登録列と他の試行の系列で、候補が最良で有意かを判定する"},
#   "処理": [
#     "登録列か他の試行の系列が無い、または長さが登録列の日数と違えば欠損(合格にしない)",
#     "登録列を列0に、他の試行を列1以降にして criteria.c6_spa_status へ渡す"
#   ],
#   "引数": {"config": "設定", "frozen": "固定した版の登録列。無ければNone"},
#   "戻り値": {"status": "pass、fail、missing"}
# }
def _spa_status(config: ModesConfig, frozen: FrozenSeries | None) -> str:
    if frozen is None or frozen.others is None:
        return criteria.MISSING
    series = [frozen.daily[day] for day in sorted(frozen.daily)]
    if any(len(item) != len(series) for item in frozen.others):
        return criteria.MISSING
    matrix = [[value, *(item[row] for item in frozen.others)] for row, value in enumerate(series)]
    status, _ = criteria.c6_spa_status(
        matrix,
        0,
        config.promote_pvalue,
        config.promote_bootstrap_runs,
        config.promote_bootstrap_block,
        config.promote_bootstrap_seed,
    )
    return status


# {
#   "責務": {"_holdout_status": "C9: 固定した版の確認期間で、C1が正のままかを判定する"},
#   "処理": [
#     "確認期間の結果が無い、または版が違えば欠損か不合格",
#     "確認期間が評価期間より後でなければ不合格",
#     "確認期間の数えた取引でC1(HAC下限)を判定する"
#   ],
#   "引数": {
#     "config": "設定", "state": "状態", "data": "成績の元", "symbol": "銘柄",
#     "last": "評価期間の終わりの取引日", "version": "固定した版"
#   },
#   "戻り値": {"status": "pass、fail、missing"}
# }
def _holdout_status(
    config: ModesConfig,
    state: ModeState,
    data: ModeData,
    symbol: str,
    first: int,
    today: int,
    version: str | None,
) -> str:
    holdout = data.holdouts.get(symbol)
    if holdout is None or version is None:
        return criteria.MISSING
    # 確認期間は評価の期間の後ろ。版が違うか、評価の期間より前なら不合格
    if holdout.version != version or holdout.first_day <= first:
        return criteria.FAIL
    # 確認期間が終わっていなければ、まだ判定できない(欠損)
    if holdout.last_day > today - 1:
        return criteria.MISSING
    mine = _exact(
        _counted_trades(
            state, holdout.trades, symbol, holdout.first_day, holdout.last_day, version
        ),
        version,
    )
    status, _ = criteria.c1_status([item.pnl for item in mine], config.promote_hac_z)
    return status


# {
#   "責務": {"_portfolio_status": "C10: 候補を実践中の銘柄に足したとき、全体が悪くならないかを判定する"},
#   "処理": [
#     "実践中の銘柄それぞれの、同じ評価期間の取引を、その銘柄の固定した版で数える",
#     "候補の取引日の集合と、銘柄ごとの日の損益を、criteria.c10_statusへ渡す"
#   ],
#   "引数": {
#     "config": "設定", "state": "状態", "data": "成績の元", "symbol": "候補の銘柄",
#     "first": "期間の始めの取引日", "last": "期間の終わりの取引日", "days": "候補の取引日の一覧",
#     "daily": "候補の日ごとの損益", "practice": "実践中の銘柄の一覧"
#   },
#   "戻り値": {"status": "pass、fail、missing"}
# }
def _portfolio_status(
    config: ModesConfig,
    state: ModeState,
    data: ModeData,
    symbol: str,
    first: int,
    last: int,
    days: list[int],
    daily: dict[int, float],
    practice: Sequence[str],
) -> str:
    existing = []
    for other in practice:
        if other == symbol:
            continue
        other_version = state.model_of(other)[1]
        mine = _exact(
            _counted_trades(state, data.trades, other, first, last, other_version), other_version
        )
        calendar = set(data.open_days(other, first, last)) if first <= last else set()
        existing.append((calendar, _daily(mine)))
    status, _, _ = criteria.c10_status((set(days), daily), existing)
    return status


# {
#   "責務": {"evaluate_candidate": "銘柄が昇格か再開の条件を満たすかを判定する"},
#   "処理": [
#     "モデルの固定と、評価に変わった時刻のうち遅いほうの翌取引日から、前の取引日までを期間にする",
#     "期間の取引日数、仮想の取引の件数、損益の合計、利益合計÷損失合計、最大の下落を求める",
#     "期間に全体の停止ルールの該当がないか、銘柄の停止ルールが今当てはまっていないかを調べる",
#     "注文の確認が済んでいるかを調べる",
#     "strictなら、設計書のC1〜C10も判定に加える(欠損は不合格)"
#   ],
#   "引数": {
#     "config": "設定", "state": "状態", "symbol": "銘柄", "now_ms": "判定の時刻",
#     "data": "成績の元",
#     "requirement": "必要な(取引日数, 件数)", "floor_ms": "評価に変わった時刻。なければNone",
#     "strict": "真なら昇格のC1〜C10も判定する(再開は偽)",
#     "practice": "strictの時の、実践中の銘柄の一覧(C10に使う)"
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
    *,
    strict: bool = False,
    practice: Sequence[str] = (),
) -> Candidate:
    today = day_of(now_ms)
    last = today - 1
    model_ms, version = state.model_of(symbol)
    checks = dict.fromkeys(CHECKS, False)
    extra = dict.fromkeys(STRICT_CHECKS, False) if strict else {}
    marks = dict.fromkeys(STRICT_CHECKS, criteria.MISSING) if strict else {}
    if model_ms is None:
        checks.update(extra)
        return Candidate(
            symbol, False, checks, None, last, 0, 0, 0.0, None, 0.0, None, requirement, marks
        )
    first = day_of(max(model_ms, floor_ms if floor_ms is not None else model_ms)) + 1
    holdout = data.holdouts.get(symbol)
    if strict and holdout is not None:
        # 確認期間は見ていない期間として残すため、評価の期間は確認期間の前で終える
        last = min(last, holdout.first_day - 1)
    days = list(data.open_days(symbol, first, last)) if first <= last else []
    counted = _counted_trades(state, data.trades, symbol, first, last, version)
    # 昇格は、固定した版の予測から建てた取引だけで判定する(鍵の無い取引は数えない)
    if strict:
        counted = _exact(counted, version)
    daily = _daily(counted)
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
    if strict:
        found = _strict(config, state, data, symbol, first, last, version, counted, practice, today)
        extra = {name: ok for name, (ok, _) in found.items()}
        marks = {name: status for name, (_, status) in found.items()}
        checks.update(extra)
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
        marks,
    )
