# {
#   "責務": {
#     "execution": "指値と決済の方式を選べる、1件の取引の模擬と、決済の方式の判定をする"
#   },
#   "補足": [
#     "注文は送りません",
#     "決済の追い方、費用、建てない時間帯は、成行の模擬(backtest)と同じ関数を使います",
#     "決済の方式は、利益確定の指値、利益を追いかける決済、予想し直す決済です",
#     "判定には、その時点までに終わった足と、その時点までに出た合図だけを使います",
#     "方向は買いが1、売りが-1です"
#   ]
# }
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import (
    Costs,
    InstrumentCarry,
    Trade,
    _entry_bar,
    _fill,
    _no_entry,
    _passed,
    _quote,
    _trade,
    carry_days,
    stop_touched,
)
from fx_trader.predict.decision import entry_cost
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import (
    FX_CRYPTO_RULE,
    SessionRule,
    forced_exit_ms,
    is_day_horizon,
    label_end_ms,
)

_ENTRIES = ("market", "limit")


# {
#   "責務": {"Plan": "約定の方式と決済の方式の条件を保持する"},
#   "フィールド": {
#     "entry": "建て方。marketは成行、limitは指値",
#     "take_profit_atr": "建値から利益確定の指値までの幅の、ATRに対する倍率。0は利益確定なし",
#     "limit_minutes": "建ての指値が有効な足の本数(分)。成行では使わない",
#     "trail_start_atr": "追いかけ始める利益の幅の、ATRに対する倍率",
#     "trail_gap_atr": "最も有利な気配から水準までの幅の、ATRに対する倍率。0は追いかけない",
#     "repredict": "予想し直して決済する場合はTrue"
#   },
#   "エラー": {
#     "ValueError": "建て方が不明、倍率が負かnan、有効な分が1未満、幅がないのに開始の倍率がある"
#   }
# }
@dataclass(frozen=True)
class Plan:
    entry: str
    take_profit_atr: float
    limit_minutes: int
    trail_start_atr: float = 0.0
    trail_gap_atr: float = 0.0
    repredict: bool = False

    # {
    #   "責務": {"__post_init__": "模擬できない条件を、作る時に除く"},
    #   "処理": ["建て方、利益確定の倍率、有効な分、追いかける決済の倍率を確かめる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "条件が範囲の外"}
    # }
    def __post_init__(self) -> None:
        if self.entry not in _ENTRIES:
            raise ValueError(f"建て方が不明です: {self.entry}")
        # nanは比較がFalseになるので、一緒に除ける
        if not self.take_profit_atr >= 0:
            raise ValueError(f"利益確定の倍率は0以上にします: {self.take_profit_atr}")
        if self.limit_minutes < 1:
            raise ValueError(f"指値の有効な分は1以上にします: {self.limit_minutes}")
        start, gap = self.trail_start_atr, self.trail_gap_atr
        if not (start >= 0 and gap >= 0):
            raise ValueError(f"追いかける決済の倍率は0以上にします: {start}, {gap}")
        if start > 0 and gap == 0:
            raise ValueError(f"追いかける決済には、水準までの幅が必要です: {start}, {gap}")


# {
#   "責務": {"ExitState": "利益を追いかける決済の、足をまたいで持つ状態を保持する"},
#   "フィールド": {
#     "best_quote": "前の足までの、決済する側の最も有利な気配。まだなければNone",
#     "trail_level": "次の足から判定する追いかける水準。まだなければNone"
#   }
# }
@dataclass(frozen=True)
class ExitState:
    best_quote: float | None = None
    trail_level: float | None = None


# {
#   "責務": {"Reprediction": "予想し直す決済に使う、同じ版の合図を保持する"},
#   "フィールド": {
#     "ts_ms": "予測の時刻(昇順で重複なし)", "direction": "建てる向き(1、-1、0)",
#     "ev": "符号付きの価格差の期待値"
#   },
#   "エラー": {"ValueError": "長さが違う、予測の時刻が昇順でない"},
#   "補足": ["検証の区間の行だけを渡します。ない時刻は判定しません"]
# }
@dataclass(frozen=True, eq=False)
class Reprediction:
    ts_ms: np.ndarray
    direction: np.ndarray
    ev: np.ndarray

    # {
    #   "責務": {"__post_init__": "時刻で探せる形かを確かめる"},
    #   "処理": ["長さと、時刻の順を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "長さが違う、予測の時刻が昇順でない"}
    # }
    def __post_init__(self) -> None:
        if not len(self.ts_ms) == len(self.direction) == len(self.ev):
            raise ValueError("合図の長さが違います")
        if not np.all(np.diff(self.ts_ms) > 0):
            raise ValueError("合図の予測の時刻は、重複のない昇順にします")

    # {
    #   "責務": {"at": "指定の予測の時刻の合図を返す"},
    #   "処理": ["同じ時刻の行を探す"],
    #   "引数": {"predicted_ms": "予測の時刻"},
    #   "戻り値": {"signal": "(向き, 期待値)。行がなければNone"}
    # }
    def at(self, predicted_ms: int) -> tuple[int, float] | None:
        row = int(np.searchsorted(self.ts_ms, predicted_ms))
        if row == len(self.ts_ms) or self.ts_ms[row] != predicted_ms:
            return None
        return int(self.direction[row]), float(self.ev[row])


# {
#   "責務": {"execute": "合図1件を指定の条件で建てて、決済まで追う"},
#   "処理": [
#     "方向0、損切りの幅がない合図を除く",
#     "利益確定を置くか利益を追いかけるのにATRがない合図を除く",
#     "予測の時刻の1分後に始まる足がない合図と、建てない時間帯の合図を除く",
#     "成行は、その足の始値で建てる",
#     "指値は、合図の足の終値の有利な気配に置き、通り抜けた最初の足で建てる",
#     "backtestと同じ条件と、指定の決済の方式で決済する"
#   ],
#   "引数": {
#     "series": "1つの評価区間の1分足", "position": "合図の足(予測で使う最後の足)の位置",
#     "direction": "買いが1、売りが-1、建てないが0", "stop_width": "損切りの幅(価格差)",
#     "atr": "合図の時のATR(価格差)。利益確定も追いかける決済もない場合は使わない",
#     "horizon_min": "建玉を持つ最長の分。約定した足の開始から数える",
#     "plan": "約定の方式と決済の方式の条件", "costs": "費用の条件",
#     "rule": "取引日と全決済の規則。既定はFXと暗号資産",
#     "market": "fxかcrypto。1日後の場合は必ず指定する",
#     "carry": "銘柄の持ち越しの費用の条件。1日後だけに使う。Noneは費用なし",
#     "reprediction": "予想し直す決済に使う合図。その決済の方式の場合は必ず指定する"
#   },
#   "戻り値": {"trade": "決済まで終えた取引。建てないか指値が約定しなければNone"},
#   "エラー": {
#     "IndexError": "合図の位置が系列の外",
#     "ValueError": "1日後で建てる合図で市場の種類の指定がない、予想し直す決済で合図がない"
#   },
#   "補足": [
#     "建玉の数の制約はありません。呼び出し側で管理します",
#     "Noneからは、指値を取り消した時刻は分かりません"
#   ]
# }
def execute(
    series: Series,
    position: int,
    direction: int,
    stop_width: float,
    atr: float,
    horizon_min: int,
    plan: Plan,
    costs: Costs,
    rule: SessionRule = FX_CRYPTO_RULE,
    *,
    market: str | None = None,
    carry: InstrumentCarry | None = None,
    reprediction: Reprediction | None = None,
) -> Trade | None:
    ts = series.ts_ms
    # 負の位置は末尾から数えてしまうので、ここで失敗させる
    if not 0 <= position < len(ts):
        raise IndexError(f"合図の位置が系列の外です: {position}")
    # 合図がないまま進むと、時間まで持つ方式と同じ結果になる
    if plan.repredict and reprediction is None:
        raise ValueError("予想し直す決済には、合図が必要です")
    direction = int(direction)
    # nanは比較がFalseになるので、一緒に除ける
    width = float(stop_width)
    if direction == 0 or not width > 0:
        return None
    target_offset = take_profit_offset(plan, atr)
    if target_offset is None:
        return None
    trailing = plan.trail_gap_atr > 0
    if trailing and not atr > 0:
        return None
    first = _entry_bar(ts, position, rule)
    if first is None:
        return None
    entry, limit_price = first, None
    if plan.entry == "limit":
        # 予測の時刻に分かる値(合図の足の終値とスプレッド)で、決済と同じ側の気配に置く
        limit_price = entry_limit_price(series.close[position], series.spread[position], direction)
        entry = _limit_fill_bar(series, first, direction, limit_price, plan.limit_minutes, rule)
        if entry is None:
            return None
    trail = _trailing(series, direction, float(atr), plan, costs) if trailing else None
    early = None
    if plan.repredict:
        early = _repredicting(
            series, entry, direction, horizon_min, costs, reprediction, market, carry
        )
    return _trade(
        series,
        entry,
        direction,
        width,
        horizon_min,
        costs,
        limit_price=limit_price,
        target_offset=target_offset,
        rule=rule,
        market=market,
        carry=carry,
        trail=trail,
        early=early,
    )


# {
#   "責務": {"step_exit": "1本の足で、利益を追いかける決済を判定して状態を進める"},
#   "処理": [
#     "前の足までに求めた水準に、この足の決済する側の気配が届いたか調べる",
#     "この足の高値(買い)か安値(売り)の気配で、最も有利な気配を更新する",
#     "最も有利な気配で決済した場合の、手数料とすべりを引いた利益を求める",
#     "利益が開始の幅を超えたら、最も有利な気配から幅だけ戻った水準を次の足に使う"
#   ],
#   "引数": {
#     "state": "前の足までの状態", "series": "1分足", "bar": "終わった足の位置",
#     "direction": "建玉の向き", "entry_price": "費用を含む建値",
#     "atr": "合図の時のATR(価格差)", "plan": "決済の方式の条件", "costs": "費用の条件"
#   },
#   "戻り値": ["この足の後の状態", "この足が届いた水準。届かなければNone"],
#   "補足": [
#     "水準を上げた足では、その水準を判定しません。足の中の高値と安値の順は仮定しません",
#     "指値で建てた足には使いません",
#     "利益は、両方の約定の手数料と決済のすべりを引いた値です。すべりはこの足のスプレッドで",
#     "求めます。持ち越しの費用は含みません"
#   ]
# }
def step_exit(
    state: ExitState,
    series: Series,
    bar: int,
    direction: int,
    entry_price: float,
    atr: float,
    plan: Plan,
    costs: Costs,
) -> tuple[ExitState, float | None]:
    level = state.trail_level
    hit = None
    if level is not None and stop_touched(series, bar, direction, level):
        hit = level
    extreme = series.high[bar] if direction > 0 else series.low[bar]
    best = _quote(extreme, series.spread[bar], -direction)
    if state.best_quote is not None:
        best = max(best, state.best_quote) if direction > 0 else min(best, state.best_quote)
    # 開始の判定は、この気配で決済した場合の費用を引いた利益で行う
    price = best - direction * costs.slippage_spreads * series.spread[bar]
    profit = direction * (price - entry_price) - costs.fee_rate * (entry_price + price)
    # 最も有利な気配は有利な側にだけ動くので、水準も戻らない
    if plan.trail_gap_atr > 0 and profit > plan.trail_start_atr * atr:
        level = float(best - direction * plan.trail_gap_atr * atr)
    return ExitState(best, level), hit


# {
#   "責務": {"repredict_exit": "予想し直した結果から、早めに決済するかを判定する"},
#   "処理": [
#     "利益があり、残りの時間の割合で縮めた期待値が費用以下ならTrueにする",
#     "割合は1までにする"
#   ],
#   "引数": {
#     "pnl_quote": "今決済した場合の、費用を引いた損益(価格差)",
#     "edge": "建玉の向きに直した期待値(価格差)", "remaining_min": "時間の期限までの分",
#     "signal_min": "期待値が表す時間の分(予測の時刻から正解の終わりまで)",
#     "cost": "往復の費用(価格差)"
#   },
#   "戻り値": {"exit": "決済する場合はTrue。値がnanの場合はFalse"}
# }
def repredict_exit(
    pnl_quote: float, edge: float, remaining_min: int, signal_min: int, cost: float
) -> bool:
    return bool(pnl_quote > 0 and edge * min(remaining_min / signal_min, 1.0) <= cost)


# {
#   "責務": {"_trailing": "1件の建玉の、利益を追いかける決済の判定の関数を作る"},
#   "処理": ["状態を持ち、足ごとにstep_exitで進める"],
#   "引数": {
#     "series": "1分足", "direction": "建玉の向き", "atr": "合図の時のATR",
#     "plan": "決済の方式の条件", "costs": "費用の条件"
#   },
#   "戻り値": {"trail": "(足の位置, 建値)から、届いた水準かNoneを返す関数"}
# }
def _trailing(
    series: Series, direction: int, atr: float, plan: Plan, costs: Costs
) -> Callable[[int, float], float | None]:
    state = ExitState()

    # {
    #   "責務": {"trail": "終わった足で状態を進めて、届いた水準を返す"},
    #   "処理": ["step_exitを呼んで、状態を置き換える"],
    #   "引数": {"bar": "足の位置", "entry_price": "建値"},
    #   "戻り値": {"hit": "届いた水準。届かなければNone"}
    # }
    def trail(bar: int, entry_price: float) -> float | None:
        nonlocal state
        state, hit = step_exit(state, series, bar, direction, entry_price, atr, plan, costs)
        return hit

    return trail


# {
#   "責務": {"reprediction_exit": "予測の時刻の合図で、予想し直して早めに決済するかを判定する"},
#   "処理": [
#     "予測の時刻の1分前に始まる足の終値の、決済する側の気配と費用から損益と往復の費用を求める",
#     "1日後は、予測の時刻までに越えた区切りの持ち越しの費用を損益から引く",
#     "合図の向きが建玉と反対なら期待値を負にし、他は建玉の向きに直す",
#     "建玉の期限までの分と、合図の正解の終わりまでの分を渡して、repredict_exitで判定する"
#   ],
#   "引数": {
#     "signal": "予測の時刻の同じ版の合図の(向き, 期待値)",
#     "known_ms": "予測の時刻の1分前に始まる足の開始", "close": "その足の終値",
#     "spread": "その足のスプレッド", "entry_ms": "約定した足の開始",
#     "direction": "建玉の向き", "entry_price": "費用を含む建値", "horizon_min": "予想の時間幅(分)",
#     "costs": "費用の条件", "market": "fxかcrypto。1日後の場合は必ず指定する",
#     "carry": "銘柄の持ち越しの費用の条件。1日後だけに使う。Noneは費用なし"
#   },
#   "戻り値": {
#     "exit": "予測の時刻の1分後に始まる足の始値で決済する場合はTrue。合図の表す時間がなければFalse"
#   },
#   "エラー": {"ValueError": "1日後で、市場の種類の指定がない"},
#   "補足": ["過去データの模擬と仮想取引で同じ判定にします"]
# }
def reprediction_exit(
    signal: tuple[int, float],
    *,
    known_ms: int,
    close: float,
    spread: float,
    entry_ms: int,
    direction: int,
    entry_price: float,
    horizon_min: int,
    costs: Costs,
    market: str | None = None,
    carry: InstrumentCarry | None = None,
) -> bool:
    predicted_ms = known_ms + MINUTE_MS
    end_ms = int(label_end_ms(predicted_ms, horizon_min, market=market))
    signal_min = (end_ms - predicted_ms) // MINUTE_MS
    if signal_min <= 0:
        return False
    side, ev = signal
    price = _fill(close, spread, -direction, costs)
    pnl = direction * (price - entry_price) - costs.fee_rate * (entry_price + price)
    # 持ち越しの費用は、決済の損益と同じく1日後だけに付く
    if carry is not None and is_day_horizon(horizon_min):
        days = carry_days(entry_ms, predicted_ms, carry.triple_weekday)
        pnl -= entry_price * carry.rate(direction) * sum(count for _, count in days)
    edge = -abs(ev) if side == -direction else direction * ev
    remaining_min = (forced_exit_ms(entry_ms, horizon_min, market) - predicted_ms) // MINUTE_MS
    cost = float(entry_cost(close, spread, costs))
    return repredict_exit(pnl, edge, remaining_min, signal_min, cost)


# {
#   "責務": {"_repredicting": "1件の建玉の、予想し直す決済の判定の関数を作る"},
#   "処理": [
#     "決済を調べる足の2本前の足が終わった時刻を、予測の時刻にする",
#     "建てた足より前の足は使わない",
#     "予測の時刻の合図があれば、2本前の足の値でreprediction_exitを呼ぶ"
#   ],
#   "引数": {
#     "series": "1分足", "entry": "約定する足の位置", "direction": "建玉の向き",
#     "horizon_min": "予想の時間幅(分)", "costs": "費用の条件", "signals": "同じ版の合図",
#     "market": "fxかcrypto。1日後の場合は必ず指定する",
#     "carry": "銘柄の持ち越しの費用の条件。1日後だけに使う。Noneは費用なし"
#   },
#   "戻り値": {"early": "(足の位置, 建値)から、その足の始値で決済するかを返す関数"},
#   "エラー": {"ValueError": "1日後で、市場の種類の指定がない"},
#   "補足": ["足の欠けは先に決済になるので、2本前の足は2分前に始まります"]
# }
def _repredicting(
    series: Series,
    entry: int,
    direction: int,
    horizon_min: int,
    costs: Costs,
    signals: Reprediction,
    market: str | None,
    carry: InstrumentCarry | None,
) -> Callable[[int, float], bool]:
    entry_ms = int(series.ts_ms[entry])

    # {
    #   "責務": {"early": "予測の時刻の1分後に始まる足の始値で、決済するかを判定する"},
    #   "処理": ["予測の時刻の合図があれば、reprediction_exitを呼ぶ"],
    #   "引数": {"bar": "決済を調べる足の位置", "entry_price": "建値"},
    #   "戻り値": {"exit": "決済する場合はTrue。合図がなければFalse"}
    # }
    def early(bar: int, entry_price: float) -> bool:
        known = bar - 2
        if known < entry:
            return False
        known_ms = int(series.ts_ms[known])
        found = signals.at(known_ms + MINUTE_MS)
        if found is None:
            return False
        return reprediction_exit(
            found,
            known_ms=known_ms,
            close=series.close[known],
            spread=series.spread[known],
            entry_ms=entry_ms,
            direction=direction,
            entry_price=entry_price,
            horizon_min=horizon_min,
            costs=costs,
            market=market,
            carry=carry,
        )

    return early


# {
#   "責務": {"take_profit_offset": "建値から利益確定の指値までの価格差を求める"},
#   "処理": ["利益確定を置かない条件は0にする", "置く場合は、倍率にATRを掛ける"],
#   "引数": {"plan": "約定の方式と利益確定の条件", "atr": "合図の時のATR(価格差)"},
#   "戻り値": {"offset": "価格差。置くのに必要なATRがない場合はNone"}
# }
def take_profit_offset(plan: Plan, atr: float) -> float | None:
    if not plan.take_profit_atr > 0:
        return 0.0
    offset = float(plan.take_profit_atr * atr)
    # nanは比較がFalseになるので、一緒に除ける
    return offset if offset > 0 else None


# {
#   "責務": {"entry_limit_price": "建ての指値を、合図の足の気配から求める"},
#   "処理": ["合図の足の終値とスプレッドで、決済と同じ側の気配にする"],
#   "引数": {"close": "合図の足の終値", "spread": "合図の足のスプレッド", "direction": "向き"},
#   "戻り値": {"price": "指値"}
# }
def entry_limit_price(close: float, spread: float, direction: int) -> float:
    # 予測の時刻に分かる値で、有利な側の気配に置く
    return _quote(close, spread, -direction)


# {
#   "責務": {"_limit_fill_bar": "建ての指値が約定する足を探す"},
#   "処理": [
#     "最初の足から有効な本数まで、時刻の順に調べる",
#     "分が欠けるか建てない時間帯になれば、注文を取り消す",
#     "価格が指値を通り抜けた最初の足を返す"
#   ],
#   "引数": {
#     "series": "1分足", "first": "注文が有効になる足の位置", "direction": "買いが1、売りが-1",
#     "price": "指値", "minutes": "有効な足の本数",
#     "rule": "取引日と全決済の規則"
#   },
#   "戻り値": {"bar": "約定する足の位置。約定しなければNone"}
# }
def _limit_fill_bar(
    series: Series,
    first: int,
    direction: int,
    price: float,
    minutes: int,
    rule: SessionRule = FX_CRYPTO_RULE,
) -> int | None:
    ts = series.ts_ms
    for offset, bar in enumerate(range(first, min(first + minutes, len(ts)))):
        now_ms = int(ts[bar])
        if now_ms != int(ts[first]) + offset * MINUTE_MS or _no_entry(now_ms, rule):
            return None
        if _passed(series, bar, direction, price):
            return bar
    return None
