# {
#   "責務": {"execution": "指値と利益確定を選べる、1件の取引の模擬をする。注文は送らない"},
#   "補足": [
#     "決済の追い方、費用、建てない時間帯は、成行の模擬(backtest)と同じ関数を使います",
#     "方向は買いが1、売りが-1です"
#   ]
# }
from dataclasses import dataclass

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import (
    Costs,
    Trade,
    _entry_bar,
    _no_entry,
    _passed,
    _quote,
    _trade,
)
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule

_ENTRIES = ("market", "limit")


# {
#   "責務": {"Plan": "約定の方式と利益確定の条件を保持する"},
#   "フィールド": {
#     "entry": "建て方。marketは成行、limitは指値",
#     "take_profit_atr": "建値から利益確定の指値までの幅の、ATRに対する倍率。0は利益確定なし",
#     "limit_minutes": "建ての指値が有効な足の本数(分)。成行では使わない"
#   },
#   "エラー": {"ValueError": "建て方が不明、倍率が負かnan、有効な分が1未満"}
# }
@dataclass(frozen=True)
class Plan:
    entry: str
    take_profit_atr: float
    limit_minutes: int

    # {
    #   "責務": {"__post_init__": "模擬できない条件を、作る時に除く"},
    #   "処理": ["建て方、利益確定の倍率、有効な分を確かめる"],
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


# {
#   "責務": {"execute": "合図1件を指定の条件で建てて、決済まで追う"},
#   "処理": [
#     "方向0、損切りの幅がない合図、利益確定を置くのにATRがない合図を除く",
#     "予測の時刻の1分後に始まる足がない合図と、建てない時間帯の合図を除く",
#     "成行は、その足の始値で建てる",
#     "指値は、合図の足の終値の有利な気配に置き、通り抜けた最初の足で建てる",
#     "backtestと同じ条件と、利益確定の指値で決済する"
#   ],
#   "引数": {
#     "series": "1つの評価区間の1分足", "position": "合図の足(予測で使う最後の足)の位置",
#     "direction": "買いが1、売りが-1、建てないが0", "stop_width": "損切りの幅(価格差)",
#     "atr": "合図の時のATR(価格差)。利益確定を置かない場合は使わない",
#     "horizon_min": "建玉を持つ最長の分。約定した足の開始から数える",
#     "plan": "約定の方式と利益確定の条件", "costs": "費用の条件",
#     "rule": "取引日と全決済の規則。既定はFXと暗号資産"
#   },
#   "戻り値": {"trade": "決済まで終えた取引。建てないか指値が約定しなければNone"},
#   "エラー": {"IndexError": "合図の位置が系列の外"},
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
) -> Trade | None:
    ts = series.ts_ms
    # 負の位置は末尾から数えてしまうので、ここで失敗させる
    if not 0 <= position < len(ts):
        raise IndexError(f"合図の位置が系列の外です: {position}")
    direction = int(direction)
    # nanは比較がFalseになるので、一緒に除ける
    width = float(stop_width)
    if direction == 0 or not width > 0:
        return None
    target_offset = 0.0
    if plan.take_profit_atr > 0:
        target_offset = float(plan.take_profit_atr * atr)
        if not target_offset > 0:
            return None
    first = _entry_bar(ts, position, rule)
    if first is None:
        return None
    entry, limit_price = first, None
    if plan.entry == "limit":
        # 予測の時刻に分かる値(合図の足の終値とスプレッド)で、決済と同じ側の気配に置く
        limit_price = _quote(series.close[position], series.spread[position], -direction)
        entry = _limit_fill_bar(series, first, direction, limit_price, plan.limit_minutes, rule)
        if entry is None:
            return None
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
    )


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
