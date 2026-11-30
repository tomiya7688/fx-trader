# {
#   "責務": {"decision": "費用と期待値を求めて、費用を超える見込みがある行だけ建てる向きを決める"},
#   "補足": [
#     "値と費用は価格差です。向きは買いが1、売りが-1、建てないが0です",
#     "費用の式は、模擬の売買(backtest)の往復の費用に合わせます",
#     "費用と期待値には、予測の時刻に分かる値だけを渡します"
#   ]
# }
import numpy as np
from numpy.typing import ArrayLike

from fx_trader.predict.backtest import Costs, EdgeWeight

# 建てる判定の方式。値の変化の方向と大きさ、変化の直接予測、両方の一致
DECISIONS: tuple[str, ...] = ("direction_size", "change", "agree")


# {
#   "責務": {"entry_cost": "建ててから決済するまでの往復の費用を、価格差で見積もる"},
#   "処理": [
#     "往復のスプレッドとすべりを、スプレッドの倍数で求める",
#     "両方の約定の手数料を、価格に対する割合で足す"
#   ],
#   "引数": {
#     "price": "予測で使う最後の足の価格(中値)",
#     "spread": "予測で使う最後の足のスプレッド",
#     "costs": "費用の条件"
#   },
#   "戻り値": {"cost": "行ごとの往復の費用(float64)"},
#   "補足": ["入力に有限でない値がある行は、費用も有限でない値になります"]
# }
def entry_cost(price: ArrayLike, spread: ArrayLike, costs: Costs) -> np.ndarray:
    price = np.asarray(price, dtype=np.float64)
    spread = np.asarray(spread, dtype=np.float64)
    return spread * (1 + 2 * costs.slippage_spreads) + 2 * costs.fee_rate * price


# {
#   "責務": {"expected_values": "2つの求め方で、値の変化の期待値を計算する"},
#   "処理": [
#     "上がる見込みの2倍から1を引いた値に、変化の大きさの予測を掛ける",
#     "変化の直接予測は、そのまま期待値にする"
#   ],
#   "引数": {
#     "prob_up": "上がる見込み(0から1)",
#     "magnitude": "値の変化の大きさの予測(0以上の価格差)",
#     "change": "値の変化の予測(符号付きの価格差)"
#   },
#   "戻り値": ["方向と大きさから求めた期待値", "変化の直接予測の期待値"]
# }
def expected_values(
    prob_up: ArrayLike, magnitude: ArrayLike, change: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    prob_up = np.asarray(prob_up, dtype=np.float64)
    by_size = (2 * prob_up - 1) * np.asarray(magnitude, dtype=np.float64)
    return by_size, np.asarray(change, dtype=np.float64)


# {
#   "責務": {"method_expected_value": "指定の方式の期待値を、行ごとに1つの値にする"},
#   "処理": [
#     "2つの期待値を求める",
#     "1つの期待値を使う方式は、その値を返す",
#     "一致の方式は、2つの符号が反対なら0、他は大きさが小さい方にする"
#   ],
#   "引数": {
#     "decision": "DECISIONSのどれか",
#     "prob_up": "上がる見込み(0から1)",
#     "magnitude": "値の変化の大きさの予測(0以上の価格差)",
#     "change": "値の変化の予測(符号付きの価格差)"
#   },
#   "戻り値": {"expected": "行ごとの期待値(符号付きの価格差)"},
#   "エラー": {"ValueError": "知らない方式"},
#   "補足": [
#     "費用が0以上なら、大きさが費用を超える行の符号が、decideの向きと同じになります",
#     "使う期待値がnanの行は、nanになります"
#   ]
# }
def method_expected_value(
    decision: str, prob_up: ArrayLike, magnitude: ArrayLike, change: ArrayLike
) -> np.ndarray:
    if decision not in DECISIONS:
        raise ValueError(f"知らない建てる判定の方式です: {decision!r}")
    by_size, by_change = expected_values(prob_up, magnitude, change)
    if decision == "direction_size":
        return by_size
    if decision == "change":
        return by_change
    # nanは比較がFalseになるので、小さい方を選ぶ側に進んでnanが残る
    smaller = np.sign(by_size) * np.minimum(np.abs(by_size), np.abs(by_change))
    return np.where(by_size * by_change < 0, 0.0, smaller)


# {
#   "責務": {"decide": "指定の方式で、行ごとに建てる向きを決める"},
#   "処理": [
#     "2つの期待値を求める",
#     "期待値の大きさが費用を超える行を、期待値の符号の向きにする",
#     "一致の方式は、2つの向きが同じ行だけ残す"
#   ],
#   "引数": {
#     "decision": "DECISIONSのどれか",
#     "prob_up": "上がる見込み(0から1)",
#     "magnitude": "値の変化の大きさの予測(0以上の価格差)",
#     "change": "値の変化の予測(符号付きの価格差)",
#     "cost": "往復の費用(価格差)。全部の行で同じ値なら1つでもよい"
#   },
#   "戻り値": {"signals": "行ごとの向き(int8の1、-1、0)"},
#   "エラー": {"ValueError": "知らない方式か、行の数が合わない"},
#   "補足": [
#     "期待値の大きさが費用と等しい行は建てません",
#     "使う期待値か費用が有限でない行は建てません"
#   ]
# }
def decide(
    decision: str,
    prob_up: ArrayLike,
    magnitude: ArrayLike,
    change: ArrayLike,
    cost: ArrayLike,
) -> np.ndarray:
    if decision not in DECISIONS:
        raise ValueError(f"知らない建てる判定の方式です: {decision!r}")
    by_size, by_change = expected_values(prob_up, magnitude, change)
    cost = np.asarray(cost, dtype=np.float64)
    if decision == "direction_size":
        return beyond_cost(by_size, cost)
    if decision == "change":
        return beyond_cost(by_change, cost)
    first, second = beyond_cost(by_size, cost), beyond_cost(by_change, cost)
    return np.where(first == second, first, 0).astype(np.int8)


# {
#   "責務": {"beyond_cost": "期待値の大きさが費用を超える行の向きを返す"},
#   "処理": [
#     "期待値と費用が有限で、期待値の大きさが費用より大きい行を選ぶ",
#     "選んだ行は期待値の符号、他の行は0にする"
#   ],
#   "引数": {"expected": "期待値(価格差)", "cost": "往復の費用(価格差)"},
#   "戻り値": {"signals": "行ごとの向き(int8の1、-1、0)"}
# }
def beyond_cost(expected: ArrayLike, cost: ArrayLike) -> np.ndarray:
    expected = np.asarray(expected, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    # 費用が負の無限だと比較が成り立つので、有限かどうかを別に調べる
    enter = np.isfinite(expected) & np.isfinite(cost) & (np.abs(expected) > cost)
    return np.where(enter, np.sign(expected), 0).astype(np.int8)


# {
#   "責務": {"entry_weight": "純期待値に応じた、建玉の重みを行ごとに求める"},
#   "処理": [
#     "重み付けを使わない設定なら、全部の行を1にする",
#     "純期待値(期待値の大きさ−費用)を、費用のscale_costs倍で割り、0からw_maxに切る",
#     "有限でない値の行と、純期待値が0以下の行は0にする",
#     "w_min未満の重みは0にする"
#   ],
#   "引数": {
#     "expected": "期待値(価格差)。decideに渡す期待値と同じ値(method_expected_valueの値)",
#     "cost": "往復の費用(価格差)。decideに渡す費用と同じ値。全部の行で同じ値なら1つでもよい",
#     "weighting": "重み付けの条件"
#   },
#   "戻り値": {"weight": "行ごとの重み(float64)。0は建てない"},
#   "補足": [
#     "重みが正の行の向きは、decideの向きと同じです。decideが建てない行の重みは0です",
#     "費用が0で純期待値が正の行は、w_maxにします",
#     "予測の時刻に分かる期待値と費用だけで決まります"
#   ]
# }
def entry_weight(expected: ArrayLike, cost: ArrayLike, weighting: EdgeWeight) -> np.ndarray:
    expected, cost = np.broadcast_arrays(
        np.asarray(expected, dtype=np.float64), np.asarray(cost, dtype=np.float64)
    )
    if not weighting.enabled:
        return np.ones(expected.shape, dtype=np.float64)
    net = np.abs(expected) - cost
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = net / (weighting.scale_costs * cost)
    # 費用が0以下では割り算の結果が使えないので、純期待値が正なら上限にする
    raw = np.where(cost > 0, raw, np.inf)
    weight = np.minimum(raw, weighting.w_max)
    # nanは比較がFalseになるので、有限かどうかを別に調べる
    enter = np.isfinite(expected) & np.isfinite(cost) & (net > 0)
    weight = np.where(enter & (weight >= weighting.w_min), weight, 0.0)
    return weight.astype(np.float64)
