from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.backtest import Costs, simulate
from fx_trader.predict.decision import (
    DECISIONS,
    decide,
    entry_cost,
    expected_values,
    method_expected_value,
)
from fx_trader.predict.series import Series

JST = timezone(timedelta(hours=9))


# {
#   "責務": {"flat": "値とスプレッドが一定の、日本時間の昼から始まる1分足を作る"},
#   "処理": ["連続する時刻を作り、4本値を同じ値にする"],
#   "引数": {"price": "中値", "spread": "スプレッド", "size": "足の本数"},
#   "戻り値": {"series": "1分足"}
# }
def flat(price, spread, size=20):
    start = to_ms(datetime(2024, 1, 10, 12, 0, tzinfo=JST))
    ts = start + np.arange(size, dtype=np.int64) * MINUTE_MS
    return Series(ts, *(np.full(size, price) for _ in range(4)), np.full(size, spread))


def test_decision_names():
    assert DECISIONS == ("direction_size", "change", "agree")


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(
    ("price", "spread", "fee_rate", "slippage"),
    [
        (150.0, 0.02, 0.00002, 0.5),
        (150.0, 0.02, 0.00002, 0.0),
        (10_000_000.0, 3000.0, 0.0015, 1.0),
    ],
)
def test_cost_matches_simulated_round_trip(direction, price, spread, fee_rate, slippage):
    costs = Costs(fee_rate=fee_rate, slippage_spreads=slippage)
    series = flat(price, spread)
    stop = np.full(len(series.ts_ms), price / 2)
    (trade,) = simulate(series, [(0, direction)], horizon_min=5, stop=stop, costs=costs)
    paid = -trade.pnl_rate * trade.entry_price
    assert entry_cost(price, spread, costs) == pytest.approx(paid, rel=0.001)


def test_cost_value():
    costs = Costs(fee_rate=0.00002, slippage_spreads=0.5)
    assert entry_cost(150.0, 0.02, costs) == pytest.approx(0.046)


def test_cost_is_per_row():
    costs = Costs(fee_rate=0.001, slippage_spreads=0.5)
    price = np.array([100.0, 200.0], dtype=np.float32)
    cost = entry_cost(price, np.array([0.5, 1.0], dtype=np.float32), costs)
    assert cost.tolist() == pytest.approx([1.2, 2.4])
    assert cost.dtype == np.float64


def test_expected_values():
    by_size, by_change = expected_values([0.75, 0.25, 0.5], [2.0, 2.0, 2.0], [0.1, -0.2, 0.0])
    assert by_size.tolist() == [1.0, -1.0, 0.0]
    assert by_change.tolist() == [0.1, -0.2, 0.0]


def test_direction_size_enters_only_beyond_cost():
    # 期待値は0.1、-0.1、0.04、0。変化の直接予測は使わない
    result = decide(
        "direction_size",
        [0.55, 0.45, 0.55, 0.5],
        [1.0, 1.0, 0.4, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
        0.05,
    )
    assert result.tolist() == [1, -1, 0, 0]
    assert result.dtype == np.int8


@pytest.mark.parametrize("decision", DECISIONS)
def test_equal_to_cost_does_not_enter(decision):
    # 2進数で割り切れる値にして、期待値を費用とちょうど同じにする
    result = decide(decision, [0.75, 0.25], [1.0, 1.0], [0.5, -0.5], 0.5)
    assert result.tolist() == [0, 0]


def test_change_uses_regression():
    # 方向と大きさは逆向きでも使わない
    result = decide("change", [0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.06, -0.06, 0.04], 0.05)
    assert result.tolist() == [1, -1, 0]
    assert result.dtype == np.int8


def test_agree_requires_both_beyond_cost_in_same_direction():
    # 順に、両方が上、両方が下、変化だけ超えない、大きさだけ超えない、向きが違う
    prob_up = [0.9, 0.1, 0.9, 0.52, 0.9]
    change = [0.2, -0.2, 0.04, 0.2, -0.2]
    result = decide("agree", prob_up, [1.0] * 5, change, 0.05)
    assert result.tolist() == [1, -1, 0, 0, 0]
    assert result.dtype == np.int8


def test_cost_is_applied_per_row():
    result = decide("change", [0.5, 0.5], [1.0, 1.0], [0.1, 0.1], [0.05, 0.2])
    assert result.tolist() == [1, 0]


@pytest.mark.parametrize("decision", DECISIONS)
def test_non_finite_does_not_enter(decision):
    nan, inf = np.nan, np.inf
    # 順に、見込みがnan、大きさと変化が無限、費用がnan、費用が無限、費用が負の無限、全部有限
    result = decide(
        decision,
        [nan, 0.9, 0.9, 0.9, 0.9, 0.9],
        [1.0, inf, 1.0, 1.0, 1.0, 1.0],
        [nan, inf, 0.5, 0.5, 0.5, 0.5],
        [0.05, 0.05, nan, inf, -inf, 0.05],
    )
    assert result.tolist() == [0, 0, 0, 0, 0, 1]


def test_only_used_values_must_be_finite():
    nan = np.nan
    assert decide("direction_size", [0.9], [1.0], [nan], 0.05).tolist() == [1]
    assert decide("change", [nan], [nan], [0.5], 0.05).tolist() == [1]
    assert decide("agree", [0.9], [1.0], [nan], 0.05).tolist() == [0]
    assert decide("agree", [nan], [1.0], [0.5], 0.05).tolist() == [0]


def test_unknown_decision_is_rejected():
    with pytest.raises(ValueError):
        decide("vote", [0.9], [1.0], [0.5], 0.05)


def test_decide_without_rows():
    result = decide("agree", [], [], [], [])
    assert result.tolist() == []
    assert result.dtype == np.int8


# {
#   "責務": {"test_method_expected_value": "方式ごとの期待値を確認する"},
#   "処理": [
#     "方向と大きさと、変化の直接予測は、それぞれの期待値になることを調べる",
#     "一致は向きが同じ行の小さい方、反対の行は0、有限でない行はnanになることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_method_expected_value():
    prob_up = np.array([0.75, 0.25, 0.75, 0.5, np.nan])
    magnitude = np.full(5, 2.0)
    change = np.array([3.0, -0.5, -3.0, 1.0, 1.0])
    values = {
        decision: method_expected_value(decision, prob_up, magnitude, change)
        for decision in DECISIONS
    }
    np.testing.assert_array_equal(values["direction_size"], [1.0, -1.0, 1.0, 0.0, np.nan])
    np.testing.assert_array_equal(values["change"], change)
    np.testing.assert_array_equal(values["agree"], [1.0, -0.5, 0.0, 0.0, np.nan])
    with pytest.raises(ValueError):
        method_expected_value("other", prob_up, magnitude, change)


# {
#   "責務": {"test_signals_follow_method_expected_value": "期待値と判定の向きが合うことを確認する"},
#   "処理": ["乱数の予測で、期待値の大きさが費用を超える行の符号と、判定の向きを比べる"],
#   "引数": {"decision": "建てる判定の方式"},
#   "戻り値": []
# }
@pytest.mark.parametrize("decision", DECISIONS)
def test_signals_follow_method_expected_value(decision):
    random = np.random.default_rng(0)
    prob_up = random.uniform(0, 1, 500)
    magnitude = random.uniform(0, 2, 500)
    change = random.normal(0, 1, 500)
    cost = random.uniform(0, 0.5, 500)
    value = method_expected_value(decision, prob_up, magnitude, change)
    expected = np.where(np.abs(value) > cost, np.sign(value), 0)
    signals = decide(decision, prob_up, magnitude, change, cost)
    assert signals.any()
    np.testing.assert_array_equal(signals, expected)
