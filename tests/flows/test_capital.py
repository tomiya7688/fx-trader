"""元手の円で見た損益の計算を確かめます。"""

import numpy as np
import pytest

from fx_trader.flows import capital


# {
#   "責務": {"test_yen_follows_notional": "円の損益は、元手×倍率の建玉にbpを掛けた値になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_yen_follows_notional():
    days = np.array([19724, 19725, 19726, 20090])  # 2024年が3日、2025年が1日
    net = np.array([10.0, -30.0, 5.0, 20.0])
    found = capital.yen_summary(days, net, capital_jpy=100_000, multiple=10)
    assert found["notional_jpy"] == 1_000_000
    assert found["years"] == {"2024": pytest.approx(-1500.0), "2025": pytest.approx(2000.0)}
    assert found["total_jpy"] == pytest.approx(500.0)
    assert found["worst_day_jpy"] == pytest.approx(-3000.0)
    assert found["max_drawdown_jpy"] == pytest.approx(3000.0)


# {
#   "責務": {"test_orders_below_minimum_are_not_possible": "最小数量に届かなければ建てられない"},
#   "引数": {},
#   "戻り値": []
# }
def test_orders_below_minimum_are_not_possible():
    prices = {"USD_JPY": 150.0, "GBP_JPY": 200.0}
    ok = capital.orders(100_000, 1, prices, min_units=100)
    assert ok["possible"]
    assert ok["units"] == {"USD_JPY": 333, "GBP_JPY": 250}
    small = capital.orders(10_000, 1, prices, min_units=100)
    assert not small["possible"]


# {
#   "責務": {"test_multiple_above_limit_is_rejected": "上限を超える倍率は計算しない"},
#   "引数": {},
#   "戻り値": []
# }
def test_multiple_above_limit_is_rejected():
    with pytest.raises(ValueError):
        capital.yen_summary(np.array([1]), np.array([1.0]), 100_000, multiple=25, limit=20)


# {
#   "責務": {"test_empty_or_broken_input_is_rejected": "空の入力と0以下の価格は計算しない"},
#   "引数": {},
#   "戻り値": []
# }
def test_empty_or_broken_input_is_rejected():
    with pytest.raises(ValueError):
        capital.yen_summary(np.array([]), np.array([]), 100_000, multiple=1)
    with pytest.raises(ValueError):
        capital.orders(100_000, 1, {}, min_units=100)
    with pytest.raises(ValueError):
        capital.orders(100_000, 1, {"USD_JPY": 0.0}, min_units=100)
