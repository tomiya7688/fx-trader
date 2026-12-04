import numpy as np

from fx_trader.integration.allocation_growth import growth_at


def test_positive_mean_with_large_swing_shrinks_at_full_size_and_grows_when_small():
    # 平均は+50bpだが、振れが大きい列
    pnl = np.tile([1550.0, -1450.0], 200)
    full = growth_at(pnl, 1.0, ruin_draws=50)
    small = growth_at(pnl, 0.1, ruin_draws=50)
    assert full["final_multiple"] < 1.0
    assert full["cagr"] < 0.0
    assert small["final_multiple"] > 1.0


def test_wealth_stays_zero_after_total_loss():
    found = growth_at(np.array([100.0, -12000.0, 500.0] * 20), 1.0, ruin_draws=50)
    assert found["final_multiple"] == 0.0
    assert found["cagr"] == -1.0
    assert found["max_dd"] == 1.0


def test_missing_days_are_flat_days():
    found = growth_at(np.array([np.nan, 100.0, np.nan]), 1.0, ruin_draws=10)
    assert np.isclose(found["final_multiple"], 1.01)
    assert found["days"] == 3
