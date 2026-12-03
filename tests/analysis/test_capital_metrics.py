"""元手に対する成績(analysis/capital_metrics.py)のテスト。"""

import numpy as np

from fx_trader.analysis import capital_metrics as cm


def test_scale_to_vol_hits_target_volatility():
    rng = np.random.default_rng(0)
    pnl = rng.normal(5, 100, 2000)  # bp
    r, lev = cm.scale_to_vol(pnl, target_vol=0.2, max_lev=1e9)
    assert abs(r.std(ddof=1) * np.sqrt(365) - 0.2) < 1e-9
    assert lev > 0


def test_max_drawdown_hand_example():
    r = np.array([0.10, -0.20, 0.05, 0.30])  # 1.1 -> 0.88 -> 0.924 -> 1.2012
    dd, rec = cm.max_drawdown(r)
    assert abs(dd - 0.20) < 1e-12
    assert rec == 2  # 谷から2日目に前の高値(1.1)を超える


def test_ruin_probability_zero_for_positive_and_one_for_certain_loss():
    assert cm.ruin_probability(np.full(300, 0.001), b=200) == 0.0
    assert cm.ruin_probability(np.full(300, -0.05), b=200) == 1.0


def test_capital_metrics_signs():
    rng = np.random.default_rng(1)
    good = cm.capital_metrics(rng.normal(20, 100, 1500))
    bad = cm.capital_metrics(rng.normal(-20, 100, 1500))
    assert good["sharpe"] > 0 > bad["sharpe"]
    assert good["cagr"] > bad["cagr"]
    assert good["ruin_p"] <= bad["ruin_p"]
