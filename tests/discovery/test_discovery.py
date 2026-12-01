import numpy as np

from fx_trader.discovery.rules import make_items, pair_stats, pair_t, rule_position
from fx_trader.discovery.stats import bh_fdr, bonferroni_z, day_t, winsor


def test_bh_fdr_rejects_small_p_only():
    p = np.array([0.0001, 0.0004, 0.2, 0.5, 0.9])
    rej, padj = bh_fdr(p, 0.05)
    assert rej.tolist() == [True, True, False, False, False]
    assert (padj >= p).all()


def test_bonferroni_z_grows_with_trials():
    assert bonferroni_z(1) < bonferroni_z(100) < bonferroni_z(100000)


def test_day_t_counts_empty_days_as_zero():
    pnl = np.array([1.0, 1.0, -0.5])
    day = np.array([1, 1, 3])
    mean, t, n = day_t(pnl, day, np.arange(1, 6))
    assert n == 5
    assert abs(mean - 1.5 / 5) < 1e-9


def test_winsor_clips_tails():
    y = np.r_[np.zeros(1000), 1e6]
    assert winsor(y, 0.01).max() < 1e6


def test_pair_stats_matches_direct_calculation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3))
    y = rng.normal(size=4000)
    A, names = make_items(X, ["a", "b", "c"], edge=0.2, min_rows=100)
    n, s, q = pair_stats(A, y, np.ones(4000, dtype=bool))
    m = (A[:, 0] > 0) & (A[:, 3] > 0)
    assert int(n[0, 3]) == int(m.sum())
    assert abs(s[0, 3] - y[m].sum()) < 1e-3
    mean, t = pair_t(n, s, q)
    assert abs(mean[0, 3] - y[m].mean()) < 1e-6


def test_rule_position_and_condition():
    A = np.array([[1, 0], [1, 1], [0, 1]], dtype=np.float32)
    assert rule_position(A, (0, 1), -1.0).tolist() == [0.0, -1.0, 0.0]
