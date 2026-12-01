import numpy as np

from fx_trader.predict import criteria as c


def test_pnl_metrics_has_many():
    rng = np.random.default_rng(0)
    m = c.pnl_metrics(rng.normal(1, 5, 80))
    for key in ("n", "mean_bp", "win_low", "sharpe", "sortino", "neg_cvar_bp", "neg_dd_bp",
                "win_loss_ratio", "halves_agree", "recent_agrees"):  # fmt: skip
        assert key in m
    assert c.pnl_metrics([])["n"] == 0


def test_calibration_perfect_vs_bad():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.uniform(size=4000) < p).astype(float)
    good = c.calibration_metrics(p, y)
    bad = c.calibration_metrics(np.where(p > 0.5, 0.99, 0.01), y)
    assert good["ece"] < 0.05 < bad["ece"]
    assert abs(good["slope"] - 1) < 0.2


def test_pareto_and_ranks():
    m = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 0.0], [np.nan, 2.0]])
    assert c.pareto_front(m).tolist() == [True, True, False, True]
    # 1列だけ高い候補より、両方そこそこの候補をBordaで上にしない場合もあるが順序は安定
    assert c.select_multi(m, keep=[1, 1, 1, 0])[-1] == 3
    assert sorted(c.select_multi(m)) == [0, 1, 2, 3]


def test_borda_penalizes_single_metric_winner():
    m = np.array([[10.0, -9.0, -9.0], [3.0, 2.0, 2.0], [2.0, 3.0, 3.0]])
    assert int(np.argmax(c.borda_score(m))) != 0
    assert int(np.argmax(c.geometric_rank_score(m))) != 0


def test_gate():
    x = np.full(30, 1.0) + np.random.default_rng(2).normal(0, 1, 30)
    assert c.passes_gate(x, min_n=20, alpha=0.05, tests=10)
    assert not c.passes_gate(x, min_n=40)
    assert not c.passes_gate(
        np.random.default_rng(3).normal(0, 1, 30), min_n=20, alpha=0.01, tests=50
    )
    assert c.cost_sensitivity(3.0, 1.0) == 2.0
    assert c.max_abs_correlation([1, 2, 3, 4], [[2, 4, 6, 8]]) > 0.99
