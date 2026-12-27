import numpy as np
import pytest

from fx_trader.integration.sizing import (
    GRID_JPY,
    interp_slip_bp,
    kelly_multiplier,
    make_grid,
    min_viable_budget,
    pareto_optimum,
    ruin_probability,
    simulate_daily,
    simulate_trades,
    summarize_days,
    walk_fill_bp,
)


def _tape():
    t = np.array([0.0, 0.1, 0.2, 5.0])
    p = np.array([100.0, 101.0, 103.0, 120.0])
    q = np.array([1.0, 1.0, 1.0, 10.0])
    buy = np.array([True, True, True, True])
    return t, p, q, buy


def test_walk_small_size_has_no_slip():
    t, p, q, buy = _tape()
    assert walk_fill_bp(t, p, q, buy, 0, 50.0, 1.0) == 0.0


def test_walk_crosses_trades_and_slips_adversely():
    t, p, q, buy = _tape()
    s = walk_fill_bp(t, p, q, buy, 0, 200.0, 1.0)  # 数量2: 100と101の平均100.5
    assert abs(s - 50.0) < 1e-6


def test_walk_exhausted_adds_tail():
    t, p, q, buy = _tape()
    exhausted = walk_fill_bp(t, p, q, buy, 0, 1000.0, 1.0)  # 数量10に対し3しか無い
    assert exhausted > walk_fill_bp(t, p, q, buy, 0, 300.0, 1.0)


def test_walk_sell_side_sign():
    t = np.array([0.0, 0.1])
    p = np.array([100.0, 99.0])
    q = np.array([1.0, 1.0])
    buy = np.array([False, False])
    assert walk_fill_bp(t, p, q, buy, 0, 200.0, 1.0) > 0


def test_interp_and_min_budget():
    row = np.arange(len(GRID_JPY), dtype=float)
    assert interp_slip_bp([10_000], row)[0] == 0.0
    assert interp_slip_bp([1e12], row)[0] == row[-1]
    assert min_viable_budget(0.001, 15_000_000, 0.1, 2) == 75_000


def test_kelly_bounds():
    m = kelly_multiplier(
        np.array([5.0, 100.0]),
        np.zeros(2),
        np.zeros(2),
        np.array([0.25, 0.25]),
        np.array([0.1, 0.1]),
    )
    assert m[0] == 0.5 and m[1] == 0.1


def test_simulate_trades_min_qty_and_cap():
    day = np.array([0, 0, 0, 1])
    pnl = np.array([-50.0, -50.0, -50.0, 10.0])
    px = np.full(4, 1_000_000.0)
    slips = np.zeros((4, len(GRID_JPY)))
    g = make_grid([100_000, 1_000_000], [0.5], [1], [0.001], [0.5])
    days, out, traded, skipped = simulate_trades(day, pnl, px, slips, 0.0, 0.1, 0.1, g)
    assert out.shape == (2, 2)
    assert traded[0] == 0 and skipped[0] == 4  # 5万円では最小数量0.1(10万円)に届かない
    assert traded[1] == 1 + 1  # 日0は最初の負けで上限を超え止まる、日1で1回
    assert out[0, 1] < 0 and out[1, 1] > 0


def test_streak_rule_shrinks():
    day = np.arange(8)
    pnl = np.array([-10.0] * 6 + [10.0, 10.0])
    px = np.full(8, 1_000_000.0)
    slips = np.zeros((8, len(GRID_JPY)))
    g = make_grid([1_000_000], [0.2], [1], [1.0], [1.0])
    _, fixed, _, _ = simulate_trades(day, pnl, px, slips, 0.0, 0.01, 0.01, g, "fixed")
    _, streak, _, _ = simulate_trades(day, pnl, px, slips, 0.0, 0.01, 0.01, g, "streak")
    assert streak.sum() > fixed.sum()  # 連敗後に縮めた分、損が小さい


def test_daily_cap_and_summary():
    g = make_grid([100_000], [0.1], [2], [0.02], [0.5])
    out = simulate_daily(np.array([-1e6, 100.0, 100.0]), np.array([True, True, True]), g)
    assert out[0, 0] == -2000.0
    m = summarize_days(out, g.budget)
    assert m["worst"][0] == -2000.0 and 0 <= m["win_low"][0] <= m["win"][0]


def test_ruin_and_pareto():
    rng = np.random.default_rng(1)
    d = np.column_stack([rng.normal(100, 10, 200), rng.normal(-100, 500, 200)])
    p = ruin_probability(d, np.array([1000.0, 1000.0]))
    assert p[0] == 0.0 and p[1] > 0.5
    m = summarize_days(d, np.array([1000.0, 1000.0]))
    rank, par = pareto_optimum(m)
    assert rank[0] < rank[1] and par[0] and not par[1]


def test_daily_yen_summary_keys():
    from fx_trader.integration.sizing import daily_yen_summary

    x = np.array([10.0, -5.0, 8.0, 12.0, -2.0, 9.0])
    m = daily_yen_summary(x, np.ones(6, bool), 100_000, 0.1, 2.0, 0.05, 0.25)
    assert m["total"] > 0 and m["worst"] >= -5000


def test_simulate_trades_rejects_nonfinite_inputs():
    # NaN・infの入力は、建玉の縮小率を汚して以後の取引を黙って見送るため、入口で弾く
    day = np.arange(40)
    px = np.full(40, 1e6)
    slips = np.zeros((40, len(GRID_JPY)))
    g = make_grid([1_000_000], [0.2], [1], [1.0], [1.0])
    base = np.full(40, 10.0)
    for name, bad in (
        ("pnl_bp", base.copy()),
        ("px", px.copy()),
        ("slips", slips.copy()),
    ):
        if name == "pnl_bp":
            bad[0] = np.nan
            args = (day, bad, px, slips, 0.0, 0.01, 0.01, g)
        elif name == "px":
            bad[3] = np.nan
            args = (day, base, bad, slips, 0.0, 0.01, 0.01, g)
        else:
            bad[5, 0] = np.inf
            args = (day, base, px, bad, 0.0, 0.01, 0.01, g)
        with pytest.raises(ValueError):
            simulate_trades(*args)


def test_simulate_daily_rejects_nonfinite_active_pnl():
    g = make_grid([1_000_000], [0.2], [1], [1.0], [1.0])
    x = np.full(40, 10.0)
    x[0] = np.nan
    with pytest.raises(ValueError):
        simulate_daily(x, np.ones(40, bool), g)
    x[0] = np.inf
    with pytest.raises(ValueError):
        simulate_daily(x, np.ones(40, bool), g)


def test_simulate_daily_ignores_nonfinite_inactive_pnl():
    # 稼働していない日の値は使われないので、そこだけのNaNは弾かない(従来どおり)
    g = make_grid([1_000_000], [0.2], [1], [1.0], [1.0])
    x = np.array([np.nan, 10.0, 10.0])
    out = simulate_daily(x, np.array([False, True, True]), g)
    assert np.isfinite(out[1:]).all()
