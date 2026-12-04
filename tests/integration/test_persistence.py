from types import SimpleNamespace

import numpy as np

from fx_trader.integration.persistence import (
    CRITERIA,
    drop_broken_streams,
    rank_persistence,
    shift_within_span,
)


def _noise(t=400, n=60, seed=1):
    rng = np.random.default_rng(seed)
    pnl = rng.normal(0.0, 10.0, (t, n))
    return pnl, np.ones((t, n), dtype=bool), np.ones((t, n), dtype=bool)


def test_planted_stream_is_picked_and_earns_excess():
    pnl, active, alive = _noise()
    pnl[:, 7] += 20.0
    found = rank_persistence(pnl, active, alive, lookback=30, ks=(1,), min_active=10)
    for name in CRITERIA:
        cell = found[(name, 1)]
        assert np.nanmean(cell["z_excess"]) > 1.0
        assert np.nanmean(cell["bp_excess"]) > 10.0


def test_noise_has_no_large_excess():
    pnl, active, alive = _noise(t=1500)
    found = rank_persistence(pnl, active, alive, lookback=30, ks=(10,), min_active=10)
    assert abs(np.nanmean(found[("mean", 10)]["z_excess"])) < 0.05


def test_future_rows_do_not_change_past_output():
    pnl, active, alive = _noise()
    first = rank_persistence(pnl, active, alive, lookback=30, ks=(10,), min_active=10)
    changed = pnl.copy()
    changed[300:] *= -3.0
    second = rank_persistence(changed, active, alive, lookback=30, ks=(10,), min_active=10)
    np.testing.assert_allclose(
        first[("t", 10)]["z_excess"][:300], second[("t", 10)]["z_excess"][:300]
    )


def test_days_before_lookback_and_with_few_candidates_are_nan():
    pnl, active, alive = _noise()
    alive[100:110] = False
    found = rank_persistence(pnl, active, alive, lookback=30, ks=(10,), min_active=10)
    z = found[("mean", 10)]["z_excess"]
    assert np.isnan(z[:30]).all()
    assert np.isnan(z[100:110]).all()


def test_shift_keeps_each_stream_values_inside_its_span():
    pnl, active, alive = _noise(t=50, n=3)
    alive[:10, 1] = False
    pnl[:10, 1] = 0.0
    active[:10, 1] = False
    moved, moved_active = shift_within_span(pnl, active, alive, np.random.default_rng(3))
    for j in range(3):
        np.testing.assert_allclose(np.sort(moved[:, j]), np.sort(pnl[:, j]))
    assert (moved[:10, 1] == 0.0).all()
    assert not moved_active[:10, 1].any()
    assert not np.array_equal(moved, pnl)


def test_gap_removes_persistence_made_by_overlapping_pnl():
    rng = np.random.default_rng(5)
    raw = rng.normal(0.0, 10.0, (1503, 60))
    # 3日にまたがる損益を模した列(隣の日が同じ値を共有する)
    pnl = raw[:-3] + raw[1:-2] + raw[2:-1]
    ones = np.ones(pnl.shape, dtype=bool)
    near = rank_persistence(pnl, ones, ones, lookback=5, ks=(10,), min_active=3)
    far = rank_persistence(pnl, ones, ones, lookback=5, ks=(10,), min_active=3, gap=3)
    assert np.nanmean(near[("mean", 10)]["z_excess"]) > 0.2
    assert abs(np.nanmean(far[("mean", 10)]["z_excess"])) < 0.05
    assert np.isnan(far[("mean", 10)]["z_excess"][:8]).all()


def test_streams_of_broken_instruments_are_dropped_by_name():
    names = ["lit:trend:1306.T", "lit:trend:1306.T_vt", "lit:trend:7203.T"]
    streams = [SimpleNamespace(name=n) for n in names]
    kept = drop_broken_streams(streams, ("1306.T",))
    assert [s.name for s in kept] == ["lit:trend:7203.T"]
    # 今は直したので、既定では何も外さない
    assert drop_broken_streams(streams) == streams
