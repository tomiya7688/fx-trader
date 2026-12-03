"""forward_path(保有中の経路)のテスト。"""

import numpy as np

from fx_trader.discovery import forward3 as f3


def test_path_end_matches_forward_return_and_ignores_future():
    rng = np.random.default_rng(0)
    filled = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 200)))
    idx = np.array([10, 40, 150])
    path = f3.forward_path(filled, idx, hold=12, delay=1)
    ret = f3.forward_return(filled, idx, hold=12, delay=1)
    assert np.allclose(path[:, -1], ret, equal_nan=True)
    f2 = filled.copy()
    f2[100:] *= 2  # 保有の終わりより後を書き換える
    assert np.allclose(f3.forward_path(f2, idx[:2], 12, 1), path[:2])


def test_path_is_nan_when_hold_exceeds_data():
    filled = np.linspace(100, 101, 20)
    path = f3.forward_path(filled, np.array([15]), hold=12, delay=1)
    assert np.isnan(path).all()


def test_strengths_zero_without_signal_and_nonnegative():
    rng = np.random.default_rng(1)
    n = 800
    feat = {
        "lvol24": rng.normal(0, 1, n),
        "rg12": rng.normal(0, 1, n),
        "std96": np.abs(rng.normal(1, 0.3, n)),
        "up96": np.abs(rng.normal(5, 2, n)),
    }
    out = f3.strengths(feat, rng.normal(0, 1, n))
    for v in out.values():
        assert (v >= 0).all()
        assert np.isfinite(v).all()
    feat2 = {k: v.copy() for k, v in feat.items()}
    feat2["lvol24"][600:] += 100  # 後の行を書き換えても前の強さは変わらない
    assert np.allclose(out["disc_spike60"][:600], f3.strengths(feat2)["disc_spike60"][:600])
