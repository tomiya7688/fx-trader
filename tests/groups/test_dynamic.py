# 動的な群(dynamic)のテスト: 未来を使わない、群の復元、先行の役割、Hayashi-Yoshida
import numpy as np

from fx_trader.groups import dynamic as D


def _panel(seed=0, t=600):
    rng = np.random.default_rng(seed)
    f1, f2 = rng.standard_normal(t), rng.standard_normal(t)
    cols = [f1 + 0.5 * rng.standard_normal(t) for _ in range(4)] + [
        f2 + 0.5 * rng.standard_normal(t) for _ in range(4)
    ]
    return np.stack(cols, 1), f1


def test_cluster_recovers_two_blocks():
    r, _ = _panel()
    lab = D.dynamic_labels("cluster", r, window=120, every=5, n_bands=2)
    assert (lab[:100] == 0).all()
    last = lab[-1]
    assert len(set(last[:4])) == 1 and len(set(last[4:])) == 1 and last[0] != last[4]


def test_labels_do_not_use_future():
    r, f1 = _panel()
    r2 = r.copy()
    r2[400:] = 50 * np.random.default_rng(1).standard_normal(r2[400:].shape)
    for kind, side in (
        ("cluster", None),
        ("vol", None),
        ("lead", None),
        ("trend", None),
        ("beta", f1),
    ):
        a = D.dynamic_labels(kind, r, window=100, every=3, side=side)
        s2 = None if side is None else np.r_[side[:400], 9 * np.ones(len(side) - 400)]
        b = D.dynamic_labels(kind, r2, window=100, every=3, side=s2)
        # 第400行より前(第400行は第399行までの窓)は同じ
        assert (a[:401] == b[:401]).all(), kind


def test_lead_role_leader_follower():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(800)
    r = np.stack(
        [x, np.r_[0, x[:-1]] + 0.5 * rng.standard_normal(800), rng.standard_normal(800)], 1
    )
    lab = D.dynamic_labels("lead", r, window=300, every=10)
    assert lab[-1][0] == 3 and lab[-1][1] == 1  # 0が先行、1が追随


def test_beta_band_ordering():
    rng = np.random.default_rng(4)
    m = rng.standard_normal(500)
    r = np.stack([b * m + 0.2 * rng.standard_normal(500) for b in (0.2, 1.0, 2.0)], 1)
    lab = D.dynamic_labels("beta", r, window=100, every=5, side=m)
    assert list(lab[-1]) == [1, 2, 3]


def test_trend_vs_reversal_variance_ratio():
    rng = np.random.default_rng(5)
    e = rng.standard_normal(2000)
    trend = np.convolve(e, [1, 1, 1], mode="same")  # 正の自己相関
    rev = e - 0.9 * np.r_[0, e[:-1]]  # 負の自己相関
    vr = D.variance_ratio(np.stack([trend, rev], 1), q=5)
    assert vr[0] > 1.5 and vr[1] < 0.6
    assert D.hurst_agg(np.stack([trend, rev], 1))[0] > D.hurst_agg(np.stack([trend, rev], 1))[1]


def test_hayashi_yoshida_lag_peak():
    rng = np.random.default_rng(6)
    ta = np.cumsum(rng.exponential(1.0, 3000))
    pa = np.cumsum(rng.standard_normal(3000))
    # bはaの動きを2単位遅れて追う、時刻は別
    tb = np.cumsum(rng.exponential(1.3, 2500))
    pb = np.interp(tb - 2.0, ta, pa)
    c0 = D.hayashi_yoshida(ta, pa, tb, pb, lag=0.0)
    c2 = D.hayashi_yoshida(ta, pa, tb, pb, lag=-2.0)  # bの時刻を2戻すと、aと同時になる
    assert c2 > c0


def test_unknown_kind_and_missing_side():
    import pytest

    with pytest.raises(ValueError):
        D.dynamic_labels("x", np.zeros((10, 2)))
    with pytest.raises(ValueError):
        D.dynamic_labels("beta", np.zeros((10, 2)))
