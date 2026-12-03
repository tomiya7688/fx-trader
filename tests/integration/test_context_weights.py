"""条件つきの重み(context_weights)の検査: 未来を使わない、重みの制約、基準の性質。"""

import numpy as np

from fx_trader.integration.context_weights import (
    CtxPolicy,
    _cap_normalize,
    context_weights,
    eligible_mask,
    equal_weights,
    fixed_topk_weights,
    seq_topk_weights,
)


def _book(T=300, N=40, seed=0):
    rng = np.random.default_rng(seed)
    drift = rng.normal(0, 0.3, N)
    pnl = rng.normal(0, 1, (T, N)) + drift
    act = rng.random((T, N)) < 0.7
    return np.where(act, pnl, 0.0), act


_POL = CtxPolicy(warm_rows=200, top_m=5)


def test_weights_do_not_use_future():
    p, a = _book()
    w1, _, _ = context_weights(p, a, _POL)
    p2 = p.copy()
    p2[200:] = np.random.default_rng(9).normal(5, 9, p2[200:].shape)
    w2, _, _ = context_weights(p2, a, _POL)
    assert np.allclose(w1[:201], w2[:201])


def test_weight_limits():
    p, a = _book()
    w, _, _ = context_weights(p, a, _POL)
    assert (w >= 0).all()
    assert (w.sum(axis=1) <= 1 + 1e-9).all()
    assert (w <= _POL.cap + 1e-9).all()
    assert ((w > 0).sum(axis=1) <= _POL.top_m).all()
    assert w.sum() > 0


def test_cap_normalize():
    w = _cap_normalize(np.array([10.0, 1.0, 1.0, 0.0, 1.0]), 0.4)
    assert abs(w.sum() - 1) < 1e-9 and w.max() <= 0.4 + 1e-12 and w[3] == 0


def test_baselines():
    p, a = _book()
    el = eligible_mask(a)
    assert not el[:5].any()
    eq = equal_weights(el)
    assert np.allclose(eq.sum(axis=1)[el.any(axis=1)], 1)
    f = fixed_topk_weights(p, a, 150, 3)
    assert f[:150].sum() == 0 and abs(f[200].sum() - 1) < 1e-9
    p2 = p.copy()
    p2[150:] += 100
    assert np.array_equal(f, fixed_topk_weights(p2, a, 150, 3))
    s = seq_topk_weights(p, a, el, 3)
    p3 = p.copy()
    p3[200:] += 100
    assert np.allclose(s[:201], seq_topk_weights(p3, a, el, 3)[:201])


def test_calib_and_act_prob_do_not_use_future():
    p, a = _book()
    pol = CtxPolicy(warm_rows=200, top_m=5, calib=True, act_prob=True, gate=True)
    w1, _, _ = context_weights(p, a, pol)
    p2, a2 = p.copy(), a.copy()
    p2[200:] = np.random.default_rng(3).normal(4, 8, p2[200:].shape)
    a2[200:] = ~a2[200:]
    w2, _, _ = context_weights(p2, a2, pol)
    assert np.allclose(w1[:201], w2[:201])
    assert (w1.sum(axis=1) <= 1 + 1e-9).all() and w1.sum() > 0
