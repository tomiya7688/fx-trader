"""局面別の配分が、未来を使わず、仕込んだ得意不得意を使えることの検査。"""

import numpy as np

from fx_trader.integration import regime_alloc as ra


# {
#   "責務": {"_data": "乱数の損益と局面を作る"},
#   "引数": {"n": "日数", "k": "流れの数", "seed": "乱数の種"},
#   "戻り値": {"m": "日×流れの損益(欠けは非数)", "label": "日ごとの局面(0は不明)"}
# }
def _data(n=700, k=4, seed=1):
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0, 10.0, (n, k))
    m[rng.random((n, k)) < 0.1] = np.nan
    return m, rng.integers(0, 4, n)


def test_group_stats_match_naive_and_exclude_today():
    m, label = _data(n=120)
    total, count = ra.group_stats(m, label, window=50)
    for t in (0, 1, 60, 119):
        past = np.arange(max(0, t - 50), t)
        rows = past[label[past] == label[t]]
        part = m[rows]
        assert np.allclose(total[t], np.nansum(part, axis=0))
        assert np.array_equal(count[t], np.isfinite(part).sum(axis=0))


def test_no_lookahead():
    m, label = _data()
    cut = 500
    other, other_label = m.copy(), label.copy()
    other[cut:] = -other[cut:] + 100.0
    other_label[cut + 1 :] = (other_label[cut + 1 :] + 1) % 4
    for kind in ra.VARIANTS:
        a = ra.weights(kind, m, label)
        b = ra.weights(kind, other, other_label)
        assert np.allclose(a[0][: cut + 1], b[0][: cut + 1]), kind
        assert np.allclose(a[1][: cut + 1], b[1][: cut + 1]), kind


def test_planted_regime_is_used_only_with_true_labels():
    rng = np.random.default_rng(3)
    n = 1200
    label = np.repeat(rng.integers(1, 3, n // 5), 5)
    m = rng.normal(0.0, 5.0, (n, 6))
    m[:, 0] += np.where(label == 1, 6.0, -6.0)
    m[:, 1] += np.where(label == 2, 6.0, -6.0)
    fu = ra.portfolio(m, *ra.weights("Fu", m, label))
    v1 = ra.portfolio(m, *ra.weights("V1", m, label))
    fake = rng.permutation(label)
    v1_fake = ra.portfolio(m, *ra.weights("V1", m, fake))
    lo = 600
    assert ra.sharpe(v1[lo:]) > ra.sharpe(fu[lo:]) + 0.2
    assert ra.sharpe(v1[lo:]) > ra.sharpe(v1_fake[lo:]) + 0.2


def test_unknown_regime_falls_back_to_fu():
    m, _ = _data()
    label = np.zeros(len(m), dtype=int)
    fu = ra.portfolio(m, *ra.weights("Fu", m, label))
    for kind in ra.VARIANTS:
        assert np.allclose(ra.portfolio(m, *ra.weights(kind, m, label)), fu), kind


def test_skip_variant_leaves_cash():
    m = np.full((400, 2), 1.0)
    m[:, 1] = np.where(np.arange(400) % 2 == 0, -1.0, 3.0)
    label = np.where(np.arange(400) % 2 == 0, 1, 2)
    w, denom = ra.weights("V3", m, label)
    # 流れ2は局面1で負なので重み0。分母は Fu のままで、半分は現金になる
    assert w[398, 1] == 0.0
    assert np.isclose(denom[398], 2.0)
    assert np.isclose(ra.portfolio(m, w, denom)[398], 0.5)


def test_flat_day_is_zero():
    m = np.full((100, 2), -1.0)
    out = ra.portfolio(m, *ra.weights("Fu", m, np.ones(100, dtype=int)))
    assert np.array_equal(out, np.zeros(100))


def test_null_shifts_never_reproduce_weekdays():
    shifts = ra.null_shifts(1594, 500, seed=0)
    assert len(shifts) == 500
    assert shifts.min() >= 60 and shifts.max() <= 1594 - 60
    assert np.all(shifts % 7 != 0)
    assert np.all((1594 - shifts) % 7 != 0)


def test_tercile_labels_use_only_past_values():
    days = np.arange(400)
    value = np.random.default_rng(5).normal(size=400)
    a = ra.tercile_labels(value, history=250, min_days=60)
    changed = value.copy()
    changed[300:] += 100.0
    b = ra.tercile_labels(changed, history=250, min_days=60)
    assert np.array_equal(a[:301], b[:301])
    assert np.all(a[:60] == 0) and set(a[61:]) <= {1, 2, 3}
    assert len(days) == len(a)


def test_weekend_labels():
    # 1970-01-03(日番号2)は土曜、日番号4は月曜
    assert list(ra.weekend_labels(np.array([1, 2, 3, 4]))) == [1, 2, 2, 1]


def test_adjusted_p_uses_max_over_variants():
    observed = np.array([0.5, 0.0])
    null = np.array([[0.1, 0.6], [0.1, 0.2], [0.4, 0.3]])
    raw, adj = ra.p_values(observed, null)
    assert np.allclose(raw, [1 / 4, 1.0])
    assert np.allclose(adj, [2 / 4, 1.0])


def test_skip_variant_min_days_sets_when_a_stream_is_dropped():
    m, label = _data()
    base = ra.weights("Fu", m, label)
    never = ra.weights("V3", m, label, min_days=10**6)
    assert np.array_equal(never[0], base[0])
    assert np.array_equal(ra.weights("V3", m, label)[0], ra.weights("V3", m, label, min_days=30)[0])
    few = ra.weights("V3", m, label, min_days=5)[0]
    assert (few > 0).sum() <= (ra.weights("V3", m, label, min_days=60)[0] > 0).sum()
