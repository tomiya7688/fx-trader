"""各時点で過去だけから計算する時系列の特徴のテスト。"""

import numpy as np
import pytest

from fx_trader.discovery.series_features import (
    climatology,
    context_tree_probability,
    cusum,
    efficiency,
    feature_bank,
    group_features,
    haar_details,
    intrabar,
    kalman_trend,
    permutation_entropy,
    rls_forecast,
    shock_intensity,
    variance_ratio,
)


def walk(n, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    spread = np.abs(rng.normal(0, 0.001, n))
    return close, close * (1 + spread), close * (1 - spread), np.arange(n) % 168


def test_no_feature_uses_later_bars():
    n, cut = 2600, 2000
    close, high, low, slot = walk(n)
    changed = [v.copy() for v in (close, high, low)]
    factor = np.exp(np.cumsum(np.random.default_rng(9).normal(0, 0.02, n - cut)))
    for values in changed:
        values[cut:] *= factor
    first = feature_bank(close, high, low, slot)
    second = feature_bank(*changed, slot)
    assert first.keys() == second.keys() and len(first) >= 40
    for name in first:
        assert first[name].shape == (n,), name
        assert np.allclose(first[name][:cut], second[name][:cut], equal_nan=True), name
        assert np.isfinite(first[name][1500:cut]).any(), name
        assert not np.isinf(first[name]).any(), name


def test_flat_prices_give_no_infinite_values():
    flat = np.full(1500, 100.0)
    for name, values in feature_bank(flat, flat, flat, np.arange(1500) % 168).items():
        assert not np.isinf(values).any(), name


def test_permutation_entropy_separates_order_from_noise():
    assert permutation_entropy(np.arange(200.0), 100)[-1] == pytest.approx(0.0)
    noise = np.random.default_rng(0).normal(size=2000)
    assert permutation_entropy(noise, 1000)[-1] > 0.97


def test_context_tree_learns_a_repeating_pattern():
    pattern = np.tile([1.0, 1.0, -1.0], 300)
    p = context_tree_probability(pattern, depth=4)
    # 次の向き: +,+の後は-、それ以外は+
    assert p[-1] < 0.05 or p[-1] > 0.95
    truth = np.roll(pattern, -1) > 0
    assert np.mean((p[-200:-1] > 0.5) == truth[-200:-1]) == 1.0


def test_variance_ratio_is_high_for_trending_returns():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=3000)
    trending = np.convolve(noise, np.ones(6) / 6, mode="same")
    assert variance_ratio(noise, 6, 2000)[-1] == pytest.approx(1.0, abs=0.25)
    assert variance_ratio(trending, 6, 2000)[-1] > 2.5


def test_haar_details_of_a_straight_line():
    logp = 0.001 * np.arange(100.0)
    details = haar_details(logp, np.ones(100), levels=3)
    # 幅hの2つの平均の差は0.001*h。sqrt(h)でそろえる
    for level, values in details.items():
        h = 2 ** (level - 1)
        assert values[-1] == pytest.approx(0.001 * h / np.sqrt(h))
        assert np.isnan(values[2 * h - 2])


def test_kalman_slope_follows_a_trend():
    logp = 0.002 * np.arange(600.0)
    slope, surprise = kalman_trend(logp, np.full(600, 0.002), ratio=0.01)
    assert slope[-1] == pytest.approx(1.0, rel=0.05)
    assert abs(surprise[-1]) < 0.1


def test_rls_learns_an_autoregression():
    rng = np.random.default_rng(0)
    z = np.zeros(4000)
    for i in range(1, 4000):
        z[i] = 0.8 * z[i - 1] + rng.normal(0, 0.3)
    forecast = rls_forecast(z, order=3, forget=0.999)
    assert np.corrcoef(forecast[2000:], 0.8 * z[2000:])[0, 1] > 0.98


def test_shock_intensity_decays_after_a_shock():
    z = np.zeros(20)
    z[5], z[10] = 3.0, -3.0
    total, imbalance, since = shock_intensity(z, half_life=5, threshold=2.0)
    assert total[4] == 0 and total[5] == pytest.approx(1.0)
    assert total[10] == pytest.approx(1.0 + 0.5)
    assert imbalance[5] == pytest.approx(1.0) and imbalance[10] < 0
    assert since[12] == pytest.approx(np.log1p(2))


def test_cusum_raises_on_a_shift_of_the_mean():
    z = np.concatenate((np.zeros(50), np.full(10, 2.0)))
    up, down, side = cusum(z, drift=0.5, limit=5.0)
    assert up[49] == 0 and down[-1] == 0
    assert side[52] == 0 and side[53] == 1


def test_efficiency_of_a_straight_path_is_one():
    assert efficiency(np.arange(50.0), 10)[-1] == pytest.approx(1.0)
    zigzag = np.tile([0.0, 1.0], 25)
    assert abs(efficiency(zigzag, 10)[-1]) < 0.11


def test_climatology_uses_the_past_of_the_next_slot():
    slot = np.arange(168 * 30) % 168
    z = np.where(slot == 5, 1.0, 0.0)
    mean, size = climatology(z, slot, shrink=0.0)
    row = 168 * 29 + 4
    assert mean[row] == pytest.approx(1.0) and size[row] == pytest.approx(1.0 / (1 / 168), rel=0.2)
    assert mean[row + 1] == pytest.approx(0.0)


def test_intrabar_describes_the_path_inside_a_bar():
    minute = np.concatenate(
        (100 + 0.1 * np.arange(60), np.r_[np.full(30, 106.0), np.full(30, 108.0)])
    )
    out = intrabar(minute, np.array([0, 60]))
    assert out["eff"][0] == pytest.approx(1.0)
    assert out["jump"][1] > 0.9 and out["jump"][0] < 0.1


def test_group_features_of_identical_series():
    z = np.tile(np.random.default_rng(0).normal(size=600), (3, 1))
    sync, apart = group_features(z, window=200, span=24)
    assert sync[-1] == pytest.approx(1.0)
    assert np.allclose(apart[:, 24:], 0.0)
