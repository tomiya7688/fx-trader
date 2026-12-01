import numpy as np
import pytest

# pandasは任意の依存。ない環境ではこのテストを飛ばす
pd = pytest.importorskip("pandas")

from fx_trader.predict import extra_features as xf  # noqa: E402
from fx_trader.predict.calibration import Calibrator, ece, slope  # noqa: E402
from fx_trader.predict.metalabel import MetaLabeler  # noqa: E402
from fx_trader.predict.selection import trailing_share_mask  # noqa: E402


def _overconfident(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    true_p = rng.uniform(0.4, 0.6, n)
    up = (rng.uniform(size=n) < true_p).astype(int)
    # 予測は真の確率を3倍に広げた自信過剰
    claimed = np.clip(0.5 + 3 * (true_p - 0.5), 0.01, 0.99)
    return claimed, up


@pytest.mark.parametrize("kind", ["platt", "isotonic"])
def test_calibration_reduces_ece_and_fixes_slope(kind):
    p, up = _overconfident()
    cal = Calibrator.fit(kind, p[:10000], up[:10000])
    after = cal.apply(p[10000:])
    assert ece(after, up[10000:]) < ece(p[10000:], up[10000:])
    assert slope(p, up) < 0.6
    assert abs(slope(after, up[10000:]) - 1.0) < 0.35


def test_calibration_needs_both_classes():
    with pytest.raises(ValueError):
        Calibrator.fit("platt", np.array([0.4, 0.6]), np.array([1, 1]))


def test_metalabel_ranks_by_correctness():
    rng = np.random.default_rng(1)
    n = 30000
    quiet = rng.uniform(size=n) < 0.5
    score = rng.normal(size=n)
    # 静かな時は当たりやすく、荒い時はほぼ偶然
    hit = np.where(quiet, rng.uniform(size=n) < 0.7, rng.uniform(size=n) < 0.5)
    up = np.where(hit, score > 0, score <= 0).astype(int)
    aux = quiet.astype(float)[:, None]
    labeler = MetaLabeler.fit(score[:15000], aux[:15000], up[:15000])
    conf = labeler.confidence(score[15000:], aux[15000:])
    assert conf[quiet[15000:]].mean() > conf[~quiet[15000:]].mean() + 0.1
    resc = labeler.rescore(score[15000:], aux[15000:])
    assert np.array_equal(np.sign(resc), np.sign(score[15000:]))


def test_trailing_mask_uses_only_the_past():
    rng = np.random.default_rng(2)
    ts = np.arange(0, 60 * 86_400_000, 600_000, dtype=np.int64)
    conf = rng.uniform(size=len(ts))
    base = trailing_share_mask(conf, ts, 0.1)
    changed = conf.copy()
    changed[ts >= 40 * 86_400_000] = 5.0
    other = trailing_share_mask(changed, ts, 0.1)
    # 40日目より前の行の選択は、後の値を変えても変わらない
    early = ts < 40 * 86_400_000
    assert np.array_equal(base[early], other[early])
    assert not base[ts < 30 * 86_400_000].any() or base.any()
    assert 0.05 < base[ts >= 31 * 86_400_000].mean() < 0.2


def test_fracdiff_is_causal_and_stationary_like():
    rng = np.random.default_rng(3)
    lc = np.cumsum(rng.normal(scale=1e-3, size=3000))
    a = xf.fracdiff(lc)
    b = xf.fracdiff(np.concatenate([lc[:2000], lc[2000:] + 1.0]))
    assert np.allclose(a[:2000], b[:2000], equal_nan=True)
    assert np.isfinite(a[500:]).all()
    assert abs(np.nanmean(a[500:])) < 3


def test_range_ratio_and_vov_and_skew_are_causal():
    rng = np.random.default_rng(4)
    lc = np.cumsum(rng.normal(scale=1e-3, size=2000))
    high, low = np.exp(lc + 2e-3), np.exp(lc - 2e-3)
    r1, r2 = xf.range_ratio(high, low), xf.range_ratio(high[:1500], low[:1500])
    assert np.allclose(r1[:1500], r2, equal_nan=True)
    assert np.allclose(xf.vol_of_vol(lc)[:1500], xf.vol_of_vol(lc[:1500]), equal_nan=True)
    assert np.allclose(xf.return_skew(lc)[:1500], xf.return_skew(lc[:1500]), equal_nan=True)


def test_cross_rank_orders_symbols():
    table = pd.DataFrame({"a": [1.0, 3.0], "b": [2.0, 2.0], "c": [3.0, 1.0]})
    ranks = xf.cross_rank(table)
    assert ranks.loc[0].tolist() == [0.0, 0.5, 1.0]
    assert ranks.loc[1].tolist() == [1.0, 0.5, 0.0]
    assert xf.cross_rank(pd.DataFrame({"a": [1.0]})).iloc[0, 0] == 0.5


def test_tuned_ridge_prefers_weak_shrink_for_strong_signal():
    from fx_trader.predict.linear import fit_tuned_ridge, select_alpha, standardized_mean

    rng = np.random.default_rng(5)
    x = rng.normal(size=(6000, 8))
    z = x[:, 0] * 0.5 + rng.normal(size=6000)
    up = (z > 0).astype(int)
    assert select_alpha(x, z, up, gap=10) <= 1_000.0
    model = fit_tuned_ridge(x, z, up, gap=10)
    assert model.coef_[0] > 0.3
    both = standardized_mean([x[:, 0], 5 * x[:, 0]])
    assert np.allclose(both, x[:, 0] / x[:, 0].std())


def test_tuned_ridge_shrinks_hard_on_noise():
    from fx_trader.predict.linear import select_alpha

    rng = np.random.default_rng(6)
    x = rng.normal(size=(4000, 30))
    z = rng.normal(size=4000)
    assert select_alpha(x, z, (z > 0).astype(int), gap=5) >= 10.0


def test_trade_mask_keeps_only_high_vol_rows():
    from fx_trader.predict.selection import trade_mask, trailing_share_mask

    rng = np.random.default_rng(7)
    ts = np.arange(0, 60 * 86_400_000, 600_000, dtype=np.int64)
    conf = rng.uniform(size=len(ts))
    vol = rng.uniform(size=len(ts))
    both = trade_mask(conf, vol, ts, 0.2, 0.5)
    only = trade_mask(conf, vol, ts, 0.2, None)
    assert np.array_equal(only, trailing_share_mask(conf, ts, 0.2))
    assert both.sum() < only.sum()
    late = ts >= 35 * 86_400_000
    # 取引にした行の変動の平均は、選別しない時より高い
    assert vol[both & late].mean() > vol[only & late].mean() + 0.1


def _signed_frame(seed=0, n=6000, signal=True):
    from diagnose_data import NAMES

    from fx_trader.models import MINUTE_MS
    from fx_trader.predict.diagnose_frame import Frame

    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + 1_500_000_000_000
    matrix = rng.standard_normal((n, len(NAMES)))
    ret = rng.standard_normal(n) * 10.0
    # 裾の大きい外れ値を混ぜる(符号の回帰・ランク特徴が強い場面)
    ret[rng.uniform(size=n) < 0.01] *= 30
    if signal:
        ret = ret + 2.0 * np.sign(matrix[:, 1])
    return Frame.make(
        ts, NAMES, matrix, ret, np.full(n, 0.8), ts + 60 * MINUTE_MS, horizon_min=60, step_min=60
    )


def test_improved_methods_are_registered_and_find_signal_and_noise():
    from fx_trader.predict.diagnose_methods import IMPROVED_METHODS, default_registry, resolve_names

    assert set(IMPROVED_METHODS) <= set(default_registry().names())
    assert resolve_names(["logit_rank"]) == ["logit_rank"]
    for signal, expect in ((True, True), (False, False)):
        frame = _signed_frame(signal=signal)
        train, test = np.arange(4000), np.arange(4000, 6000)
        used, _ = default_registry().build(frame, list(IMPROVED_METHODS))
        for name, fit in used.items():
            score = fit(frame, train)(test)
            auc_like = np.mean(np.sign(score) == np.sign(frame.ret_bp[test]))
            assert (auc_like > 0.53) == expect, (name, signal, auc_like)


def test_logit_rank_uses_only_training_rows():
    from dataclasses import replace

    from fx_trader.predict.diagnose_methods import default_registry

    frame = _signed_frame(seed=2)
    train = np.arange(4000)
    changed = replace(frame, ret_bp=np.concatenate([frame.ret_bp[:4000], frame.ret_bp[4000:] * -9]))
    rows = np.arange(len(frame.ts_ms))
    for name in ("logit_rank", "ridge_sign"):
        a = default_registry().build(frame, [name])[0][name](frame, train)(rows)
        b = default_registry().build(changed, [name])[0][name](changed, train)(rows)
        assert np.array_equal(a, b)


def test_expected_value_ranks_by_probability_times_move():
    from fx_trader.predict.expected_value import ExpectedValueModel

    rng = np.random.default_rng(8)
    n = 20000
    x = rng.normal(size=(n, 4))
    # x[:,1]が大きいと値幅が大きい。向きは x[:,0] で弱く決まる
    scale = np.exp(0.8 * x[:, 1])
    up = rng.uniform(size=n) < 1 / (1 + np.exp(-0.5 * x[:, 0]))
    ret = np.where(up, 1.0, -1.0) * rng.exponential(5.0, n) * scale
    model = ExpectedValueModel.fit(x[:12000], ret[:12000])
    test = slice(12000, n)
    ev = model.score(x[test])
    prob = model.probability(x[test]) - 0.5

    def top_mean(score):
        keep = np.abs(score) >= np.quantile(np.abs(score), 0.9)
        return float((np.sign(score[keep]) * ret[test][keep]).mean())

    assert top_mean(ev) > top_mean(prob) + 1.0
    assert np.sign(ev[np.abs(prob) > 0.1]).tolist() == np.sign(prob[np.abs(prob) > 0.1]).tolist()


def test_expected_value_needs_both_directions():
    from fx_trader.predict.expected_value import ExpectedValueModel

    with pytest.raises(ValueError):
        ExpectedValueModel.fit(np.ones((10, 2)), np.ones(10))
