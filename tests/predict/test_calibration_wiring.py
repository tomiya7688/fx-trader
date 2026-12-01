# 予測の出力への、確率の較正(Platt)と値幅の共形化の結線のテスト
import numpy as np

from fx_trader.predict.calibration import Calibrator, apply_any, ece, slope
from fx_trader.predict.metrics import brier, coverage
from fx_trader.predict.models import DirectionModel, RangeModel


# 弱い順位だけがあり、確率は過信になる模型の出力を作る(予測は0.5±0.2、実際の上げ率は0.5±0.08)
def _overconfident(rng, rows):
    raw = np.clip(rng.normal(0.5, 0.2, rows), 0.02, 0.98)
    up = rng.random(rows) < 0.5 + 0.4 * (raw - 0.5)
    return raw, up.astype(int)


def test_platt_fixes_overconfidence_better_than_isotonic():
    rng = np.random.default_rng(1)
    raw_fit, up_fit = _overconfident(rng, 3000)
    raw_test, up_test = _overconfident(rng, 20000)
    platt = Calibrator.fit("platt", raw_fit, up_fit).apply(raw_test)
    # 較正の前は基準0.25より悪く、較正の後は基準を下回る(良くなる)
    assert brier(raw_test, np.where(up_test == 1, 1, -1)) > 0.25
    assert brier(platt, np.where(up_test == 1, 1, -1)) < 0.25
    assert ece(platt, up_test) < ece(raw_test, up_test)
    # 傾きが1に近づく(較正前は1よりずっと小さい)
    assert slope(raw_test, up_test) < 0.6
    assert 0.6 < slope(platt, up_test) < 1.6


def test_platt_without_skill_does_not_flip_direction():
    rng = np.random.default_rng(2)
    raw = rng.random(2000)
    up = (rng.random(2000) < 0.5).astype(int)
    # 順位が逆(負の傾き)になる当てはめを作る
    inverted = Calibrator.fit("platt", raw, (raw < 0.5).astype(int))
    assert inverted.constant is not None
    out = inverted.apply(np.array([0.1, 0.9]))
    assert out[0] == out[1]
    # 順位がほとんど無い時も、確率が上げ率の近くに集まる
    flat = Calibrator.fit("platt", raw, up).apply(raw)
    assert np.abs(flat - 0.5).max() < 0.1


def test_apply_any_accepts_old_isotonic_regression():
    from sklearn.isotonic import IsotonicRegression

    old = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit([0.2, 0.8], [0, 1])
    assert apply_any(old, np.array([0.1, 0.9])).tolist() == [0.0, 1.0]


def test_direction_model_defaults_to_platt_and_is_not_extreme():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4000, 5))
    change = x[:, 0] * 0.05 + rng.normal(size=4000)
    xc = rng.normal(size=(2000, 5))
    cc = xc[:, 0] * 0.05 + rng.normal(size=2000)
    model = DirectionModel("logistic")
    model.fit(x, np.sign(change), xc, np.sign(cc))
    assert model._calibrator.kind == "platt"
    p = model.probability_up(rng.normal(size=(2000, 5)))
    # 弱い力の模型の確率は、五分五分の近くに収まる(旧isotonicは端の値を作った)
    assert 0.35 < p.min() and p.max() < 0.65


def test_range_conformalize_moves_coverage_to_nominal():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(3000, 3))
    change = rng.standard_t(3, size=3000) * (1 + np.abs(x[:, 0]))
    model = RangeModel()
    model.fit(x, change)
    xc = rng.normal(size=(3000, 3))
    cc = rng.standard_t(3, size=3000) * (1 + np.abs(xc[:, 0]))
    xt = rng.normal(size=(6000, 3))
    ct = rng.standard_t(3, size=6000) * (1 + np.abs(xt[:, 0]))
    low, _, high = model.predict(xt)
    before = coverage(low, high, ct)
    model.conformalize(xc, cc, 0.8)
    low, mid, high = model.predict(xt)
    after = coverage(low, high, ct)
    assert abs(after - 0.8) < abs(before - 0.8)
    assert abs(after - 0.8) < 0.04
    assert (low <= mid).all() and (mid <= high).all()


def test_platt_shrinks_when_the_skill_fades_over_time():
    rng = np.random.default_rng(5)
    rows = 4000
    raw = np.clip(rng.normal(0.5, 0.2, rows), 0.02, 0.98)
    # 前半は順位に力があり、後半は力が消える(時間が進むと傾きが下がる)
    edge = np.where(np.arange(rows) < rows * 0.6, 0.6, 0.0)
    up = (rng.random(rows) < 0.5 + edge * (raw - 0.5)).astype(int)
    fitted = Calibrator.fit("platt", raw, up)
    assert fitted.shrink < 0.7
    # 縮めた確率は、縮めない確率より、五分五分に近い
    plain = Calibrator(fitted.kind, fitted._model)
    assert np.abs(fitted.apply(raw) - 0.5).mean() < np.abs(plain.apply(raw) - 0.5).mean()
    # 行が少ない時は縮めない
    assert Calibrator.fit("platt", raw[:150], up[:150]).shrink == 1.0


def test_shrink_is_about_one_for_stationary_data_and_about_half_when_skill_halves():
    rng = np.random.default_rng(6)
    rows = 6000
    raw = np.clip(rng.normal(0.5, 0.2, rows), 0.02, 0.98)
    z = 0.8 * (raw - 0.5)
    stationary = (rng.random(rows) < 0.5 + z).astype(int)
    factors = []
    for seed in range(20):
        r = np.random.default_rng(seed)
        up = (r.random(rows) < 0.5 + z).astype(int)
        factors.append(Calibrator.fit("platt", raw, up).shrink)
    assert np.mean(factors) > 0.95
    assert Calibrator.fit("platt", raw, stationary).shrink > 0.85
    # 前半の傾きが後半で半分になる
    half = np.where(np.arange(rows) < rows * 0.6, 1.0, 0.5)
    fade = []
    for seed in range(20):
        r = np.random.default_rng(100 + seed)
        up = (r.random(rows) < 0.5 + z * half).astype(int)
        fade.append(Calibrator.fit("platt", raw, up).shrink)
    assert 0.35 < np.mean(fade) < 0.75
