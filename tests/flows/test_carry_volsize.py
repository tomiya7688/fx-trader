import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import carry_volsize as cv

SPEC = {"halflife": 20, "min_periods": 60, "reference_min": 250, "cap": 2.0, "lag": 2}


def sample(n=600):
    rng = np.random.default_rng(1)
    return rng.normal(0, 0.01, n) * np.where(np.arange(n) > 400, 3.0, 1.0)


def test_weight_never_uses_the_last_lag_days():
    r = sample()
    changed = r.copy()
    changed[499:] += 5.0
    # 日500の建玉は日498まで。499以降を変えても、日500までは同じ
    assert np.array_equal(cv.weights(r, SPEC)[:501], cv.weights(changed, SPEC)[:501])
    assert not np.array_equal(cv.weights(r, SPEC)[501:], cv.weights(changed, SPEC)[501:])


def test_weight_is_flat_at_first_capped_and_smaller_when_rough():
    w = cv.weights(sample(), SPEC)
    assert np.all(w[:250] == 1.0)
    assert w.min() >= 0.0 and w.max() <= 2.0
    assert w[450:].mean() < w[300:400].mean()


def test_same_risk_difference_ignores_a_constant_multiple():
    r = sample()
    assert abs(cv.same_risk_mean(r * 3.0, r)) < 1e-12
