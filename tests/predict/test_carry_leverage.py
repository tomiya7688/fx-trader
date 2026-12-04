import numpy as np
import pytest

from fx_trader.predict.carry_leverage import cut_level, day_factors, prior_sigma


def test_cut_level_matches_margin_rule():
    # 倍率20、必要証拠金率4%: 維持率100%は価格が約1.04%下がった所
    assert cut_level(20.0, 0.04) == pytest.approx(-0.2 / 19.2)
    x = cut_level(10.0, 0.04)
    assert 1 + 10 * x == pytest.approx(0.04 * 10 * (1 + x))


def test_day_factors_without_cut_is_levered_return_minus_switch_cost():
    daily = np.array([0.01, -0.002, 0.0])
    held = np.array([1.0, 1.0, 0.0])
    cost = np.full(3, 0.0001)
    f, cut = day_factors(daily, held, cost, np.minimum(daily, 0), 2.0, 0.04, 0.002)
    assert not cut.any()
    assert f == pytest.approx([1 + 2 * (0.01 - 0.0001), 1 - 0.004, 1 - 0.0002])


def test_day_factors_cut_on_intraday_low_and_reentry_pays_cost():
    daily = np.array([0.001, 0.001])
    held = np.array([1.0, 1.0])
    cost = np.full(2, 0.0001)
    low = np.array([-0.08, 0.0])
    f, cut = day_factors(daily, held, cost, low, 10.0, 0.04, 0.002)
    assert list(cut) == [True, False]
    level = cut_level(10.0, 0.04)
    assert f[0] == pytest.approx(1 + 10 * (level - 0.002 - 0.0002))
    # 翌日は建て直すので片道の費用を払う
    assert f[1] == pytest.approx(1 + 10 * (0.001 - 0.0001))


def test_day_factors_use_gap_fill_when_worse_than_level():
    low = np.array([-0.2])
    f, cut = day_factors(
        np.array([0.0]), np.ones(1), np.zeros(1), low, 10.0, 0.04, 0.0, fill=np.array([-0.12])
    )
    assert cut[0]
    assert f[0] == 0.0


def test_prior_sigma_does_not_use_today_or_later():
    r = np.random.default_rng(0).normal(0, 0.01, 60)
    base = prior_sigma(r, 20)
    changed = r.copy()
    changed[40:] += 1.0
    assert np.isnan(base[:20]).all()
    assert prior_sigma(changed, 20)[:41] == pytest.approx(base[:41], nan_ok=True)
