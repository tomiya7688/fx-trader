"""決済日の近くの設定と暦の帰無の部品の検査(合成データ)。"""

import datetime as dt

import numpy as np
import pytest

from fx_trader.flows import settlement_null as sn

MIN = 60_000


def _bars(prices):
    return {m * MIN: p for m, p in prices.items()}


def test_trade_values_use_executable_side_and_fee():
    bid = _bars({0: 100.0, 15: 99.0, 16: 50.0})
    ask = _bars({0: 100.1, 15: 99.1, 16: 200.0})
    data = {"USD_JPY": (bid, ask)}
    # 売りは建ての分の買値で売り、返しの分の売値で買い戻す。買いは逆
    found = sn.variant_matrix(data, [0], [(0, 15, -1), (0, 15, 1)], fee_bp=0.4)
    assert found[0, 0] == pytest.approx((100.0 / 99.1 - 1) * 1e4 - 0.4)
    assert found[0, 1] == pytest.approx((99.0 / 100.1 - 1) * 1e4 - 0.4)


def test_values_do_not_depend_on_bars_after_exit():
    bid = _bars({0: 100.0, 15: 99.0, 16: 99.0})
    ask = _bars({0: 100.1, 15: 99.1, 16: 99.1})
    before = sn.variant_matrix({"a": (bid, ask)}, [0], [(0, 15, -1)], 0.4)
    bid[16 * MIN], ask[16 * MIN] = 1.0, 1000.0
    assert sn.variant_matrix({"a": (bid, ask)}, [0], [(0, 15, -1)], 0.4) == pytest.approx(before)


def test_basket_averages_pairs_with_data_and_marks_missing_days():
    one = (_bars({0: 100.0, 15: 100.0}), _bars({0: 100.0, 15: 100.0}))
    two = (_bars({0: 101.0, 15: 100.0}), _bars({0: 101.0, 15: 100.0}))
    found = sn.variant_matrix({"a": one, "b": two}, [0, 1000 * MIN], [(0, 15, -1)], 0.0)
    assert found[0, 0] == pytest.approx(50.0)
    assert np.isnan(found[1, 0])


def test_null_draws_keep_count_in_every_month():
    month = np.repeat([0, 1, 2], 20)
    picked = np.zeros(60, bool)
    picked[[0, 1, 2, 25, 40, 41]] = True
    masks = sn.calendar_masks(month, picked, draws=50, seed=1)
    assert masks.shape == (50, 60)
    for m, count in ((0, 3), (1, 1), (2, 2)):
        assert (masks[:, month == m].sum(axis=1) == count).all()
    assert len({row.tobytes() for row in masks}) > 40


def test_planted_effect_has_small_family_p_and_noise_does_not():
    rng = np.random.default_rng(5)
    month = np.repeat(np.arange(36), 20)
    picked = np.arange(month.size) % 20 < 5
    noise = rng.normal(0.0, 1.0, (month.size, 6))
    quiet = sn.calendar_test(noise, month, picked, fixed=0, draws=400, seed=2)
    assert quiet["family_p"] > 0.05
    noise[picked, 0] += 1.0
    loud = sn.calendar_test(noise, month, picked, fixed=0, draws=400, seed=2)
    assert loud["family_p"] < 0.01
    assert loud["single_p"] <= loud["family_p"]


def test_tstats_ignore_missing_values():
    x = np.array([[1.0], [np.nan], [3.0], [5.0]])
    found = sn.masked_tstats(x, np.ones((1, 4), bool))
    assert found[0, 0] == pytest.approx(3.0 / (2.0 / np.sqrt(3)))


def test_effective_trials_counts_independent_columns():
    rng = np.random.default_rng(6)
    one = rng.normal(size=(5000, 1))
    assert sn.effective_trials(np.hstack([one] * 5)) == pytest.approx(1.0, abs=0.01)
    assert sn.effective_trials(rng.normal(size=(5000, 5))) == pytest.approx(5.0, abs=0.1)


def test_shifted_days_move_by_business_days_and_drop_settlement_days():
    days = [dt.date(2026, 6, d) for d in (1, 2, 3, 4, 5, 8)]
    settle = {days[1], days[4]}
    assert sn.shifted_days(days, settle, 1) == [days[2], days[5]]
    assert sn.shifted_days(days, settle, -1) == [days[0], days[3]]
    assert sn.shifted_days(days, {days[1], days[2]}, 1) == [days[3]]
