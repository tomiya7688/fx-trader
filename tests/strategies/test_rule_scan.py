import math

import numpy as np
import pytest

from fx_trader.strategies.rule_scan import (
    bonferroni_z,
    day_stats,
    spec_tstats,
    walk_forward_select,
    wilson_lower,
)


def test_bonferroni_z_grows_with_trials():
    assert bonferroni_z(1) == pytest.approx(1.96, abs=0.01)
    assert bonferroni_z(896) == pytest.approx(4.03, abs=0.02)
    with pytest.raises(ValueError):
        bonferroni_z(0)


def test_wilson_lower_is_below_rate():
    assert wilson_lower(60, 100) < 0.6
    assert math.isnan(wilson_lower(0, 0))


def test_day_stats_ignores_inactive_days():
    s = day_stats([1.0, -1.0, np.nan, 2.0, 3.0, 1.0])
    assert s["n"] == 5
    assert s["win"] == pytest.approx(0.8)
    assert s["worst"] == -1.0
    assert math.isnan(day_stats([1.0, 2.0])["mean"])


def test_spec_tstats_flips_sign_and_subtracts_cost():
    rng = np.random.default_rng(0)
    g = np.stack([rng.normal(-3, 5, 400), rng.normal(0, 5, 400)], 1)
    t, sign = spec_tstats(g, np.ones(400, bool), cost=1.0)
    assert sign[0] == -1 and t[0] > 3  # 負の平均は向きを反転して費用を引いても正
    assert t[1] < t[0]


def test_walk_forward_does_not_use_future():
    days = np.arange(400)
    period = days // 100
    rng = np.random.default_rng(1)
    g = rng.normal(0, 1, (400, 3))
    g[:300, 0] += 4  # 最初の3期間だけ仕様0が良い
    g[300:, 0] -= 4  # 最後の期間は逆。過去だけで選ぶので、最後の期間は負けるはず
    net, picks = walk_forward_select(days, g, 0.5, period, start_day=100, n_min=40)
    assert picks[:2] == [0, 0]
    assert np.isnan(net[:100]).all()
    assert np.nanmean(net[300:]) < 0  # 未来(最後の期間の逆転)は知らない
    # 最初の期間を変えても、期間2の選択は期間2より前の日だけに依存する
    g2 = g.copy()
    g2[200:, :] = rng.normal(0, 9, (200, 3))
    _, picks2 = walk_forward_select(days, g2, 0.5, period, start_day=100, n_min=40)
    assert picks2[:2] == picks[:2]


def test_walk_forward_abstains_when_nothing_positive():
    days = np.arange(200)
    g = np.full((200, 2), -5.0)
    net, picks = walk_forward_select(days, g, 1.0, days // 100, start_day=100, n_min=40)
    assert picks == [-1]
    assert np.isnan(net).all()
