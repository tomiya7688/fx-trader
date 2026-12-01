# グループ特徴(features)のテスト: 自分を除く平均、分解、順位、先頭と遅れ、場面
import numpy as np
import pytest

pytest.importorskip("pandas")

from fx_trader.groups import features as F  # noqa: E402


def test_loo_group_mean_and_decomposition():
    r = np.array([[1.0, 3.0, 5.0, -2.0]])
    masks = F.static_masks(np.array([[1.0], [1.0], [1.0], [0.0]]), 1)
    f = F.group_features(r, masks)
    assert f["grp_ret"][0, 0] == 4.0 and f["grp_ret"][0, 2] == 2.0
    assert f["grp_resid"][0, 0] == 1.0 - 4.0
    assert np.isnan(f["grp_ret"][0, 3])
    # 群の強弱 = 群の平均(自分を除く) − 市場の平均(自分を除く)
    assert abs(f["grp_strength"][0, 0] - (4.0 - (3.0 + 5.0 - 2.0) / 3)) < 1e-12


def test_rank_and_dispersion():
    r = np.array([[1.0, 2.0, 3.0]])
    f = F.group_features(r, F.static_masks(np.ones((3, 1)), 1))
    assert list(f["grp_rank"][0]) == [0.0, 0.5, 1.0]
    assert f["grp_disp"][0, 0] == 0.5  # 自分を除く2つ(2,3)の標準偏差


def test_multi_membership_averages():
    r = np.array([[1.0, 2.0, 4.0]])
    m = np.array([[1, 0], [1, 1], [0, 1.0]])
    f = F.group_features(r, F.static_masks(m, 1))
    # 資産1は、群0(他=1)と群1(他=4)の平均 = 2.5
    assert f["grp_ret"][0, 1] == 2.5


def test_leader_gap():
    r = np.array([[2.0, 0.0, 1.0]])
    leader = np.array([[True, False, False]])
    f = F.group_features(r, F.static_masks(np.ones((3, 1)), 1), leader=leader)
    assert f["grp_lead_ret"][0, 1] == 2.0 and f["grp_lag_gap"][0, 1] == 2.0
    assert np.isnan(f["grp_lead_ret"][0, 0])  # 先頭自身は、自分以外の先頭がいない


def test_label_masks_and_columns():
    lab = np.array([[1, 1, 2], [1, 2, 2]])
    ms = F.label_masks(lab)
    assert len(ms) == 2 and ms[0].tolist() == [[True, True, False], [True, False, False]]
    f = F.group_features(np.ones((2, 3)), ms)
    x, cols = F.to_columns(f, 0, prefix="g")
    assert x.shape == (2, 5) and cols[0] == "g_grp_ret"


def test_causal_tercile_uses_past_only():
    x = np.r_[np.zeros(50), np.arange(100.0)]
    a = F.causal_tercile(x, window=40, min_periods=10)
    y = x.copy()
    y[80:] = 1e9
    b = F.causal_tercile(y, window=40, min_periods=10)
    assert (a[:81] == b[:81]).all()
    assert (a[:10] == 0).all()
