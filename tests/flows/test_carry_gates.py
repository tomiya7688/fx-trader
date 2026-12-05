import numpy as np
import pytest

from fx_trader.flows.carry_gates import (
    after_strong,
    asof,
    below_mean,
    granted_yen,
    grid_gap,
    jump_top,
    pnl_parts,
    recent_masks,
    shift_p,
    swap_part,
    tilt_weights,
    window_rank,
)


# {
#   "責務": {"test_below_mean_uses_only_lagged_values": "新しい値を書き換えても判定が変わらない"},
#   "引数": [],
#   "戻り値": []
# }
def test_below_mean_uses_only_lagged_values():
    x = np.r_[np.arange(10.0, 0.0, -1.0), np.arange(10.0)]
    a = below_mean(x, 5, 2)
    y = x.copy()
    y[11:] = 1000.0
    assert (below_mean(y, 5, 2)[:13] == a[:13]).all()
    assert not a[:6].any()  # 値が足りない日は False
    assert a[6:12].all()  # 下げ続ける間は True


# {
#   "責務": {"test_jump_top_flags_large_rise_after_lag": "大きい上げは、遅れの日数の後に印が付く"},
#   "引数": [],
#   "戻り値": []
# }
def test_jump_top_flags_large_rise_after_lag():
    x = np.zeros(40)
    x[30:] = 10.0
    flag = jump_top(x + np.arange(40) * 0.0, change=1, window=20, quantile=0.8, lag=2)
    assert flag[32]
    changed = x.copy()
    changed[31:] = -99.0
    assert (jump_top(changed, 1, 20, 0.8, 2)[:33] == flag[:33]).all()


# {
#   "責務": {"test_asof_takes_last_value_at_or_before": "以前の最後の値を返し、無ければNaN"},
#   "引数": [],
#   "戻り値": []
# }
def test_asof_takes_last_value_at_or_before():
    out = asof(np.array([3, 5]), np.array([1.0, 2.0]), np.array([2, 3, 4, 9]))
    assert np.isnan(out[0]) and out[1:].tolist() == [1.0, 1.0, 2.0]


# {
#   "責務": {"test_shift_p_detects_aligned_flag": "損の日に合う印は小さい確率、定数は1"},
#   "引数": [],
#   "戻り値": []
# }
def test_shift_p_detects_aligned_flag():
    rng = np.random.default_rng(0)
    off = rng.random(1000) < 0.1
    pnl = np.where(off, -1.0, 0.1)
    gain = lambda flag: float(-(pnl * flag).sum())  # noqa: E731
    assert shift_p(off, gain, 250) < 0.01
    assert shift_p(np.ones(1000, dtype=bool), gain, 250) == 1.0


# {
#   "責務": {"test_tilt_weights_keeps_average_size": "平均の大きさは1、印の日は指定の比になる"},
#   "引数": [],
#   "戻り値": []
# }
def test_tilt_weights_keeps_average_size():
    flag = np.array([True, False, False, True, False, False])
    event = np.array([True, True, True, False, True, False])
    w = tilt_weights(flag, event, ratio=3.0)
    assert np.isclose(w[event].mean(), 1.0)
    assert np.isclose(w[0] / w[1], 3.0)
    assert np.isclose(tilt_weights(flag, np.zeros(6, dtype=bool), 3.0), 1.0).all()


# {
#   "責務": {"test_swap_part_uses_previous_rate_and_gap": "前の行の金利差と暦日の間隔で作る"},
#   "引数": [],
#   "戻り値": []
# }
def test_swap_part_uses_previous_rate_and_gap():
    day = np.array([0, 1, 4])
    out = swap_part(day, np.array([0.1, 0.2, 9.0]), 0.0365)
    assert out[0] == 0.0
    assert np.isclose(out[1], (0.1 - 0.0365) / 365)
    assert np.isclose(out[2], (0.2 - 0.0365) * 3 / 365)


# {
#   "責務": {"test_grid_gap_separates_exact_ratios": "刻みに乗る比は小さく、ずれた比は大きい"},
#   "引数": [],
#   "戻り値": []
# }
def test_grid_gap_separates_exact_ratios():
    rng = np.random.default_rng(1)
    level = np.round(12.3456 * np.cumprod(1 + rng.normal(0, 0.005, 14)), 4)
    ratio = level / 12.3456
    start = np.arange(100000, 150001) / 1e4
    assert grid_gap(ratio, start, 1e-4) < 1e-6
    wrong = ratio * (1 + 5e-5 * np.arange(1, 15))
    assert grid_gap(wrong, start, 1e-4) > 0.05


# {
#   "責務": {"test_pnl_parts_splits_gross_and_cost": "持ち越し、値動き、費用に分ける"},
#   "引数": [],
#   "戻り値": []
# }
def test_pnl_parts_splits_gross_and_cost():
    held = np.array([1.0, 1.0, 0.0, 1.0])
    daily = np.array([0.01, -0.02, 0.05, 0.03])
    swap = np.array([0.001, 0.002, 0.003, 0.004])
    net = held * daily - np.array([0.001, 0.0, 0.001, 0.001])
    out = pnl_parts(held, daily, swap, net, np.array([False, True, True, True]))
    assert np.isclose(out["費用の前"], 0.01)
    assert np.isclose(out["持ち越し"], 0.006)
    assert np.isclose(out["値動き"], 0.004)
    assert np.isclose(out["費用"], -0.002)
    assert np.isclose(out["差し引き"], 0.008)
    assert np.isclose(out["持つ日の割合"], 2 / 3)


# {
#   "責務": {"test_recent_masks_count_calendar_days": "最後の日から暦日で数える"},
#   "引数": [],
#   "戻り値": []
# }
def test_recent_masks_count_calendar_days():
    day = np.array([0, 5, 9, 10, 12])
    masks = recent_masks(day, (3, 8))
    assert masks["recent3"].tolist() == [False, False, False, True, True]
    assert masks["recent8"].tolist() == [False, True, True, True, True]


# {
#   "責務": {"test_granted_yen_uses_price_of_each_grant": "付与の円は、その日の数量に比例"},
#   "引数": [],
#   "戻り値": []
# }
def test_granted_yen_uses_price_of_each_grant():
    got = granted_yen(np.array([12.0, 36.0]), np.array([8.0, 10.0]), 100_000)
    assert np.isclose(got, 12 / 10_000 * 12_500 + 36 / 10_000 * 10_000)
    with pytest.raises(ValueError):
        granted_yen(np.array([1.0]), np.array([np.nan]), 100_000)


# {
#   "責務": {"test_window_rank_places_latest_window": "最後の窓を、全部の満の窓の中に置く"},
#   "引数": [],
#   "戻り値": []
# }
def test_window_rank_places_latest_window():
    day = np.array([0, 1, 2, 4, 5])
    x = np.array([5.0, -1.0, -2.0, 4.0, 1.0])
    # 長さ2の満の窓は終わりが日1から5。合計は 4, -3, -2, 4, 5
    out = window_rank(day, x, 2)
    assert out == {
        "最後の合計": 5.0,
        "窓の数": 5,
        "下回る割合": 0.8,
        "負の割合": 0.4,
        "重ならない窓の数": 3,
    }
    with pytest.raises(ValueError):
        window_rank(day, x, 7)


# {
#   "責務": {"test_after_strong_looks_at_following_window": "同じ以上に強い窓の次の窓を集める"},
#   "引数": [],
#   "戻り値": []
# }
def test_after_strong_looks_at_following_window():
    day = np.arange(10)
    x = np.array([3.0, 3.0, -1.0, -1.0, 0.0, 0.0, 4.0, 4.0, 2.0, 2.0])
    # 終わりが日1から9の合計は 6,2,-2,-1,0,4,8,6,4。4以上なのは日1、6、7
    # 日6と7の次の窓は直近の窓(日8と9)と日が重なるので数えない
    out = after_strong(day, x, 2)
    assert out == {"回数": 1, "次の窓の平均": -2.0, "次の窓が負の割合": 1.0, "別々のまとまり": 1}
    two = np.array([3.0, 3.0, -1.0, -1.0, 3.0, 3.0, -2.0, -2.0, 0.0, 0.0, 2.0, 2.0])
    out = after_strong(np.arange(12), two, 2)
    # 開始が0と4の窓が直近(4)以上で、次の窓は -2 と -4
    assert out == {"回数": 2, "次の窓の平均": -3.0, "次の窓が負の割合": 1.0, "別々のまとまり": 2}
    assert after_strong(day, np.r_[np.zeros(9), 9.0], 2)["回数"] == 0
