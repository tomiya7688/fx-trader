import numpy as np

from fx_trader.flows.carry_gates import (
    asof,
    below_mean,
    grid_gap,
    jump_top,
    shift_p,
    swap_part,
    tilt_weights,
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
