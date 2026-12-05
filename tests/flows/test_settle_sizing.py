import numpy as np
import pytest

from fx_trader.flows.settle_sizing import (
    day_group,
    group_p,
    group_t,
    lot_leverage,
    size_weights,
    vol_and_target,
)


# {
#   "責務": {"test_vol_and_target_ignore_later_values": "判断に使えない後の値を書き換えても同じ"},
#   "引数": [],
#   "戻り値": []
# }
def test_vol_and_target_ignore_later_values():
    rng = np.random.default_rng(0)
    days = np.arange(100)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))
    vol, target = vol_and_target(days, close, np.array([60]), window=10, rows=30, lag=2)
    changed = close.copy()
    changed[59:] *= 3.0
    again = vol_and_target(days, changed, np.array([60]), window=10, rows=30, lag=2)
    assert np.isclose(vol[0], again[0][0]) and np.isclose(target[0], again[1][0])
    expected = np.diff(np.log(close[48:59])).std(ddof=1)
    assert np.isclose(vol[0], expected)


# {
#   "責務": {"test_vol_and_target_median_uses_last_rows": "目安は直近の本数の中央値"},
#   "引数": [],
#   "戻り値": []
# }
def test_vol_and_target_median_uses_last_rows():
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))
    _, target = vol_and_target(np.arange(100), close, np.array([60]), window=10, rows=30, lag=2)
    change = np.diff(np.log(close))
    # 判断に使える最後の値は58番目。揺れの終わりは29本前の29番目から58番目まで
    vols = [change[end - 10 : end].std(ddof=1) for end in range(29, 59)]
    assert np.isclose(target[0], np.median(vols))


# {
#   "責務": {"test_vol_and_target_returns_nan_without_history": "行が足りない日はNaN"},
#   "引数": [],
#   "戻り値": []
# }
def test_vol_and_target_returns_nan_without_history():
    days = np.arange(20)
    vol, target = vol_and_target(days, np.linspace(1, 2, 20), np.array([5]), 10, 5, 2)
    assert np.isnan(vol[0]) and np.isnan(target[0])


# {
#   "責務": {"test_size_weights_clips_and_defaults": "上下で止め、値が無い日は1"},
#   "引数": [],
#   "戻り値": []
# }
def test_size_weights_clips_and_defaults():
    vol = np.array([1.0, 0.1, 10.0, np.nan, 0.5])
    w = size_weights(vol, np.ones(5), power=1.0, low=0.4, high=2.5)
    assert w.tolist() == [1.0, 2.5, 0.4, 1.0, 2.0]
    assert size_weights(np.array([0.8]), np.ones(1), 2.0, 0.4, 2.5)[0] == 1.5625


# {
#   "責務": {"test_lot_leverage_rounds_down_to_units": "最小の注文の単位へ切り下げる"},
#   "引数": [],
#   "戻り値": []
# }
def test_lot_leverage_rounds_down_to_units():
    out = lot_leverage(np.array([10.0, 25.0]), 100_000, np.array([150.0, 150.0]), 100)
    assert np.allclose(out, [6600 * 150 / 100_000, 16600 * 150 / 100_000])


# {
#   "責務": {"test_day_group_splits_by_day_of_month": "日にちの区切りで4組に分ける"},
#   "引数": [],
#   "戻り値": []
# }
def test_day_group_splits_by_day_of_month():
    assert day_group(np.array([4, 10, 15, 20, 25, 30, 31]), (13, 23, 27)).tolist() == [
        0,
        0,
        1,
        1,
        2,
        3,
        3,
    ]


# {
#   "責務": {"test_group_p_finds_planted_group": "仕込んだ組の差は小さい確率、無ければ大きい"},
#   "引数": [],
#   "戻り値": []
# }
def test_group_p_finds_planted_group():
    rng = np.random.default_rng(2)
    group = rng.integers(0, 4, 400)
    x = rng.normal(0, 1, 400)
    assert group_p(x, group, 500, 1) > 0.05
    assert group_p(x + (group == 2), group, 500, 1) < 0.01


# {
#   "責務": {"test_group_t_rejects_too_small_group": "検定にならない組は誤りにする"},
#   "引数": [],
#   "戻り値": []
# }
def test_group_t_rejects_too_small_group():
    x = np.arange(6.0)
    with pytest.raises(ValueError):
        group_t(x, np.zeros(6, dtype=int))
    with pytest.raises(ValueError):
        group_p(x, np.array([0, 0, 0, 0, 0, 1]), 10, 1)
