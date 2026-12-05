"""生成の処理がない流れの建玉を、価格の値動きから逆に読む処理の検査。"""

import numpy as np

from fx_trader.integration.stream_reverse import (
    closest_gap,
    decode_signs,
    decode_with_holidays,
    sunday_rows_by_us_dst,
)


# {
#   "責務": {"_made": "向きと値動きから、乗り換えの費用を引いた等配分の流れを作る"},
#   "引数": {"seed": "乱数の種"},
#   "戻り値": {"returns": "日×銘柄の値動き(bp)", "pos": "向き", "pnl": "流れ(bp)"}
# }
def _made(seed: int):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 100, (300, 4))
    pos = rng.choice((-1, 1), (300, 4))
    flips = np.r_[0, (np.diff(pos, axis=0) != 0).sum(axis=1)]
    pnl = (pos * returns).mean(axis=1) - flips * 2.0 / 4
    return returns, pos, pnl


# {
#   "責務": {"test_decode_recovers_signs_and_costs": "仕込んだ向きと費用を、全部の日で取り戻す"},
#   "引数": [],
#   "戻り値": []
# }
def test_decode_recovers_signs_and_costs():
    returns, pos, pnl = _made(1)
    got = decode_signs(pnl, returns, cost_step=0.5, tol=1e-6)
    assert got.matched.all()
    assert (got.signs == pos).all()
    assert np.allclose(got.cost[1:], (np.diff(pos, axis=0) != 0).sum(axis=1) * 0.5)


# {
#   "責務": {"test_decode_rejects_unrelated_values": "関係のない値動きでは、合う日がほぼ無い"},
#   "引数": [],
#   "戻り値": []
# }
def test_decode_rejects_unrelated_values():
    returns, _, pnl = _made(2)
    other = np.random.default_rng(3).normal(0, 100, returns.shape)
    assert decode_signs(pnl, other, cost_step=0.5, tol=0.002).matched.mean() < 0.02


# {
#   "責務": {"test_decode_marks_missing_returns_unmatched":
#     "値動きが欠ける日は、合わない扱いにする"},
#   "引数": [],
#   "戻り値": []
# }
def test_decode_marks_missing_returns_unmatched():
    returns, _, pnl = _made(4)
    returns[5, 2] = np.nan
    got = decode_signs(pnl, returns, cost_step=0.5, tol=1e-6)
    assert not got.matched[5] and got.matched[6]
    assert (got.signs[5] == 0).all()


# {
#   "責務": {"test_holiday_days_use_open_markets_and_keep_positions":
#     "休みの銘柄がある日は、開いている銘柄で読み、休みの銘柄の向きは引き継ぐ"},
#   "引数": [],
#   "戻り値": []
# }
def test_holiday_days_use_open_markets_and_keep_positions():
    returns, pos, _ = _made(5)
    returns[7, 1] = np.nan
    pos[7, 1] = pos[6, 1]
    flips = np.r_[0, (np.diff(pos, axis=0) != 0).sum(axis=1)]
    count = np.isfinite(returns).sum(axis=1)
    pnl = np.nansum(pos * returns, axis=1) / count - flips * 2.0 / count
    got = decode_with_holidays(pnl, returns, count, flip_cost=2.0, tol=1e-6)
    assert got.matched.all()
    assert (got.signs == pos).all()


# {
#   "責務": {"test_closest_gap_is_zero_only_for_the_right_markets":
#     "作った組の中で一番近い値は、正しい値動きなら0、関係のない値動きなら0にならない"},
#   "引数": [],
#   "戻り値": []
# }
def test_closest_gap_is_zero_only_for_the_right_markets():
    rng = np.random.default_rng(6)
    returns = rng.normal(0, 100, (200, 5))
    pnl = (returns[:, 0] - returns[:, 2] + returns[:, 4]) / 3
    assert np.allclose(closest_gap(pnl, returns, 3), 0)
    assert np.median(closest_gap(pnl, rng.normal(0, 100, returns.shape), 3)) > 0.05
    returns[3, 1] = np.nan
    assert np.isnan(closest_gap(pnl, returns, 3)[3])


# {
#   "責務": {"test_sunday_rows_are_counted_by_us_daylight_saving":
#     "流れの日曜の行が、米国の夏時間の日曜と標準時間の日曜に分けて数えられる検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_sunday_rows_are_counted_by_us_daylight_saving():
    # 日曜は2024-03-03から11-03までの36回。03-10から10-27の34回が米国の夏時間
    dates = ("2024-03-03", "2024-03-04", "2024-03-10", "2024-11-04")
    days = np.array([np.datetime64(d, "D").astype(int) for d in dates])
    assert sunday_rows_by_us_dst(days) == {
        "daylight": {"sundays": 34, "with_row": 1},
        "standard": {"sundays": 2, "with_row": 1},
    }
