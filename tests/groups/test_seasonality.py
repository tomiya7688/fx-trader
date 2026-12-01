# 季節性(seasonality)のテスト: 祝日、サマータイム、季節の窓、過去の同じ季節の平均が未来を使わない
import datetime as dt

import numpy as np

from fx_trader.groups import seasonality as S


def _d(y, m, d):
    return S._ord(dt.date(y, m, d))


def test_easter_and_thanksgiving():
    assert S.easter(2024) == dt.date(2024, 3, 31)
    assert S.easter(2025) == dt.date(2025, 4, 20)
    a, _, _ = S.holiday_features(np.array([_d(2024, 11, 28), _d(2024, 11, 27)]), "us")
    assert a.tolist() == [1.0, 0.0]


def test_golden_week_and_distance():
    days = np.array([_d(2024, 5, 3), _d(2024, 4, 20)])
    a, to_next, _ = S.holiday_features(days, "jp")
    assert a[0] == 1.0 and a[1] == 0.0 and to_next[1] == 9.0


def test_cny_in_cn_calendar():
    a, _, _ = S.holiday_features(np.array([_d(2025, 1, 29), _d(2025, 2, 10)]), "cn")
    assert a.tolist() == [1.0, 0.0]


def test_dst_rules():
    days = np.array(
        [_d(2024, 3, 9), _d(2024, 3, 11), _d(2024, 11, 4), _d(2024, 3, 30), _d(2024, 7, 1)]
    )
    assert S.dst_flag(days, "us").tolist() == [0, 1, 0, 1, 1]
    assert S.dst_flag(days, "eu").tolist() == [0, 0, 0, 0, 1]
    assert S.dst_flag(days, "none").sum() == 0
    assert S.dst_flag(np.array([_d(2024, 1, 15), _d(2024, 7, 1)]), "au").tolist() == [1, 0]


def test_season_flags_wrap_year():
    f = S.season_flag(np.array([_d(2024, 12, 15), _d(2025, 2, 1), _d(2025, 7, 1)]), "heating")
    assert f.tolist() == [1, 1, 0]
    assert S.season_flag(np.array([_d(2025, 1, 20)]), "cny")[0] == 1


def test_seasonal_baseline_no_future_and_lag():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(500)
    key = np.arange(500) % 5
    m, s, n = S.seasonal_baseline(y, key, lag=4, min_n=3)
    y2 = y.copy()
    y2[300:] = 99
    m2, _, _ = S.seasonal_baseline(y2, key, lag=4, min_n=3)
    assert np.array_equal(np.nan_to_num(m[:304]), np.nan_to_num(m2[:304]))  # 300+lag までは同じ
    assert (m2[310:] > 1).any()
    # 手計算: t=100 は、同じ key で t-4=96 以前の値
    idx = [i for i in range(0, 97) if key[i] == key[100]]
    assert abs(m[100] - y[idx].mean()) < 1e-9 and n[100] == len(idx)


def test_season_features_shapes():
    ts = (np.arange(24 * 400) * 3600_000 + _d(2024, 1, 1) * 86400_000).astype(np.int64)
    ret = np.random.default_rng(1).standard_normal(len(ts)) * 1e-3
    f = S.season_features(ts, ret, calendar="jp", dst="us", seasons=["heating", "cny"], lag=4)
    assert all(len(v) == len(ts) for v in f.values())
    assert {"ann_sin", "hol_in", "dst", "n_season", "seas_ret_how", "seas_abs_how"} <= set(f)
