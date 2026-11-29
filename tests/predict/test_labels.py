from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.labels import make_labels
from fx_trader.predict.series import Series


def make_series(minutes, close, spread):
    close = np.asarray(close, dtype=np.float64)
    ts = np.asarray(minutes, dtype=np.int64) * MINUTE_MS
    return Series(ts, close, close, close, close, np.broadcast_to(spread, close.shape).copy())


def test_label_values():
    # 位置0、1、2の15分後の変化は+3、-3、+2、位置3は-2
    close = [100.0] * 4 + [0.0] * 11 + [103.0, 97.0, 102.0, 98.0]
    series = make_series(range(len(close)), close, 2.0)
    labels = make_labels(series, np.array([0, 1, 2, 3]), 15)
    assert labels.valid.tolist() == [True] * 4
    assert labels.change.tolist() == [3.0, -3.0, 2.0, -2.0]
    assert labels.direction.tolist() == [1, -1, 0, 0]
    assert labels.spread.tolist() == [2.0] * 4


def test_spread_is_taken_at_prediction_time():
    spread = [5.0] + [1.0] * 15
    series = make_series(range(16), [100.0] * 15 + [103.0], spread)
    labels = make_labels(series, np.array([0]), 15)
    assert labels.spread.tolist() == [5.0]
    assert labels.direction.tolist() == [0]


def test_change_equal_to_spread_is_flat_despite_rounding():
    series = make_series(range(3), [150.0, 150.0 + 0.02, 150.0 - 0.02], 0.02)
    # float64では150.02-150.0は0.02より少し大きい
    assert series.close[1] - series.close[0] > 0.02
    assert make_labels(series, np.array([0]), 1).direction.tolist() == [0]
    assert make_labels(series, np.array([0]), 2).direction.tolist() == [0]


def test_label_needs_exact_end():
    # 15分後の分がない系列。16分後の足はある
    minutes = [*range(15), 16, 17]
    series = make_series(minutes, [100.0] * 15 + [110.0, 110.0], 1.0)
    labels = make_labels(series, np.array([0, 2, 16]), 15)
    assert labels.valid.tolist() == [False, False, False]
    assert np.isnan(labels.change).all()
    assert labels.direction.tolist() == [0, 0, 0]


def test_label_does_not_span_a_gap():
    # 終わりの分はあるが、途中の分がない
    minutes = [*range(5), *range(6, 40)]
    series = make_series(minutes, np.arange(len(minutes)) * 10.0 + 100, 1.0)
    labels = make_labels(series, np.array([0, 4, 5]), 15)
    assert labels.valid.tolist() == [False, False, True]
    assert labels.change[2] == 150.0


def test_no_rows():
    labels = make_labels(make_series([], [], 0.0), np.array([], dtype=np.int64), 15)
    assert len(labels.direction) == len(labels.change) == 0
    assert len(labels.spread) == len(labels.valid) == 0


def jst_minute(day, hour, minute=0):
    moment = datetime(2024, 1, day, hour, minute, tzinfo=timezone(timedelta(hours=9)))
    return to_ms(moment) // MINUTE_MS


# 値が分の番号と同じ足。変化は、使った2本の足の分の差になる
def counted_series(minutes):
    return make_series(minutes, np.asarray(minutes, dtype=np.float64), 0.5)


def test_eod_label_ends_at_close_all():
    # 2024-01-10の日本時間7時から、翌日の5時まで
    first, last = jst_minute(10, 7), jst_minute(11, 5)
    minutes = np.arange(first, last)
    series = counted_series(minutes)
    index = np.array([jst_minute(10, 7), jst_minute(10, 23), jst_minute(11, 1, 29)]) - first
    labels = make_labels(series, index, 1440)
    assert labels.valid.tolist() == [True] * 3
    # 正解の足は、3時30分に終わる3時29分の足
    close_all_bar = jst_minute(11, 3, 29)
    assert labels.change.tolist() == (close_all_bar - minutes[index]).tolist()
    assert labels.direction.tolist() == [1, 1, 1]
    # 3時30分より後の足を変えても、正解は変わらない
    later = series.close.copy()
    later[minutes > close_all_bar] = 0.0
    changed = make_labels(replace(series, close=later), index, 1440)
    assert np.array_equal(changed.change, labels.change)


def test_eod_label_invalid_with_gap():
    first, last = jst_minute(10, 7), jst_minute(11, 5)
    minutes = np.arange(first, last)
    # 途中の1分を除く。その前の行の正解は作れず、後の行は作れる
    gap = jst_minute(10, 12)
    series = counted_series(minutes[minutes != gap])
    index = np.searchsorted(series.ts_ms // MINUTE_MS, [jst_minute(10, 8), jst_minute(10, 13)])
    labels = make_labels(series, index, 1440)
    assert labels.valid.tolist() == [False, True]
    assert np.isnan(labels.change[0])
    assert labels.direction[0] == 0


@pytest.mark.parametrize("resumes", [False, True])
def test_eod_label_invalid_without_close_all_bar(resumes):
    # 土曜の日本時間2時で足が終わり、3時29分の足がない
    friday = np.arange(jst_minute(12, 22), jst_minute(13, 2))
    monday = np.arange(jst_minute(15, 7), jst_minute(15, 12)) if resumes else friday[:0]
    series = counted_series(np.concatenate((friday, monday)))
    labels = make_labels(series, np.array([0, len(friday) - 1]), 1440)
    assert labels.valid.tolist() == [False, False]
    assert np.isnan(labels.change).all()


@pytest.mark.parametrize("horizon_min", [15, 60])
def test_fixed_labels_unchanged(horizon_min):
    random = np.random.default_rng(3)
    keep = np.sort(random.choice(3000, 2950, replace=False))
    close = 150 + random.normal(0, 0.05, len(keep)).cumsum()
    series = make_series(jst_minute(10, 0) + keep, close, 0.02)
    index = np.arange(len(keep))
    labels = make_labels(series, index, horizon_min)
    # 変更前の式。時間幅の分だけ後の位置の足が、同じ分の時刻の差を持つ
    end = index + horizon_min
    valid = end < len(keep)
    valid[valid] = series.ts_ms[end[valid]] - series.ts_ms[index[valid]] == horizon_min * MINUTE_MS
    change = np.full(len(index), np.nan)
    change[valid] = close[end[valid]] - close[index[valid]]
    moved = np.abs(change) > 0.02 * (1 + 1e-9) + 1e-12
    assert valid.sum() > 100 and (~valid).sum() > 100
    assert np.array_equal(labels.valid, valid)
    assert np.array_equal(labels.change, change, equal_nan=True)
    assert np.array_equal(labels.direction, np.where(moved, np.sign(change), 0))


# 1日後の正解は24時間後に終わる足で決まり、間の欠けが1分でもあれば無効になる
def test_day_label():
    first, last = jst_minute(10, 7), jst_minute(11, 12)
    minutes = np.arange(first, last)
    gap = jst_minute(10, 9, 30)
    series = counted_series(minutes[minutes != gap])
    clocks = [jst_minute(10, 8, 59), jst_minute(10, 9, 59), jst_minute(10, 11, 59)]
    index = np.searchsorted(series.ts_ms // MINUTE_MS, clocks[:2])
    labels = make_labels(series, index, 11440, market="fx")
    assert labels.valid.tolist() == [False, True]
    # 10時の予測の正解は、翌日の10時に終わる足まで
    assert labels.change[1] == 1440


# 金曜の1日後の正解は、土曜3時30分に終わる足まで。暗号資産は24時間後まで
def test_day_label_friday():
    first, last = jst_minute(12, 8), jst_minute(13, 10)
    series = counted_series(np.arange(first, last))
    index = np.array([jst_minute(12, 8, 59) - first])
    fx = make_labels(series, index, 11440, market="fx")
    assert fx.change.tolist() == [jst_minute(13, 3, 29) - jst_minute(12, 8, 59)]
    crypto = make_labels(series, index, 11440, market="crypto")
    assert crypto.change.tolist() == [1440]


# 休日の前に持てる全決済がない予想は、足がそろっていても正解を作らない
def test_day_label_before_a_holiday_is_invalid():
    def minute(day, hour, minute=0):
        moment = datetime(2024, 12, day, hour, minute, tzinfo=timezone(timedelta(hours=9)))
        return to_ms(moment) // MINUTE_MS

    first = minute(23, 12)
    series = counted_series(np.arange(first, minute(25, 12)))
    index = np.array([minute(24, 0, 59) - first, minute(24, 8, 59) - first])
    labels = make_labels(series, index, 11440, market="fx")
    assert labels.valid.tolist() == [True, False]
    assert labels.change[0] == minute(24, 3, 29) - minute(24, 0, 59)
    assert np.isnan(labels.change[1]) and labels.direction[1] == 0
