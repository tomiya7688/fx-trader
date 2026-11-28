from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict import backtest, evaluate
from fx_trader.predict.sessions import (
    EOD_HORIZON,
    EOD_MIN_REMAINING_MIN,
    TRADING_DAY_SHIFT_MS,
    label_end_ms,
    next_close_all,
    no_entry,
    prediction_window,
    stop_basis_min,
    trading_day,
)

JST = timezone(timedelta(hours=9))


def jst_ms(hour, minute=0, day=10):
    return to_ms(datetime(2024, 1, day, hour, minute, tzinfo=JST))


def times(*clocks):
    return np.array([jst_ms(hour, minute) for hour, minute in clocks], dtype=np.int64)


# 日本時間の0時から1日の全部の分
def one_day():
    return jst_ms(0) + np.arange(1440, dtype=np.int64) * MINUTE_MS


def test_constants():
    assert (EOD_HORIZON, EOD_MIN_REMAINING_MIN, TRADING_DAY_SHIFT_MS) == (1440, 120, 7_200_000)


def test_next_close_all_matches_backtest():
    ts = one_day()
    result = next_close_all(ts)
    assert result.dtype == np.int64
    assert result.tolist() == [backtest._next_close_all(value) for value in ts.tolist()]
    # 3時30分より前は同じ日、3時30分ちょうどから後は次の日
    before = ts < jst_ms(3, 30)
    assert (result[before] == jst_ms(3, 30)).all()
    assert (result[~before] == jst_ms(3, 30, day=11)).all()


def test_no_entry_matches_backtest():
    ts = one_day()
    result = no_entry(ts)
    assert result.dtype == np.bool_
    assert result.tolist() == [backtest._no_entry(value) for value in ts.tolist()]
    assert np.array_equal(result, (ts >= jst_ms(3)) & (ts < jst_ms(7)))


def test_trading_day_matches_evaluate():
    ts = one_day()
    result = trading_day(ts)
    assert result.dtype == np.int64
    assert result.tolist() == [evaluate._trading_day(value) for value in ts.tolist()]
    # 日本時間7時で番号が1つ進む
    assert np.flatnonzero(np.diff(result)).tolist() == [7 * 60 - 1]


@pytest.mark.parametrize("horizon_min", [1, 15, 60])
def test_short_horizons_predict_at_every_time(horizon_min):
    window = prediction_window(one_day(), horizon_min)
    assert window.dtype == np.bool_
    assert window.all()


def test_window_240():
    assert prediction_window(times((7, 0), (23, 30)), 240).tolist() == [True, True]
    outside = times((23, 45), (23, 31), (0, 0), (3, 0), (3, 30), (5, 0), (6, 59))
    assert not prediction_window(outside, 240).any()
    ts = one_day()
    expected = (ts >= jst_ms(7)) & (ts <= jst_ms(23, 30))
    assert np.array_equal(prediction_window(ts, 240), expected)


def test_window_eod():
    assert prediction_window(times((1, 0), (1, 30), (7, 0), (23, 59)), 1440).tolist() == [True] * 4
    outside = times((1, 31), (2, 0), (3, 0), (3, 30), (5, 0), (6, 59))
    assert not prediction_window(outside, 1440).any()
    ts = one_day()
    expected = (ts <= jst_ms(1, 30)) | (ts >= jst_ms(7))
    assert np.array_equal(prediction_window(ts, 1440), expected)


# 計画にない長い時間幅も、全決済の時刻をまたぐ時刻は予想しない
def test_other_long_horizons_do_not_cross_close_all():
    ts = one_day()
    window = prediction_window(ts, 480)
    assert window.any()
    assert (label_end_ms(ts, 480)[window] <= next_close_all(ts)[window]).all()
    assert not no_entry(ts[window]).any()


def test_label_end():
    ts = times((7, 0), (1, 30))
    assert np.array_equal(label_end_ms(ts, 240), ts + 240 * MINUTE_MS)
    assert label_end_ms(ts, 1440).tolist() == [jst_ms(3, 30, day=11), jst_ms(3, 30)]


def test_stop_basis():
    assert [stop_basis_min(value) for value in (15, 60, 240, 1440)] == [15, 60, 240, 240]
