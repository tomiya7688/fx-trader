from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from fx_trader.fxclock import (
    fixing_times,
    in_local_hours,
    local_holiday,
    local_minute,
    local_weekday,
    minutes_to_fixing,
    utc_offset_ms,
)

_TZ = {"london": "Europe/London", "frankfurt": "Europe/Berlin", "new_york": "America/New_York"}


def _ms(*args):
    return int(datetime(*args, tzinfo=UTC).timestamp() * 1000)


@pytest.mark.parametrize("zone", sorted(_TZ))
def test_offset_matches_zoneinfo_hourly_2012_2026(zone):
    # 2012年から2026年まで、1時間ごとにzoneinfoと比べる
    ts = np.arange(_ms(2012, 1, 1), _ms(2027, 1, 1), 3_600_000, dtype=np.int64)
    got = utc_offset_ms(ts, zone)
    tz = ZoneInfo(_TZ[zone])
    sample = ts[::7]
    want = np.array(
        [datetime.fromtimestamp(t / 1000, tz).utcoffset().total_seconds() * 1000 for t in sample],
        dtype=np.int64,
    )
    assert np.array_equal(got[::7], want)


def test_switch_instants_new_york_2026():
    # 2026-03-08 7:00 UTC に夏時間が始まり、2026-11-01 6:00 UTC に終わる
    ts = np.array(
        [_ms(2026, 3, 8, 6, 59), _ms(2026, 3, 8, 7), _ms(2026, 11, 1, 5, 59), _ms(2026, 11, 1, 6)]
    )
    assert (utc_offset_ms(ts, "new_york") // 3_600_000).tolist() == [-5, -4, -4, -5]


def test_local_minute_and_weekday():
    ts = np.array([_ms(2026, 7, 1, 20, 0), _ms(2026, 1, 5, 21, 0)])
    # 夏: UTC20時はNY16時。冬: UTC21時はNY16時
    assert local_minute(ts, "new_york").tolist() == [16 * 60, 16 * 60]
    # 2026-01-04は日曜。日本時間では月曜の6時
    assert local_weekday(np.array([_ms(2026, 1, 4, 21)]), "tokyo").tolist() == [0]


def test_in_local_hours_crossing_midnight():
    ts = np.array([_ms(2026, 1, 5, 23), _ms(2026, 1, 5, 12)])
    assert in_local_hours(ts, "tokyo", 22 * 60, 6 * 60).tolist() == [False, False]
    assert in_local_hours(ts, "london", 22 * 60, 6 * 60).tolist() == [True, False]


def test_london_fix_moves_with_summer_time():
    # ロンドン16時は、冬はUTC16時、夏はUTC15時
    winter, summer = _ms(2026, 1, 6, 16), _ms(2026, 7, 7, 15)
    assert minutes_to_fixing(np.array([winter, summer]), "london_fix").tolist() == [0.0, 0.0]
    times = fixing_times(_ms(2026, 3, 27), _ms(2026, 3, 31), "london_fix")
    # 3月27日(金)は冬、3月30日(月)は夏。28・29日は週末で除く
    assert times.tolist() == [_ms(2026, 3, 27, 16), _ms(2026, 3, 30, 15)]


def test_ny_close_matches_zoneinfo_around_switch():
    times = fixing_times(_ms(2026, 3, 2), _ms(2026, 3, 14), "ny_close")
    tz = ZoneInfo("America/New_York")
    for t in times:
        local = datetime.fromtimestamp(int(t) / 1000, tz)
        assert (local.hour, local.minute) == (17, 0)
        assert local.weekday() < 5
    assert len(times) == 10


def test_local_holiday_uses_local_date():
    # 2024-07-04は米国の祝日。米東部の4日0時はUTC4時、日本時間13時
    ts = np.array([_ms(2024, 7, 4, 3, 59), _ms(2024, 7, 4, 4, 0), _ms(2024, 7, 5, 4, 0)])
    assert local_holiday(ts, "new_york").tolist() == [False, True, False]
    # 2024-12-26は英国のボクシングデー。日本は祝日でない
    day = np.array([_ms(2024, 12, 26, 12)])
    assert local_holiday(day, "london").tolist() == [True]
    assert local_holiday(day, "tokyo").tolist() == [False]
    # 2024-05-03は日本の憲法記念日
    assert local_holiday(np.array([_ms(2024, 5, 3, 3)]), "tokyo").tolist() == [True]
