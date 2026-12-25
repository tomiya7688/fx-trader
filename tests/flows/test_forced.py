"""強制フローの決まり(flows/forced.py)の試験です。"""

import datetime as dt

import numpy as np
import pytest

from fx_trader.flows.calendar import local_ms
from fx_trader.flows.forced import Spec, day_set, fills, yen_per_trade
from fx_trader.flows.prices import MIN_MS, Quotes

DAY = dt.date(2024, 3, 6)  # 水曜


# {
#   "責務": {"_quotes": "1日分の1分足を作り、指定の分の中値を差し替える"},
#   "引数": {"points": "(現地時刻, 地域, 中値)の列", "half": "価格差の半分(円)"},
#   "戻り値": {"quotes": "Quotes"}
# }
def _quotes(points, half=0.005, base=150.0):
    start = local_ms([DAY - dt.timedelta(days=3)], "00:00", "UTC")[0]
    ts = start + np.arange(6 * 1440) * MIN_MS
    mid = np.full(ts.size, base)
    for clock, tz, value, day in points:
        at = np.searchsorted(ts, local_ms([day], clock, tz)[0])
        mid[at:] = value
    return Quotes(ts, mid - half, mid + half)


def test_reversal_side_and_cost_split():
    # 15:00→15:55で上げたので、16:05に売り、17:00に閉じる
    q = _quotes([("15:55", "Europe/London", 150.3, DAY), ("17:00", "Europe/London", 150.0, DAY)])
    spec = Spec("t", "Europe/London", "16:05", "17:00", 0, "15:00", "15:55")
    f = fills(q, spec, [DAY], fee_bp=0.2, slip_bp=0.5)
    assert f.side.tolist() == [-1]
    assert f.gross[0] > 19  # 150.3→150.0 の売り
    assert np.isclose(f.gross[0] - f.spread[0] - f.fee[0] - f.slip[0], f.net[0])
    assert np.isclose(f.fee[0] + f.slip[0], 1.4)


def test_no_lookahead_after_exit():
    # 出の後の値を書き換えても、取引は変わらない
    pts = [("15:55", "Europe/London", 150.3, DAY)]
    spec = Spec("t", "Europe/London", "16:05", "17:00", 0, "15:00", "15:55")
    a = fills(_quotes(pts), spec, [DAY], 0.2, 0.5)
    b = fills(_quotes(pts + [("17:01", "Europe/London", 140.0, DAY)]), spec, [DAY], 0.2, 0.5)
    assert np.allclose(a.net, b.net)


def test_weekend_gap_fade_and_threshold():
    monday = DAY + dt.timedelta(days=5)  # 2024-03-11
    friday = monday - dt.timedelta(days=3)
    start = local_ms([friday], "00:00", "UTC")[0]
    ts = start + np.arange(4 * 1440) * MIN_MS
    mid = np.full(ts.size, 150.0)
    at = np.searchsorted(ts, local_ms([monday], "07:00", "Asia/Tokyo")[0])
    mid[at:] = 150.3  # 窓20bpの上げ
    q = Quotes(ts, mid - 0.005, mid + 0.005)
    spec = Spec("g", "Asia/Tokyo", "09:05", "15:00", 0, ref="friday_NY_16:55", min_gap_bp=10.0)
    assert fills(q, spec, [monday], 0.2, 0.5).side.tolist() == [-1]
    big = Spec("g", "Asia/Tokyo", "09:05", "15:00", 0, ref="friday_NY_16:55", min_gap_bp=30.0)
    assert fills(q, big, [monday], 0.2, 0.5).day.size == 0


def test_day_sets_and_yen_units():
    days = day_set("wednesday_NY", dt.date(2024, 3, 1), dt.date(2024, 4, 1))
    assert all(d.weekday() == 2 for d in days) and len(days) == 4
    me = day_set("month_end_GB", dt.date(2024, 3, 1), dt.date(2024, 4, 1))
    assert me == [dt.date(2024, 3, 28)]  # 3月29日は英国の祝日
    q = _quotes([("19:45", "America/New_York", 149.85, DAY)])
    f = fills(q, Spec("w", "America/New_York", "18:30", "19:45", -1), [DAY], 0.2, 0.5)
    yen = yen_per_trade(f, 100000, 20, 4, 100)
    units = np.floor(500000 / f.mid_in / 100) * 100
    assert np.isclose(yen[0], f.net[0] * 1e-4 * units[0] * f.mid_in[0])


# {
#   "責務": {"test_friday_reference_is_last_friday_for_any_weekday": "火〜木でも基準は直前の金曜"},
#   "処理": ["金曜16:55(NY)の中値を150.0、それ以後を150.3にして、火〜木の入りの向きを見る"],
#   "引数": {"day": "対象の日(火・水・木)"},
#   "戻り値": ["[]。向きが-1(逆張り)になること"]
# }
@pytest.mark.parametrize("day", [dt.date(2024, 3, 12), dt.date(2024, 3, 13), dt.date(2024, 3, 14)])
def test_friday_reference_is_last_friday_for_any_weekday(day):
    friday = dt.date(2024, 3, 8)  # 金曜。NY16:55の基準
    start = local_ms([friday - dt.timedelta(days=1)], "00:00", "UTC")[0]
    ts = start + np.arange(9 * 1440) * MIN_MS
    mid = np.full(ts.size, 150.0)
    # 金曜16:55(NY)より後の中値を150.3にし、対象の日の入り(日本時間9:05)も150.3のままにする
    at = np.searchsorted(ts, local_ms([friday], "16:55", "America/New_York")[0] + MIN_MS)
    mid[at:] = 150.3
    q = Quotes(ts, mid - 0.005, mid + 0.005)
    spec = Spec("g", "Asia/Tokyo", "09:05", "15:00", 0, ref="friday_NY_16:55", min_gap_bp=10.0)
    assert fills(q, spec, [day], 0.2, 0.5).side.tolist() == [-1]
