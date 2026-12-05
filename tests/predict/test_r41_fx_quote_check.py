import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "r41", Path(__file__).resolve().parents[2] / "scripts/research/r41_fx_quote_check.py"
)
r41 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r41)

MIN = 60_000
HOUR = 3_600_000
# 2026-11-30(月) 01:00:00 日本時間 = 2026-11-29 16:00:00 UTC
BASE = 1_795_968_000_000


# {
#   "責務": {"test_minute_first_keeps_one_valid_quote": "分ごとに最初の正しい気配1件だけを残す"},
#   "引数": [],
#   "戻り値": []
# }
def test_minute_first_keeps_one_valid_quote():
    ts = np.array([BASE + 10, BASE + 20, BASE + MIN + 5, BASE + 2 * MIN, BASE + 2 * MIN + 1])
    bid = np.array([100.0, 100.0, 100.0, 0.0, 100.0])
    ask = np.array([100.01, 100.5, 100.02, 100.01, 100.03])
    got_ts, got_bid, got_ask = r41.minute_first(ts, bid, ask)
    # 3分目の最初の気配は買値0で使えないため、同じ分の次の気配を使う
    assert got_ts.tolist() == [BASE + 10, BASE + MIN + 5, BASE + 2 * MIN + 1]
    assert got_ask.tolist() == [100.01, 100.02, 100.03]
    assert got_bid.tolist() == [100.0, 100.0, 100.0]


# {
#   "責務": {"test_hour_rows_judge_only_enough_minutes": "分が足りる時だけ比か差で合否を出す"},
#   "引数": [],
#   "戻り値": []
# }
def test_hour_rows_judge_only_enough_minutes():
    # 日本時間1時に40分、2時に5分
    ts = np.concatenate([BASE + np.arange(40) * MIN, BASE + HOUR + np.arange(5) * MIN])
    bid = np.full(len(ts), 100.0)
    ask = np.full(len(ts), 100.0 * (1 + 4e-4))
    table = [1.0] * 24
    rows = r41.hour_rows(ts, bid, ask, table, min_minutes=30, band=(0.8, 1.2), tolerance=0.1)
    by_hour = {r["hour"]: r for r in rows}
    assert sorted(by_hour) == [1, 2]
    assert by_hour[1]["minutes"] == 40
    assert by_hour[1]["recorded_bp"] == pytest.approx(3.9992, abs=1e-3)
    assert by_hour[1]["agrees"] is False
    assert by_hour[2]["agrees"] is None
    near = r41.hour_rows(ts, bid, ask, [3.95] * 24, min_minutes=30, band=(0.8, 1.2), tolerance=0.1)
    assert near[0]["agrees"] is True


# {
#   "責務": {"test_hour_rows_report_daily_range": "日ごとの中央値の最小と最大を返す"},
#   "引数": [],
#   "戻り値": []
# }
def test_hour_rows_report_daily_range():
    day = 86_400_000
    ts = np.concatenate([BASE + np.arange(30) * MIN, BASE + day + np.arange(30) * MIN])
    bid = np.full(len(ts), 100.0)
    ask = np.concatenate([np.full(30, 100.01), np.full(30, 100.03)])
    row = r41.hour_rows(ts, bid, ask, [1.0] * 24, min_minutes=30, band=(0.8, 1.2), tolerance=0.1)[0]
    assert row["days"] == 2
    assert row["daily_median_bp"] == pytest.approx([0.99995, 2.99955], abs=1e-3)


# {
#   "責務": {"test_event_cost_uses_first_quotes_after_the_times": "後の最初の気配で費用を出す"},
#   "引数": [],
#   "戻り値": []
# }
def test_event_cost_uses_first_quotes_after_the_times():
    anchor = BASE
    ts = np.array([anchor - 1, anchor + 3_000, anchor + 15 * MIN + 1_000])
    bid = np.array([100.0, 100.0, 100.0])
    ask = np.array([101.0, 100.01, 100.03])
    got = r41.event_cost(ts, bid, ask, anchor, hold_min=15, max_wait_ms=10_000)
    assert got["entry_spread_bp"] == pytest.approx(0.99995, abs=1e-3)
    assert got["exit_spread_bp"] == pytest.approx(2.99955, abs=1e-3)
    assert got["cross_bp"] == pytest.approx((0.99995 + 2.99955) / 2, abs=1e-3)
    assert got["entry_wait_ms"] == 3_000


# {
#   "責務": {"test_event_cost_is_missing_after_the_wait": "待ち時間の外の気配は使わない"},
#   "引数": [],
#   "戻り値": []
# }
def test_event_cost_is_missing_after_the_wait():
    ts = np.array([BASE + 11_000, BASE + 15 * MIN])
    bid = np.array([100.0, 100.0])
    ask = np.array([100.01, 100.01])
    assert r41.event_cost(ts, bid, ask, BASE, hold_min=15, max_wait_ms=10_000) is None


# {
#   "責務": {"test_starts_per_year_counts_new_positions": "持ち始めの回数を暦の年数で割る"},
#   "引数": [],
#   "戻り値": []
# }
def test_starts_per_year_counts_new_positions():
    held = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    days = ["2020-01-01", "2020-01-02", "2020-02-01", "2021-01-01", "2021-06-01", "2021-12-31"]
    # 2020-01-01〜2022-01-01 の2年(731日)で、持ち始めは3回
    got = r41.starts_per_year(held, days, "2020-01-01", "2022-01-01")
    assert got == pytest.approx(3 / (731 / 365.25))


# {
#   "責務": {"test_yen_of_cost": "費用のbpを建玉の円にする"},
#   "引数": [],
#   "戻り値": []
# }
def test_yen_of_cost():
    assert r41.yen(2.5, 1_000_000) == pytest.approx(250.0)


# {
#   "責務": {"test_recent_row_compares_the_same_hours": "薄い時間を除き、時ごとの比の中央値を返す"},
#   "引数": [],
#   "戻り値": []
# }
def test_recent_row_compares_the_same_hours():
    # 日本時間1時(価格差2bp)、6時(薄い時間、50bp)、9時(4bp)
    ts = np.concatenate([BASE + np.arange(3) * MIN + h * HOUR for h in (0, 5, 8)])
    bid = np.full(9, 100.0)
    ask = bid * (1 + np.repeat([2.0, 50.0, 4.0], 3) / 1e4)
    table = [1.0] * 24
    table[1] = 2.0
    got = r41.recent_row(ts, bid, ask, table, skip_hours=[5, 6, 7, 8], show_hours=[1, 9])
    # 時ごとの比は 1.0 と 4.0。全体の中央値どうしの比(2.0)とは違う
    assert got["ratio"] == pytest.approx(2.5, abs=1e-2)
    assert got["hours"]["1"] == pytest.approx([2.0, 2.0], abs=1e-3)
    assert got["hours"]["9"] == pytest.approx([4.0, 1.0], abs=1e-3)


# {
#   "責務": {"test_same_minute_matches_on_minute_start": "同じ分だけを突き合わせ、薄い時間を除く"},
#   "引数": [],
#   "戻り値": []
# }
def test_same_minute_matches_on_minute_start():
    q_ts = np.array([BASE + 5_000, BASE + MIN + 5_000, BASE + 5 * HOUR + 5_000])
    q_bid = np.full(3, 100.0)
    q_ask = np.array([100.02, 100.04, 100.50])
    b_ts = np.array([BASE, BASE + MIN, BASE + 5 * HOUR, BASE + 9 * MIN])
    b_bid = np.full(4, 100.0)
    b_ask = np.array([100.02, 100.02, 100.50, 100.02])
    got = r41.same_minute(
        (q_ts, q_bid, q_ask), (b_ts, b_bid, b_ask), skip_hours=[6], tolerance=0.05
    )
    assert got["minutes"] == 2
    assert got["quote_bp"] == pytest.approx(3.0, abs=1e-2)
    assert got["bar_bp"] == pytest.approx(2.0, abs=1e-2)
    assert got["within_share"] == pytest.approx(0.5)


# {
#   "責務": {"test_year_rows_use_japan_years_and_hours": "日本の年と指定の時の中央値を出す"},
#   "引数": [],
#   "戻り値": []
# }
def test_year_rows_use_japan_years_and_hours():
    # 2026-12-31 15:30 UTC は日本時間2027-01-01 00:30。時0は指定に含め、時2は含めない
    new_year = int(np.datetime64("2026-12-31T15:30", "ms").astype(np.int64))
    ts = np.array([BASE, new_year, new_year + 2 * HOUR])
    bid = np.full(3, 100.0)
    ask = np.array([100.01, 100.03, 100.90])
    got = r41.year_rows(ts, bid, ask, hours=[0, 1])
    assert sorted(got) == ["2026", "2027"]
    assert got["2027"]["minutes"] == 1
    assert got["2027"]["median_units"] == pytest.approx(0.03)


# {
#   "責務": {"test_long_gaps_lists_only_long_silences": "指定の長さを超える欠けだけを返す"},
#   "引数": [],
#   "戻り値": []
# }
def test_long_gaps_lists_only_long_silences():
    ts = np.array([BASE, BASE + MIN, BASE + MIN + 3 * HOUR])
    got = r41.long_gaps(ts, min_hours=1.0)
    assert len(got) == 1
    assert got[0]["hours"] == pytest.approx(3.0)
    assert got[0]["from_utc"].startswith("2026-11-29T16:01")
