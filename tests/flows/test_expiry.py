import datetime as dt

import numpy as np

from fx_trader.flows import expiry

MIN = 60_000
DAY = 86_400_000


def _book(prices: dict):
    ts = np.array(sorted(prices), dtype=np.int64)
    return ts, np.array([prices[t] for t in ts], dtype=float)


def test_price_at_takes_first_bar_within_wait():
    book = _book({2 * MIN: 10.0, 20 * MIN: 11.0})
    got = expiry.price_at(book, np.array([0, 3 * MIN, 20 * MIN, 21 * MIN]), 5 * MIN)
    assert got[0] == 10.0 and got[2] == 11.0
    assert np.isnan(got[1]) and np.isnan(got[3])


def test_anchors_pick_weekday_and_hour():
    got = expiry.anchors(dt.date(2026, 11, 1), dt.date(2026, 11, 30), weekday=4, hour=8)
    days = [dt.datetime.fromtimestamp(t / 1000, dt.UTC) for t in got]
    assert [d.day for d in days] == [6, 13, 20, 27]
    assert all(d.hour == 8 and d.weekday() == 4 for d in days)


def test_reversal_goes_against_the_move_before_the_anchor():
    t = 10 * DAY
    book = _book({t - 30 * MIN: 100.0, t: 101.0, t + MIN: 101.0, t + 61 * MIN: 100.0})
    spec = {"signal": [-30, 0], "entry_min": 1, "exit_min": 61, "side": 0}
    got = expiry.gross_bp(book, np.array([t]), spec, 5 * MIN)
    assert got[0] > 0
    flat = _book({t - 30 * MIN: 100.0, t: 100.0, t + MIN: 100.0, t + 61 * MIN: 99.0})
    assert np.isnan(expiry.gross_bp(flat, np.array([t]), spec, 5 * MIN)[0])


def test_gross_does_not_use_prices_after_exit():
    t = 10 * DAY
    base = {t - 480 * MIN: 100.0, t - 30 * MIN: 99.0, t: 99.0, t + MIN: 99.0}
    spec = {"entry_min": -480, "exit_min": -30, "side": -1}
    first = expiry.gross_bp(_book(base), np.array([t]), spec, 5 * MIN)
    changed = expiry.gross_bp(_book({**base, t: 500.0, t + MIN: 1.0}), np.array([t]), spec, 5 * MIN)
    assert first[0] > 0 and first[0] == changed[0]


def test_combine_averages_symbols_that_have_a_value():
    got = expiry.combine(
        [np.array([10.0, np.nan, np.nan]), np.array([4.0, 6.0, np.nan])], [2.0, 1.0]
    )
    assert got[0] == 5.5 and got[1] == 5.0 and np.isnan(got[2])


def test_calendar_p_counts_placements_that_reach_the_target():
    t = np.zeros((10, 2))
    t[3] = [5.0, 0.0]
    t[7] = [0.0, 6.0]
    assert expiry.calendar_p(t, target=3).tolist() == [0.2, 1.0]
    assert expiry.calendar_p(t, target=7).tolist() == [1.0, 0.1]


def test_last_friday_of_month():
    days = [dt.date(2026, 11, 20), dt.date(2026, 11, 27), dt.date(2026, 12, 4)]
    assert expiry.is_last_of_month(days).tolist() == [False, True, False]


def test_measure_finds_a_planted_friday_reversal_only():
    import sys
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts" / "research"))
    import expiry_flow_run as run

    rule = tomllib.loads((root / "config" / "expiry_flow.toml").read_text(encoding="utf-8"))
    rule.update(first="2025-01-01", last="2026-11-30", split_year=2026)
    start = run._ms(dt.date(2025, 1, 1)) - 8 * DAY
    ts = np.arange(start, run._ms(dt.date(2026, 12, 2)), MIN, dtype=np.int64)
    rng = np.random.default_rng(1)
    step = rng.normal(0, 2e-4, len(ts))
    for at in expiry.anchors(dt.date(2025, 1, 1), dt.date(2026, 11, 30), weekday=4, hour=8):
        i = int(np.searchsorted(ts, at))
        up = rng.choice([-1.0, 1.0])
        step[i - 29 : i + 1] += up * 100e-4 / 30
        step[i + 2 : i + 62] -= up * 100e-4 / 60
    book = (ts, 100 * np.exp(np.cumsum(step)))
    got = run.measure([book, book], rule)
    assert got["variants"]["reversal"]["passed"]
    assert not got["variants"]["pre_short"]["passed"] or not got["variants"]["post_long"]["passed"]
    assert got["reversal_corr"]["friday"]["corr"] < got["reversal_corr"]["other_weekdays"]["corr"]
