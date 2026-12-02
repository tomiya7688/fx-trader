import sqlite3

import numpy as np

from fx_trader.flows import event_calendar as ec


def _db(tmp_path):
    p = tmp_path / "ext.sqlite3"
    c = sqlite3.connect(p)
    c.execute(
        "create table events (kind text, ts_ms integer, label text, source text, "
        "forecast real, actual real, previous real)"
    )
    c.executemany(
        "insert into events values (?,?,?,?,NULL,NULL,NULL)",
        [("nfp", 1_000_000 * 1000, "a", "s"), ("fomc", 5_000_000 * 1000, "b", "s")],
    )
    c.commit()
    c.close()
    return p


def test_near_event_marks_window_around_release(tmp_path):
    times = ec.load_event_times(_db(tmp_path), kinds=("nfp", "fomc"))
    assert list(times) == [1_000_000, 5_000_000]
    ts = np.array([999_000, 999_800, 1_000_000, 1_000_600, 1_001_000, 5_000_100, 3_000_000])
    got = ec.near_event(ts, times, before_s=300, after_s=900)
    assert list(got) == [False, True, True, True, False, True, False]


def test_near_event_empty_calendar_is_all_false():
    assert not ec.near_event(np.array([1, 2, 3]), np.array([]), 10, 10).any()
