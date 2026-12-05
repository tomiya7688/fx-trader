import datetime as dt
import importlib.util
import math
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "r32", Path(__file__).resolve().parents[1] / "scripts/research/r32_gotobi_execution.py"
)
r32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r32)


def _bars(rows):
    return {ts: np.array(v, dtype=float) for ts, v in rows.items()}


def test_sell_then_buy_back_uses_open_when_fraction_is_zero():
    bid = _bars({0: [100.0, 101.0, 99.0, 100.5]})
    ask = _bars({900_000: [99.9, 100.4, 99.5, 100.0]})
    got = r32.trade_bp(bid, ask, 0, 900_000, 0.0, fee_bp=0.4)
    assert math.isclose(got, (100.0 / 99.9 - 1) * 1e4 - 0.4)


def test_full_adverse_fraction_sells_at_low_and_buys_at_high():
    bid = _bars({0: [100.0, 101.0, 99.0, 100.5]})
    ask = _bars({900_000: [99.9, 100.4, 99.5, 100.0]})
    got = r32.trade_bp(bid, ask, 0, 900_000, 1.0, fee_bp=0.4)
    assert math.isclose(got, (99.0 / 100.4 - 1) * 1e4 - 0.4)


def test_typical_uses_the_mean_of_the_four_prices():
    bid = _bars({0: [100.0, 101.0, 99.0, 100.0]})
    ask = _bars({900_000: [100.0, 100.0, 100.0, 100.0]})
    got = r32.trade_bp(bid, ask, 0, 900_000, "typical", fee_bp=0.0)
    assert math.isclose(got, 0.0, abs_tol=1e-9)


def test_missing_minute_gives_nan():
    assert math.isnan(r32.trade_bp({}, {}, 0, 900_000, 0.0, fee_bp=0.4))


def test_break_even_fraction_interpolates_between_grid_points():
    assert math.isclose(r32.break_even([0.0, 0.5, 1.0], [2.0, -2.0, -6.0]), 0.25)
    assert r32.break_even([0.0, 1.0], [2.0, 1.0]) is None
    assert r32.break_even([0.0, 1.0], [-1.0, -2.0]) == 0.0


def test_year_span_clips_to_measured_period():
    start, end = dt.date(2023, 10, 28), dt.date(2026, 12, 1)
    assert math.isclose(r32.year_span(2023, start, end), 65 / 365.25)
    assert math.isclose(r32.year_span(2024, start, end), 366 / 365.25)
    assert math.isclose(r32.year_span(2026, start, end), 334 / 365.25)


def test_pair_counts_reports_days_with_missing_pairs():
    full = (_bars({0: [1.0, 1.0, 1.0, 1.0]}), _bars({900_000: [1.0, 1.0, 1.0, 1.0]}))
    empty = (_bars({}), _bars({}))
    assert r32.pair_counts({"A": full, "B": empty}, [0], 15, 0.4) == {"1": 1}
