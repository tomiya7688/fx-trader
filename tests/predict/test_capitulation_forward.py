import numpy as np
import pytest

from fx_trader.predict import capitulation_forward as cf

HOUR = 3_600_000


def quotes(rows):
    table = np.array(rows, dtype=float)
    return table[:, 0].astype(np.int64), table[:, 1], table[:, 2]


def test_one_at_a_time_skips_overlap():
    ts = np.array([0, HOUR // 2, HOUR, 3 * HOUR])
    assert cf.one_at_a_time(ts, HOUR).tolist() == [True, False, True, True]


def test_quote_fill_buys_ask_sells_bid_after_latency():
    tops = quotes([[500, 90, 91], [2000, 100, 101], [HOUR + 2500, 110, 111]])
    long = cf.quote_fill(tops, 0, 1, HOUR, latency_ms=1000, max_wait_ms=5000)
    assert long["entry"] == 101 and long["exit"] == 110
    assert long["gross_bp"] == pytest.approx(np.log(110 / 101) * 1e4)
    short = cf.quote_fill(tops, 0, -1, HOUR, latency_ms=1000, max_wait_ms=5000)
    assert short["entry"] == 100 and short["exit"] == 111
    assert short["gross_bp"] == pytest.approx(-np.log(111 / 100) * 1e4)


def test_quote_fill_missing_when_quote_too_late():
    tops = quotes([[9000, 100, 101], [HOUR + 1000, 110, 111]])
    assert cf.quote_fill(tops, 0, 1, HOUR, latency_ms=1000, max_wait_ms=5000) is None


def test_quote_fill_ignores_crossed_quotes():
    tops = quotes([[1000, 102, 101], [1500, 100, 101], [HOUR + 1000, 110, 111]])
    assert cf.quote_fill(tops, 0, 1, HOUR, latency_ms=1000, max_wait_ms=5000)["entry_ms"] == 1500


def test_holding_fee_counts_rollovers_at_21_utc():
    day = 86_400_000
    assert cf.holding_fee_bp(20 * HOUR, 20 * HOUR + HOUR // 2, 4.0) == 0
    assert cf.holding_fee_bp(20 * HOUR + HOUR // 2, 21 * HOUR + HOUR // 2, 4.0) == 4.0
    assert cf.holding_fee_bp(day + 20 * HOUR, day + 22 * HOUR, 4.0) == 4.0


def test_day_bounds_widen_with_clustered_days():
    values = np.r_[np.full(10, 20.0), np.full(10, 0.0)]
    spread = cf.day_bounds(values, np.arange(20), 1.645)
    clustered = cf.day_bounds(values, np.repeat([0, 1], 10), 1.645)
    assert spread["mean"] == clustered["mean"] == 10
    assert clustered["upper"] > spread["upper"]


def test_day_bounds_needs_two_days():
    assert cf.day_bounds(np.array([1.0, 2.0]), np.array([0, 0]), 1.645) is None


def test_verdict_thresholds():
    rule = {"min_trades": 4, "min_days": 3, "pass_upper_bp": 12.7, "fail_lower_bp": 28.1, "z": 1.645}
    days = np.arange(4)
    assert cf.verdict(np.full(3, 1.0), days[:3], rule)["state"] == "件数不足"
    assert cf.verdict(np.array([5.0, 6, 5, 6]), days, rule)["state"] == "合格"
    assert cf.verdict(np.array([50.0, 51, 50, 51]), days, rule)["state"] == "不合格"
    assert cf.verdict(np.array([0.0, 40, 0, 40]), days, rule)["state"] == "確かめられない"


def test_pnl_power_rises_with_horizon_and_is_small_without_edge():
    rng = np.random.default_rng(1)
    day_sum = np.where(rng.random(1000) < 0.1, rng.normal(30, 100, 1000), 0.0)
    count = (day_sum != 0).astype(int)
    short = cf.pnl_power(day_sum, count, horizon=100, shift_bp=0.0, draws=800, seed=0)
    long = cf.pnl_power(day_sum, count, horizon=1000, shift_bp=0.0, draws=800, seed=0)
    null = cf.pnl_power(
        day_sum, count, horizon=1000, shift_bp=-day_sum.sum() / count.sum(), draws=800, seed=0
    )
    assert long["pass_chance"] > short["pass_chance"]
    assert null["pass_chance"] < 0.12


def test_thresholds_use_nonzero_training_scores():
    score = np.r_[np.zeros(1000), np.linspace(-0.2, 0.2, 401)]
    low, high = cf.thresholds(score, 0.05)
    assert low == pytest.approx(np.percentile(score[score != 0], 2))
    assert high == pytest.approx(np.percentile(score[score != 0], 98))
    # R38と同じ丸め: 0.05の半分は2%と98%になる


def test_signals_exclude_zero_and_inside():
    score = np.array([0.0, -0.3, 0.1, 0.3, np.nan])
    assert cf.sides(score, -0.2, 0.2).tolist() == [0, -1, 0, 1, 0]
