import datetime as dt

import numpy as np
import pytest

from fx_trader.predict.carry_forward import rate_diff_on
from fx_trader.predict.fx_factors import (
    Panel,
    backtest,
    build_panel,
    excess_returns,
    monthly_usable,
    publication_lags,
    rank_weights,
    rebalance_rows,
    signals,
    stats,
)


def _panel(days=400, n=6, seed=0):
    rng = np.random.default_rng(seed)
    start = dt.date(2010, 1, 4)
    all_days = [start + dt.timedelta(days=i) for i in range(int(days * 1.5))]
    bdays = [d for d in all_days if d.weekday() < 5][:days]
    spot = np.exp(np.cumsum(rng.normal(0, 0.005, (days, n)), axis=0))
    rate = np.tile(np.linspace(0.0, 0.05, n), (days, 1))
    usd = np.full(days, 0.01)
    return Panel(bdays, tuple(f"C{i}" for i in range(n)), spot, rate, usd, rate, usd)


def test_monthly_value_is_used_from_next_month():
    days = [dt.date(2024, 1, 31), dt.date(2024, 2, 1), dt.date(2024, 3, 1)]
    out = monthly_usable([dt.date(2024, 1, 1), dt.date(2024, 2, 1)], np.array([1.0, 2.0]), days)
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(0.01) and out[2] == pytest.approx(0.02)


def test_excess_return_adds_rate_difference():
    p = _panel(days=10)
    r = excess_returns(p)
    gap = (p.days[1] - p.days[0]).days
    expected = p.spot[1] / p.spot[0] - 1 + (p.rate[0] - 0.01) * gap / 365
    assert np.allclose(r[1], expected)


def test_rank_weights_and_carry_pick():
    w = rank_weights(np.array([0.1, 0.5, -0.2, 0.3]), 1)
    assert w.tolist() == [0.0, 1.0, -1.0, 0.0]
    assert not rank_weights(np.array([np.nan, 1.0, 2.0, 3.0]), 1).any()
    p = _panel()
    row = int(rebalance_rows(p.days)[3])
    found = signals(p, excess_returns(p), row, 63, (0.5, 0.8))
    # 金利の最も高い通貨が、キャリーの最上位
    assert np.argmax(found["carry"]) == len(p.names) - 1


def test_signals_do_not_use_the_rebalance_day_or_later():
    p = _panel()
    r = excess_returns(p)
    row = int(rebalance_rows(p.days)[5])
    before = signals(p, r, row, 63, (0.5, 0.8))
    spot = p.spot.copy()
    spot[row:] *= 3.0
    changed = Panel(p.days, p.names, spot, p.rate, p.usd_rate, p.known_rate, p.known_usd_rate)
    after = signals(changed, excess_returns(changed), row, 63, (0.5, 0.8))
    for name in before:
        assert np.allclose(before[name], after[name], equal_nan=True)


def test_backtest_costs_and_stats():
    p = _panel()
    out = backtest(p, 2, 63, (0.5, 0.8), np.full(len(p.names), 1.0), 0.005)
    rows = rebalance_rows(p.days)
    # 組み替えの日は売買の費用が乗る
    first = int(rows[0])
    assert out.cost["carry"][first] >= 4 * 0.5 / 1e4
    assert set(out.pnl) == {"carry", "momentum", "value", "combo"}
    s = stats(out.pnl["carry"], out.cost["carry"])
    assert s["days"] > 100 and s["annual_cost"] > 0


def test_publication_lag_delays_by_months_across_year_end():
    days = [dt.date(2024, 2, 29), dt.date(2024, 3, 1), dt.date(2024, 4, 1)]
    dates = [dt.date(2023, 11, 1), dt.date(2023, 12, 1)]
    out = monthly_usable(dates, np.array([1.0, 2.0]), days, lag_months=3)
    assert np.isnan(out[0])  # 2023年11月の値は、翌月+3か月の2024年3月から
    assert out[1] == pytest.approx(0.01) and out[2] == pytest.approx(0.02)


def test_panel_delays_only_the_decision_rate():
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(200)]
    spot = (days, np.ones(len(days)), True)
    months = [dt.date(2023, m, 1) for m in range(8, 13)] + [
        dt.date(2024, m, 1) for m in range(1, 7)
    ]
    series = (months, np.arange(1.0, len(months) + 1))
    p = build_panel({"A": spot}, {"A": series}, series, days[0], days[-1], {"A": 2, "USD": 1})
    i = p.days.index(dt.date(2024, 3, 1))
    assert p.rate[i, 0] == pytest.approx(0.07)  # 2024年2月の値(持ち越しは遅らせない)
    assert p.known_rate[i, 0] == pytest.approx(0.05)  # 2023年12月の値
    assert p.known_usd_rate[i] == pytest.approx(0.06)
    found = signals(p, excess_returns(p), i + 1, 5, (0.1, 0.2))
    assert found["carry"][0] == pytest.approx(0.05 - 0.06)


def test_forward_record_adds_no_extra_lag():
    # 前向きの記録はDBにある公表済みの値だけを読むので、遅れを重ねない
    rates = {c: ([dt.date(2024, 1, 1)], np.array([v])) for c, v in (("MXN", 9.0), ("JPY", 1.0))}
    assert rate_diff_on(rates, dt.date(2024, 2, 1)) == pytest.approx(0.08)


def test_ranking_ignores_the_actual_rate_that_is_not_yet_public():
    # 順位は公表の遅れの後の金利(known_rate)だけで作る
    # 実際の金利(rate)が未来に動いても順位は変わらない
    p = _panel()
    row = int(rebalance_rows(p.days)[4])
    later = p.rate.copy()
    later[row - 2, 0] = 5.0  # 順位の日に使われる1日前の、通貨C0の実際の金利だけを大きく動かす
    shifted = Panel(p.days, p.names, p.spot, later, p.usd_rate, p.known_rate, p.known_usd_rate)
    cost = np.full(len(p.names), 1.0)
    base = backtest(p, 2, 63, (0.5, 0.8), cost, 0.005)
    moved = backtest(shifted, 2, 63, (0.5, 0.8), cost, 0.005)
    for name in base.weights:
        assert np.array_equal(base.weights[name], moved.weights[name]), name


def test_negative_publication_lag_is_rejected(tmp_path):
    days = [dt.date(2024, 1, 31), dt.date(2024, 2, 1)]
    with pytest.raises(ValueError):
        monthly_usable([dt.date(2024, 1, 1)], np.array([1.0]), days, lag_months=-1)
    cfg = tmp_path / "lag.toml"
    cfg.write_text("default_months = -1\n[series]\nA = 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        publication_lags(cfg, {"X": "B"})
    cfg.write_text("default_months = 1\n[series]\nA = -2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        publication_lags(cfg, {"A": "A"})
