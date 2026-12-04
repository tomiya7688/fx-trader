"""yen_sim(資本に応じて建てる円の模擬)の検査。上限・複利・順序・最小注文。"""

import pandas as pd
import pytest

from fx_trader.discovery.yen_sim import calibrate_fraction, simulate, trailing_fraction

HOUR = 3_600_000


def _trades(rows):
    return pd.DataFrame(rows, columns=["ts", "hold_ms", "net", "cost_bp", "min_jpy"])


def test_compounds_on_realized_equity():
    t = _trades([(0, HOUR, 100.0, 0.0, 0.0), (2 * HOUR, HOUR, 100.0, 0.0, 0.0)])
    r = simulate(t, fraction=1.0, lev=2.0, capital=100_000.0)
    assert r["final"] == pytest.approx(100_000 * 1.01 * 1.01)


def test_cap_skips_trades_over_leverage():
    t = _trades([(0, HOUR, 100.0, 0.0, 0.0)] * 3)
    r = simulate(t, fraction=1.0, lev=2.0, capital=100_000.0)
    assert (r["taken"], r["skipped_cap"]) == (2, 1)


def test_exit_at_same_time_frees_room_first():
    t = _trades([(0, HOUR, 0.0, 0.0, 0.0), (HOUR, HOUR, 0.0, 0.0, 0.0)])
    r = simulate(t, fraction=2.0, lev=2.0, capital=100_000.0)
    assert r["taken"] == 2


def test_extra_cost_and_min_order():
    t = _trades([(0, HOUR, 100.0, 40.0, 0.0), (2 * HOUR, HOUR, 100.0, 0.0, 30_000.0)])
    r = simulate(t, fraction=0.1, lev=2.0, capital=100_000.0)
    assert (r["taken"], r["skipped_min"]) == (1, 1)
    assert r["final"] == pytest.approx(100_000 + 10_000 * 0.006)


def test_fraction_uses_only_calibration_rows():
    early = _trades([(0, HOUR, 0.0, 0.0, 0.0)] * 4)
    f = calibrate_fraction(early, lev=2.0)
    assert f == pytest.approx(0.5)
    with pytest.raises(ValueError):
        calibrate_fraction(early.iloc[:0], lev=2.0)


def test_rejects_invalid_rows():
    for bad in ([(0, -1, 0.0, 0.0, 0.0)], [(0, HOUR, float("nan"), 0.0, 0.0)]):
        with pytest.raises(ValueError):
            simulate(_trades(bad), fraction=0.1, lev=2.0, capital=100_000.0)
    with pytest.raises(ValueError):
        calibrate_fraction(_trades([(0, -1, 0.0, 0.0, 0.0)]), lev=2.0)


def test_reports_exposure_above_cap_after_loss():
    # 保有中の建玉は、別の取引の損で資本が減っても縮めないので、上限を超えて残る
    t = _trades([(0, 3 * HOUR, 0.0, 0.0, 0.0), (0, HOUR, -6000.0, 0.0, 0.0)])
    r = simulate(t, fraction=1.0, lev=2.0, capital=100_000.0)
    assert r["max_exposure"] == pytest.approx(2.0)
    assert r["max_exposure_after_loss"] > 2.0


def test_no_new_entry_while_over_cap_and_infinite_inputs_rejected():
    t = _trades(
        [
            (0, 3 * HOUR, 0.0, 0.0, 0.0),
            (0, HOUR, -6000.0, 0.0, 0.0),
            (2 * HOUR, HOUR, 0.0, 0.0, 0.0),
        ]
    )
    r = simulate(t, fraction=1.0, lev=2.0, capital=100_000.0)
    assert (r["taken"], r["skipped_cap"]) == (2, 1)
    with pytest.raises(ValueError):
        simulate(t, fraction=float("inf"), lev=2.0, capital=100_000.0)


DAY = 24 * HOUR


def _at(day, n, hold=HOUR):
    start = pd.Timestamp(day, tz="UTC").value // 10**6
    return [(start, hold, 0.0, 0.0, 0.0)] * n


def test_trailing_fraction_uses_only_trades_closed_before_the_month():
    t = _trades(
        _at("2025-01-10", 4)
        + _at("2025-01-31 23:30", 8)  # 月をまたいで終わるので2月の較正に入れない
        + _at("2025-02-10", 10)
        + _at("2025-03-10", 1)
    )
    f = trailing_fraction(t, lev=2.0, window_days=40)
    assert pd.isna(f[:12]).all()  # 1月は過去がない
    assert f[12] == pytest.approx(2.0 / 4)
    assert f[-1] == pytest.approx(2.0 / 10)
    changed = pd.concat([t, _trades(_at("2025-03-20", 50))], ignore_index=True)
    assert trailing_fraction(changed, lev=2.0, window_days=40)[: len(t)][12:] == pytest.approx(
        f[12:]
    )


def test_simulate_takes_a_fraction_per_trade():
    t = _trades([(0, HOUR, 100.0, 0.0, 0.0), (2 * HOUR, HOUR, 100.0, 0.0, 0.0)])
    t["share"] = [1.0, 0.5]
    r = simulate(t, fraction="share", lev=2.0, capital=100_000.0)
    assert r["final"] == pytest.approx(100_000 * 1.01 * 1.005)
    t["share"] = [1.0, float("nan")]
    with pytest.raises(ValueError):
        simulate(t, fraction="share", lev=2.0, capital=100_000.0)
