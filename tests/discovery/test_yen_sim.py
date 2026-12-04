"""yen_sim(資本に応じて建てる円の模擬)の検査。上限・複利・順序・最小注文。"""

import pandas as pd
import pytest

from fx_trader.discovery.yen_sim import calibrate_fraction, simulate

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
