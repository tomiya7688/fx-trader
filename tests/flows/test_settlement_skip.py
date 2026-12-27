"""決済日の売りを建てない条件の分析の試験。合成の値だけを使います。"""

import datetime as dt
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from fx_trader.flows import calendar
from fx_trader.flows import settlement_skip as sk

DAYS = [dt.date(2025, 1, 6) + dt.timedelta(days=i) for i in range(60)]


# {
#   "責務": {"_opens": "日ごとに中値が少しずつ変わる合成の始値を作る"},
#   "処理": ["固定の種の乱数で中値を作る"],
#   "引数": {"seed": "乱数の種"},
#   "戻り値": {"opens": "組→始値"}
# }
def _opens(seed=1):
    mids = 150 * np.cumprod(1 + np.random.default_rng(seed).normal(0, 0.003, len(DAYS)))
    return {
        "USD_JPY": {(d, sk.ENTRY): (m - 0.01, m + 0.01) for d, m in zip(DAYS, mids, strict=True)}
    }


def test_parts_add_up_to_virtual_account_formula():
    parts = sk.trade_parts((150.00, 150.02), (149.90, 149.94), 250000, 100, 0.00002, 0.5)
    units = 1600
    sold, bought = 150.01 - 0.02, 149.92 + 0.04
    fee = 0.00002 * units * (sold + bought)
    assert parts["net"] == pytest.approx(units * (sold - bought) - fee)
    assert parts["net"] == pytest.approx(sum(parts[k] for k in ("move", "spread", "slip", "fee")))
    assert parts["spread"] == pytest.approx(-units * 0.03)
    assert parts["slip"] == pytest.approx(-units * 0.03)


def test_features_do_not_use_the_day_or_later():
    opens = _opens()
    full = sk.regime_features(opens, DAYS, 5, 20, 250, 10)
    cut = DAYS[40]
    changed = {
        "USD_JPY": {
            k: (v[0] * 1.2, v[1] * 1.2) if k[0] >= cut else v for k, v in opens["USD_JPY"].items()
        }
    }
    again = sk.regime_features(changed, DAYS, 5, 20, 250, 10)
    assert {d: full[d] for d in DAYS[:41]} == {d: again[d] for d in DAYS[:41]}
    assert full[DAYS[41]] != again[DAYS[41]]


def test_skip_flags_trade_when_values_are_missing():
    empty = {"trend": None, "vol": None, "vol_median": None}
    assert sk.skip_flags(None, empty, 0.0) == {"c1": False, "c2": False, "c3": False}
    known = {"trend": 0.01, "vol": 0.001, "vol_median": 0.002}
    assert sk.skip_flags(0.0, known, 0.0) == {"c1": True, "c2": True, "c3": True}


def test_load_opens_reads_only_exact_minutes_before_the_reserved_day(tmp_path):
    day = dt.date(2026, 8, 28)
    ms = int(calendar.local_ms([day], sk.ENTRY, sk.TZ)[0])
    db = tmp_path / "bars.sqlite3"
    with closing(sqlite3.connect(db)) as link:
        link.execute("CREATE TABLE bars(source, symbol, timeframe, price_type, start_ms, open)")
        rows = [("s", "USD_JPY", "1m", side, ms, v) for side, v in (("bid", 1), ("ask", 2))]
        rows.append(("s", "USD_JPY", "1m", "bid", ms + 60_000, 9))
        link.executemany("INSERT INTO bars VALUES(?,?,?,?,?,?)", rows)
        link.commit()
    found = sk.load_opens(db, "s", ["USD_JPY"], [day], (sk.ENTRY,))
    assert found == {"USD_JPY": {(day, sk.ENTRY): (1.0, 2.0)}}
    with pytest.raises(ValueError):
        sk.load_opens(db, "s", ["USD_JPY"], [sk.FIRST_UNREAD], (sk.ENTRY,))


def test_maxt_finds_a_planted_gap_and_not_noise():
    rng = np.random.default_rng(3)
    values = rng.normal(0, 1, 200)
    masks = rng.random((3, 200)) < 0.4
    values[masks[0]] -= 1.5
    p = sk.shift_maxt([values], [masks], 500, 1)["p"]
    assert p[0] < 0.01
    assert min(p[1:]) > 0.05


def test_selection_needs_every_gate():
    good = {
        "days": 100,
        "skip_days": 40,
        "skipped_total_jpy": -1.0,
        "kept_mean_jpy": 2.0,
        "skipped_mean_jpy": -1.0,
    }
    rows = {"c1": good, "c2": {**good, "skipped_total_jpy": 1.0}, "c3": {**good, "skip_days": 5}}
    p = {"c1": 0.04, "c2": 0.01, "c3": 0.01}
    assert sk.select_candidate(rows, rows, p, 0.05, 20)["selected"] == "c1"
    assert sk.select_candidate(rows, rows, {**p, "c1": 0.06}, 0.05, 20)["selected"] is None


def test_gap_ci_is_none_without_both_sides():
    values = np.arange(10.0)
    assert sk.gap_ci(values, np.zeros(10, dtype=bool), 3, 100, 1) is None
    low, high = sk.gap_ci(values, values < 5, 3, 200, 1)
    assert low <= 5 <= high
