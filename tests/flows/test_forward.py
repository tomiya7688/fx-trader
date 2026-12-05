"""固定した決まりを、秒の気配の記録で前向きに確かめる部品のテストです。"""

import dataclasses
import datetime as dt
import sqlite3

import numpy as np
import pytest

from fx_trader.flows import calendar, forward

SPEC = forward.Frozen(
    name="settle_fix_sell",
    registered=dt.date(2026, 12, 1),
    pairs=("USD_JPY", "EUR_JPY"),
    anchor="09:55",
    tz="Asia/Tokyo",
    entry_s=0,
    exit_s=900,
    side=-1,
    days="settlement",
    fee_bp=0.2,
    latencies_ms=(0, 2000),
)


def make_db(path, rows):
    link = sqlite3.connect(path)
    link.execute(
        "CREATE TABLE quotes (source TEXT, symbol TEXT, ts_ms INTEGER, bid TEXT, ask TEXT, "
        "PRIMARY KEY (source, symbol, ts_ms)) WITHOUT ROWID"
    )
    link.executemany("INSERT INTO quotes VALUES ('gmo_fx', ?, ?, ?, ?)", rows)
    link.commit()
    link.close()


def at(day: dt.date, clock: str) -> int:
    return int(calendar.local_ms([day], clock, "Asia/Tokyo")[0])


def test_fill_uses_the_quote_standing_at_send_time(tmp_path):
    day = dt.date(2026, 12, 4)
    start = at(day, "09:55")
    rows = [
        ("USD_JPY", start - 500, "150.00", "150.01"),
        ("USD_JPY", start + 1500, "149.90", "149.91"),
        ("USD_JPY", start + 900_000 - 200, "149.80", "149.81"),
    ]
    make_db(tmp_path / "q.sqlite3", rows)
    found = forward.evaluate(tmp_path / "q.sqlite3", SPEC, until=day)
    by_latency = {(r["pair"], r["latency_ms"]): r for r in found}
    # 遅れ0は9:55より前の最後の気配、遅れ2秒は1.5秒後の気配で売ります
    assert np.isclose(by_latency["USD_JPY", 0]["net_bp"], (150.00 / 149.81 - 1) * 1e4 - 0.4)
    assert np.isclose(by_latency["USD_JPY", 2000]["net_bp"], (149.90 / 149.81 - 1) * 1e4 - 0.4)
    # 信号の時点の気配で約定した場合との差が、遅れで増える滑りです
    late = by_latency["USD_JPY", 2000]
    assert np.isclose(late["slip_bp"], (150.00 / 149.81 - 149.90 / 149.81) * 1e4)
    assert np.isclose(late["exec_cost_bp"], (150.005 / 149.805 - 149.90 / 149.81) * 1e4)
    now = by_latency["USD_JPY", 0]
    assert now["slip_bp"] == 0
    assert np.isclose(now["exec_cost_bp"], now["spread_cost_bp"])
    # 記録の無い組は結果にしません
    assert ("EUR_JPY", 0) not in by_latency


def test_only_settlement_days_from_registration(tmp_path):
    rows = []
    for day in (dt.date(2026, 11, 30), dt.date(2026, 12, 3), dt.date(2026, 12, 4)):
        start = at(day, "09:55")
        rows += [("USD_JPY", start - 100, "150.0", "150.01")]
        rows += [("USD_JPY", start + 900_000 - 100, "149.9", "149.91")]
    make_db(tmp_path / "q.sqlite3", rows)
    found = forward.evaluate(tmp_path / "q.sqlite3", SPEC, until=dt.date(2026, 12, 4))
    # 11月30日は登録より前、12月3日は決済日でない日です。12月5日は土曜日なので4日です
    assert {r["day"] for r in found} == {"2026-12-04"}


def test_stale_quotes_are_not_filled(tmp_path):
    day = dt.date(2026, 12, 4)
    start = at(day, "09:55")
    rows = [
        ("USD_JPY", start - 60_000, "150.0", "150.01"),
        ("USD_JPY", start + 900_000, "149.9", "149.91"),
    ]
    make_db(tmp_path / "q.sqlite3", rows)
    assert forward.evaluate(tmp_path / "q.sqlite3", SPEC, until=day) == []


def test_broken_quotes_are_not_filled(tmp_path):
    day = dt.date(2026, 12, 4)
    start = at(day, "09:55")
    rows = [
        ("USD_JPY", start - 100, "150.02", "150.01"),  # 買値が売値より高い
        ("EUR_JPY", start - 100, "0", "170.00"),
        ("USD_JPY", start + 900_000 - 100, "149.9", "149.91"),
        ("EUR_JPY", start + 900_000 - 100, "169.9", "169.91"),
    ]
    make_db(tmp_path / "q.sqlite3", rows)
    assert forward.evaluate(tmp_path / "q.sqlite3", SPEC, until=day) == []


def test_gross_and_cost_add_up(tmp_path):
    day = dt.date(2026, 12, 4)
    start = at(day, "09:55")
    rows = [
        ("USD_JPY", start - 100, "150.00", "150.02"),
        ("USD_JPY", start + 900_000 - 100, "149.80", "149.82"),
    ]
    make_db(tmp_path / "q.sqlite3", rows)
    first = forward.evaluate(tmp_path / "q.sqlite3", SPEC, until=day)[0]
    assert np.isclose(first["gross_bp"], (150.01 / 149.81 - 1) * 1e4)
    assert np.isclose(first["net_bp"], first["gross_bp"] - first["spread_cost_bp"] - 0.4)


def test_missing_signal_quote_keeps_the_row_without_slip(tmp_path):
    day = dt.date(2026, 12, 4)
    start = at(day, "09:55")
    rows = [
        ("USD_JPY", start + 1500, "149.90", "149.91"),
        ("USD_JPY", start + 900_000, "149.80", "149.81"),
    ]
    make_db(tmp_path / "q.sqlite3", rows)
    found = forward.evaluate(tmp_path / "q.sqlite3", SPEC, until=day)
    assert [(r["latency_ms"], r["slip_bp"], r["exec_cost_bp"]) for r in found] == [
        (2000, None, None)
    ]


def test_unknown_day_kind_is_rejected():
    with pytest.raises(ValueError):
        forward.target_days(dataclasses.replace(SPEC, days="gotobi"), dt.date(2026, 12, 30))
