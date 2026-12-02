import sqlite3
from datetime import date

import pytest

from fx_trader.predict.backtest import Carry, rate_carry_table
from fx_trader.predict.carry import day_of


def _rates_db(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE series (source TEXT, series_id TEXT, date TEXT, value REAL)")
    rows = []
    for month in range(1, 7):
        day = f"2024-{month:02d}-01"
        # 米国は5%、日本は0%。4月から日本が1%
        rows.append(("fred", "IRSTCI01USM156N", day, 5.0))
        rows.append(("fred", "IRSTCI01JPM156N", day, 1.0 if month >= 4 else 0.0))
    conn.executemany("INSERT INTO series VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def test_rate_table_uses_previous_month_and_signs(tmp_path):
    path = tmp_path / "external.sqlite3"
    _rates_db(path)
    table = rate_carry_table(str(path), "USD_JPY", 0.005)
    starts = [row[0] for row in table]
    # 1月の値は2月から使う
    assert starts[0] == day_of(date(2024, 2, 1))
    by_day = {row[0]: row[1:] for row in table}
    buy, sell = by_day[day_of(date(2024, 2, 1))]
    # 差5%: 買いは受け取り(負の費用)、売りは支払い
    assert buy == pytest.approx((0.005 - 0.05) / 365)
    assert sell == pytest.approx((0.005 + 0.05) / 365)
    # 4月の値(日本1%)は5月から使う
    assert by_day[day_of(date(2024, 5, 1))][0] == pytest.approx((0.005 - 0.04) / 365)
    assert by_day[day_of(date(2024, 4, 1))][0] == pytest.approx((0.005 - 0.05) / 365)


def test_instrument_falls_back_to_fixed_rates(tmp_path):
    path = tmp_path / "external.sqlite3"
    _rates_db(path)
    carry = Carry(
        {"*": {"buy": 0.0003, "sell": 0.0003}, "USD_JPY": {"buy": 0.0, "sell": 0.0003}},
        3,
        False,
        rates_path=str(path),
    )
    usd = carry.instrument("gmo_fx", "USD_JPY")
    # 表の前の日は固定の値。表の中は金利差
    assert usd.rate_on(-1, day_of(date(2024, 1, 15))) == 0.0003
    assert usd.rate_on(1, day_of(date(2024, 3, 15))) == pytest.approx((0.005 - 0.05) / 365)
    days = [(day_of(date(2024, 3, 13)), 1), (day_of(date(2024, 3, 14)), 3)]
    assert usd.total(1, days) == pytest.approx(4 * (0.005 - 0.05) / 365)
    # 金利の無い通貨は固定の値だけ
    assert carry.instrument("gmo_fx", "TRY_JPY").table == ()
