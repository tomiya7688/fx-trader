"""レバレッジと現物の差の読み方を、合成した価格で確かめます。"""

import datetime as dt
import sqlite3

import numpy as np
import pytest

from fx_trader.flows import rollover
from fx_trader.flows.calendar import local_ms
from fx_trader.flows.prices import MIN_MS, Quotes
from fx_trader.flows.windows import Rule, trades


# {
#   "責務": {"_minutes": "開始から指定の分数の、1分ごとの時刻を作る"},
#   "引数": {"count": "分数"},
#   "戻り値": {"ts": "時刻の列"}
# }
def _minutes(count: int) -> np.ndarray:
    start = int(dt.datetime(2024, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    return start + np.arange(count, dtype=np.int64) * MIN_MS


# {
#   "責務": {"test_load_trades_keeps_minute_opens": "始値を時刻の順に読み、控えも同じになる"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_load_trades_keeps_minute_opens(tmp_path):
    db = tmp_path / "p.sqlite3"
    link = sqlite3.connect(db)
    link.execute(
        "CREATE TABLE bars (source TEXT, symbol TEXT, timeframe TEXT, start_ms INTEGER, "
        "price_type TEXT, open TEXT)"
    )
    for at, price in ((120_000, "102"), (60_000, "101"), (180_000, "103")):
        link.execute("INSERT INTO bars VALUES ('x','A','1m',?,'trade',?)", (at, price))
    link.execute("INSERT INTO bars VALUES ('x','A','1m',60000,'bid','9')")
    link.commit()
    link.close()
    first = rollover.load_trades(db, "x", "A", 0, 180_000, tmp_path / "c")
    again = rollover.load_trades(db, "x", "A", 0, 180_000, tmp_path / "c")
    assert first[0].tolist() == [60_000, 120_000]
    assert first[1].tolist() == [101.0, 102.0]
    assert again[1].tolist() == first[1].tolist()


# {
#   "責務": {"test_cost_is_charged_once_per_round_trip": "動かない値では、往復の費用だけ負ける"},
#   "引数": {},
#   "戻り値": []
# }
def test_cost_is_charged_once_per_round_trip():
    ts = _minutes(3 * 1440)
    quotes = rollover.with_cost(ts, np.full(ts.size, 100.0), 4.0)
    rule = Rule("r", "06:00", "Asia/Tokyo", -60, -1, -1)
    done = trades(quotes, rule, [dt.date(2024, 1, 2)])
    assert done.gross[0] == pytest.approx(0.0)
    assert done.net[0] == pytest.approx(-4.0, abs=0.01)


# {
#   "責務": {"test_basis_uses_recent_spot_only": "現物は直前3分以内の値だけを使い、古ければ除く"},
#   "引数": {},
#   "戻り値": []
# }
def test_basis_uses_recent_spot_only():
    ts = _minutes(10)
    lev = (ts, np.linspace(101.0, 102.0, 10))
    spot_ts = ts[[0, 1]]
    found = rollover.basis(lev, (spot_ts, np.array([100.0, 100.0])), max_stale_min=3)
    assert found.ts.tolist() == ts[:5].tolist()
    assert found.mid[0] == pytest.approx(1.01)


# {
#   "責務": {"test_premium_ignores_later_days": "上乗せは、前の日までの同じ時刻だけを基準にする"},
#   "引数": {},
#   "戻り値": []
# }
def test_premium_ignores_later_days():
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=k) for k in range(1, 41)]
    times = local_ms(days, "05:00", "Asia/Tokyo")
    value = np.ones(times.size)
    value[34] = 1.001
    value[35:] = 2.0
    source = Quotes(times, value, value)
    found = rollover.premium(source, times, lookback=30, need=20)
    assert np.isnan(found[:20]).all()
    assert found[34] == pytest.approx(10.0)
