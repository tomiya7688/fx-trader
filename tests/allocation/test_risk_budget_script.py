"""配分器の測定の道具(scripts/research/risk_budget_run.py)の価格の読み方を確かめます。"""

import importlib.util
import sqlite3
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "risk_budget_run.py"
MIN = 60_000


def _module():
    spec = importlib.util.spec_from_file_location("risk_budget_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _db(path, rows):
    con = sqlite3.connect(path)
    con.execute(
        "create table bars (source text, symbol text, timeframe text, price_type text,"
        " start_ms integer, close real)"
    )
    con.executemany("insert into bars values ('gmo_crypto','BTC','1m','trade',?,?)", rows)
    con.commit()
    con.close()
    return path


def test_last_closed_bar_is_used_and_open_or_stale_bars_are_not(tmp_path):
    db = _db(tmp_path / "bars.sqlite3", [(0, 10.0), (10 * MIN, 11.0), (11 * MIN, 12.0)])
    entry = np.array([30_000, 11 * MIN + 30_000, 12 * MIN, 500 * MIN])
    got = _module().last_closed_prices(db, ["BTC"] * 4, entry, max_age_ms=60 * MIN)
    assert np.isnan(got[0])  # まだ1本も閉じていない
    assert got[1] == 11.0  # 11分の足は開いている途中
    assert got[2] == 12.0
    assert np.isnan(got[3])  # 古すぎる
