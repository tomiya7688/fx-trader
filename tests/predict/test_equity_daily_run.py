"""株・ETFの日足の物差し(scripts/research/equity_daily_run.py)の検査。

確かめること: 保留期間を読まないこと、特徴が未来を使わないこと、単元で買えない時は建てないこと、費用の式。
"""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "equity_daily_run.py"
_SPEC = importlib.util.spec_from_file_location("equity_daily_run", _SCRIPT)
edr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(edr)

JP = {
    "currency": "JPY",
    "lot": 100,
    "fee_per_side": 0.0005,
    "fx_per_side": 0.0,
    "spread_rate": 0.0003,
}
US = {
    "currency": "USD",
    "lot": 1,
    "fee_per_side": 0.00495,
    "fx_per_side": 0.0017,
    "spread_rate": 0.0002,
}


# {"責務": "往復の費用の式が設計書の値と一致することを確かめる", "処理": "日本と米国の費用を計算して比べる", "引数": [], "戻り値": []}
def test_round_trip_cost_matches_design_values():
    assert edr.round_trip_cost(JP) == pytest.approx(0.0013)
    assert edr.round_trip_cost(US) == pytest.approx(0.0135)


# {"責務": "単元の値段が割り当てを超える時は建てないことを確かめる", "処理": "10万円の割り当てで、1単元が買えない例と買える例を試す", "引数": [], "戻り値": []}
def test_simulate_trade_skips_when_lot_not_affordable():
    traded, *_ = edr.simulate_trade(
        JP, open_px=3116.0, close_px=3200.0, alloc_jpy=100_000, fx_in=1.0, fx_out=1.0, lot=100.0
    )
    assert traded is False
    traded, shares, notional, gross, net = edr.simulate_trade(
        JP, open_px=432.0, close_px=440.0, alloc_jpy=100_000, fx_in=1.0, fx_out=1.0, lot=100.0
    )
    # 432円×100株=43,200円なので、10万円では2単元(200株)まで買える
    assert traded and shares == 200
    assert notional == pytest.approx(86_400.0)
    assert gross == pytest.approx(1_600.0)
    assert net == pytest.approx(gross - notional * 0.0013)


# {"責務": "特徴と当日の値動きが、日tより後の値に影響されないことを確かめる", "処理": "後ろの値を変えても日tまでの特徴と荒さが変わらないことを比べる", "引数": [], "戻り値": []}
def test_features_do_not_use_future_prices():
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80)))
    opens = closes * np.exp(rng.normal(0, 0.005, 80))
    features, trade_ret, magnitude = edr.build_features(opens, closes)
    changed_c, changed_o = closes.copy(), opens.copy()
    changed_c[60:] *= 1.5
    changed_o[60:] *= 0.5
    features2, _, magnitude2 = edr.build_features(changed_o, changed_c)
    np.testing.assert_allclose(features[:60], features2[:60], equal_nan=True)
    np.testing.assert_allclose(magnitude[:60], magnitude2[:60], equal_nan=True)


# {"責務": "歩進の予想が、検証の開始より前の行だけで学ぶことを確かめる", "処理": "検証の開始より前の予想はNaN、検証の中の予想は確率になることを見る", "引数": [], "戻り値": []}
def test_walk_forward_starts_after_training_window():
    rng = np.random.default_rng(2)
    n = 900
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    opens = closes * np.exp(rng.normal(0, 0.005, n))
    features, trade_ret, _ = edr.build_features(opens, closes)
    prob = edr.walk_forward(features, trade_ret, train_days=730, block_days=90)
    start = edr.WARMUP + 730 + 1
    assert np.isnan(prob[:start]).all()
    assert not np.isnan(prob[start])
    assert ((prob[start:-1] >= 0) & (prob[start:-1] <= 1)).all()


# {"責務": "保留期間の日付が読み込みから外れることを確かめる", "処理": "一時的なsqliteに終わりの後の行を入れ、load_dailyが読まないことを見る", "引数": ["tmp_path"], "戻り値": []}
def test_load_daily_excludes_holdout(tmp_path: Path):
    db = tmp_path / "yahoo.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE bars (source TEXT, symbol TEXT, timeframe TEXT, start_ms INTEGER, price_type TEXT, "
        "open TEXT, high TEXT, low TEXT, close TEXT, volume TEXT, origin TEXT, origin_rank INTEGER)"
    )
    rows = [
        (
            "yahoo_1d",
            "SPY",
            "1m",
            edr.day_ms("2026-08-27") + 14 * 3600_000 + 1800_000,
            "trade",
            "1",
            "1",
            "1",
            "1",
        ),
        (
            "yahoo_1d",
            "SPY",
            "1m",
            edr.day_ms("2026-08-28") + 14 * 3600_000 + 1800_000,
            "trade",
            "2",
            "2",
            "2",
            "2",
        ),
        (
            "yahoo_1d",
            "SPY",
            "1m",
            edr.day_ms("2026-08-31") + 14 * 3600_000 + 1800_000,
            "trade",
            "9",
            "9",
            "9",
            "9",
        ),
    ]
    con.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?,NULL,'x',1)", rows)
    con.commit()
    con.close()
    days, opens, closes = edr.load_daily(db, "SPY", "2026-08-01", "2026-08-29")
    assert days == ["2026-08-27", "2026-08-28"]
    assert list(closes) == [1.0, 2.0]


# {"責務": "保留期間の行がある時、日付順で最後の検証の日を越えないことを確かめる", "処理": "為替の最新値は日付以前の値だけを返すことを見る", "引数": [], "戻り値": []}
def test_usdjpy_on_uses_latest_value_not_after_day():
    days = ["2026-08-26", "2026-08-28"]
    values = np.array([150.0, 151.0])
    assert edr.usdjpy_on(days, values, "2026-08-27") == 150.0
    assert edr.usdjpy_on(days, values, "2026-08-28") == 151.0
