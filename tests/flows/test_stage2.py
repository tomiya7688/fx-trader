import datetime as dt

import numpy as np
import pytest

from fx_trader.flows.prices import MIN_MS, Quotes
from fx_trader.flows.stage2 import (
    month_end_days,
    month_end_hedge_signals,
    month_to_date,
    release_drift_signals,
    signal_trades,
    tokyo_fade_signals,
)

_T0 = 1_700_000_040_000 // MIN_MS * MIN_MS


def _quotes(mids, spread=0.02, start=_T0):
    mids = np.asarray(mids, dtype=np.float64)
    ts = start + np.arange(mids.size, dtype=np.int64) * MIN_MS
    return Quotes(ts, mids - spread / 2, mids + spread / 2)


def test_signal_trades_decomposes_costs():
    q = _quotes([100.0, 100.0, 101.0])
    out = signal_trades(
        q,
        np.array([1, 2, 3]),
        np.array([_T0, _T0, _T0]),
        np.array([_T0 + 2 * MIN_MS] * 3),
        np.array([1, -1, 0]),
        fee_bp=0.2,
    )
    assert out.day.tolist() == [1, 2]
    assert out.gross[0] == pytest.approx(100.0)
    # 差し引き = 粗利 - 価格差 - 手数料
    assert np.allclose(out.net, out.gross - out.spread - out.fee)
    assert out.net[1] < 0 < out.net[0]


def test_month_end_days_skip_weekend_and_uk_holiday():
    days = month_end_days(dt.date(2024, 3, 1), dt.date(2024, 7, 1))
    # 2024-03-31は日曜、29日は聖金曜日(英国の祝日)。28日になる
    assert days[0] == dt.date(2024, 3, 28)
    assert days[1] == dt.date(2024, 4, 30)
    assert days[2] == dt.date(2024, 5, 31)
    assert days[3] == dt.date(2024, 6, 28)


def test_month_to_date_ignores_same_day_close():
    dates = [dt.date(2024, 4, 30), dt.date(2024, 5, 29), dt.date(2024, 5, 30), dt.date(2024, 5, 31)]
    closes = np.array([100.0, 110.0, 120.0, 999.0])
    assert month_to_date(dates, closes, dt.date(2024, 5, 31)) == pytest.approx(0.2)


def test_month_end_hedge_direction():
    day = dt.date(2024, 5, 31)
    us = ([dt.date(2024, 4, 30), dt.date(2024, 5, 30)], np.array([100.0, 105.0]))
    jp = ([dt.date(2024, 4, 30), dt.date(2024, 5, 30)], np.array([100.0, 101.0]))
    # 米国株が上回る: ドル売り。USD_JPYは売り、EUR_USDは買い
    assert month_end_hedge_signals([day], us, jp, True)[0].tolist() == [-1]
    assert month_end_hedge_signals([day], us, jp, False)[0].tolist() == [1]


def test_release_drift_does_not_use_prices_after_entry():
    mids = np.full(200, 100.0)
    mids[5:] = 100.5  # 発表(位置4)の後に上がる
    q = _quotes(mids)
    event = np.array([_T0 + 4 * MIN_MS])
    side, entry, leave = release_drift_signals(q, event, 2, 1, 30)
    assert side.tolist() == [1]
    assert entry[0] == _T0 + 7 * MIN_MS and leave[0] == entry[0] + 30 * MIN_MS
    # 入りの後の値を変えても、向きは変わらない
    changed = mids.copy()
    changed[8:] = 50.0
    assert release_drift_signals(_quotes(changed), event, 2, 1, 30)[0].tolist() == [1]
    # 動きがスプレッド以下なら建てない
    flat = release_drift_signals(_quotes(np.full(200, 100.0)), event, 2, 1, 30)[0]
    assert flat.tolist() == [0]


def test_tokyo_fade_uses_only_past_days():
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(5)]
    start = int(dt.datetime(2024, 1, 1, 0, 0, tzinfo=dt.UTC).timestamp() * 1000)
    n = 5 * 1440
    mids = np.full(n, 1.1)
    # 足は日本時間0時から。各日の日本時間12:00以降を上げる。4日目だけ大きく上げる
    for i, size in enumerate([0.0001, 0.0001, 0.0001, 0.001, 0.0001]):
        mids[i * 1440 + 12 * 60 : (i + 1) * 1440] += size
    q = _quotes(mids, spread=0.00001, start=start - 9 * 60 * MIN_MS)
    side, entry, leave, move = tokyo_fade_signals(
        q, days, "09:00", "12:00", "12:01", "15:00", 2, set()
    )
    # 最初の2日は基準が無い。4日目(大きい上げ)は売り
    assert side[:2].tolist() == [0, 0]
    assert side[3] == -1
    # 建てない日の集合
    skip = tokyo_fade_signals(q, days, "09:00", "12:00", "12:01", "15:00", 2, {days[3]})[0]
    assert skip[3] == 0
