# 市場側の場面(market_context)のテスト: 指標日の印、曜日、組み合わせ、整列
import numpy as np

from fx_trader.integration.market_context import (
    align,
    combine_context,
    event_context,
    event_flags,
    rough_context,
    weekday_of,
)
from fx_trader.integration.streams import trading_day


def test_event_flags_day_before_after():
    base = 20000 * 86_400_000
    ts = np.array([base + 12 * 3_600_000])  # UTC正午は、日本時間の21時で同じ取引日
    d0 = int(trading_day(ts)[0])
    days = np.arange(d0 - 2, d0 + 3)
    on, before, after = event_flags(ts, days)
    assert on.tolist() == [False, False, True, False, False]
    assert before.tolist() == [False, True, False, False, False]
    assert after.tolist() == [False, False, False, True, False]
    assert event_context(ts, days).tolist() == [0, 2, 1, 2, 0]


def test_weekday_of_known_dates():
    # 1970-01-01は木曜(3)。2025-06-02(月)の日番号は 20241
    assert weekday_of(np.array([0, 20241, 20247]))[0] == 3
    assert weekday_of(np.array([20241]))[0] == 0
    assert weekday_of(np.array([20247]))[0] == 6


def test_combine_context_unique_and_unknown():
    a = np.array([1, 2, 3, 0, 1])
    b = np.array([0, 1, 1, 1, -1])
    c = combine_context([a, b], [3, 1])
    assert c[4] == 0
    assert len({int(v) for v in c[:4]}) == 4
    assert (c[:4] > 0).all()


def test_align_fills_missing_with_zero():
    out = align(np.array([10, 11, 13]), np.array([1, 2, 3]), np.array([9, 10, 12, 13]))
    assert out.tolist() == [0, 1, 0, 3]


def test_rough_context_levels_use_only_past():
    # 変動が日ごとに大きくなる合成データ: 場面は前日までの値だけで決まる(最初の日々は不明=0)
    n = 288 * 200
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    days, level, label6 = rough_context(2 * 3_600_000 * 0 + 22 * 3_600_000, 300_000, close)
    assert (level[:60] == 0).all()
    assert set(np.unique(level)) <= {0, 1, 2, 3}
    assert len(label6) == len(days)
