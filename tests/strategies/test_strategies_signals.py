import numpy as np
import pytest
from strategies_data import START_MS, cut, flat, walk

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series
from fx_trader.strategies.signals import (
    STRATEGIES,
    StrategySettings,
    direction_now,
    generate_signals,
)

JST_MS = 9 * 3_600_000
DAY_MS = 86_400_000


def local_minutes(series, signals):
    # 合図の足が終わる時刻の、日本時間の0時からの分
    ends = series.ts_ms[[p for p, _ in signals]] + MINUTE_MS + JST_MS
    return set(((ends % DAY_MS) // MINUTE_MS).tolist())


@pytest.mark.parametrize("name", STRATEGIES)
def test_signals_are_valid(name):
    series = walk(8, seed=3)
    signals = generate_signals(name, series, rng=np.random.default_rng(0))
    assert all(0 <= p < len(series.ts_ms) and d in (1, -1) for p, d in signals)
    assert signals == sorted(signals)


@pytest.mark.parametrize("name", [n for n in STRATEGIES if n != "random"])
def test_signals_do_not_look_ahead(name):
    series = walk(8, seed=4)
    size = 5 * 1440 + 777
    full = [s for s in generate_signals(name, series) if s[0] < size - 20]
    short = [s for s in generate_signals(name, cut(series, size)) if s[0] < size - 20]
    assert full == short


def test_random_is_seeded():
    series = walk(6)
    a = generate_signals("random", series, rng=np.random.default_rng(5))
    b = generate_signals("random", series, rng=np.random.default_rng(5))
    c = generate_signals("random", series, rng=np.random.default_rng(6))
    assert a == b
    assert a != c
    assert {d for _, d in a} == {1, -1}


def test_random_needs_rng():
    with pytest.raises(ValueError):
        generate_signals("random", walk(2))


def test_random_rate():
    series = walk(10)
    settings = StrategySettings(step_min=15, random_rate=0.2)
    signals = generate_signals("random", series, settings, rng=np.random.default_rng(1))
    # 15分足は1日に96本
    assert 0.1 < len(signals) / (10 * 96) < 0.3


def test_timed_strategies_fire_at_fixed_time():
    series = walk(6)
    tokyo = generate_signals("tokyo_open", series)
    assert len(tokyo) == 6 and {d for _, d in tokyo} == {1}
    assert local_minutes(series, tokyo) == {9 * 60}
    assert local_minutes(series, generate_signals("europe_open", series)) == {16 * 60}
    assert local_minutes(series, generate_signals("us_open", series)) == {22 * 60}
    assert local_minutes(series, generate_signals("pre_fixing", series)) == {9 * 60 + 30}


def test_gotobi_only_on_multiples_of_five():
    series = walk(10)
    signals = generate_signals("gotobi_open", series)
    ends = series.ts_ms[[p for p, _ in signals]] + MINUTE_MS
    # 日本時間9時は、UTCの0時。日付は2024-01-08からの日数
    days = {int((end - START_MS) // DAY_MS) + 8 for end in ends}
    assert days == {10, 15}


def test_ma_cross_direction_on_trend_change():
    size = 3000
    index = np.arange(size)
    mid = np.where(index < 1500, index * 0.01, 15 - (index - 1500) * 0.01)
    ts = START_MS + index.astype(np.int64) * MINUTE_MS
    series = Series(ts, mid, mid + 0.001, mid - 0.001, mid, np.full(size, 0.01))
    signals = generate_signals("ma_cross", series)
    assert signals
    assert signals[-1][1] == -1
    assert all(p >= 1500 for p, d in signals if d == -1)


def test_rsi_reversal_buys_after_fall():
    size = 2000
    index = np.arange(size)
    mid = 100 - index * 0.01
    ts = START_MS + index.astype(np.int64) * MINUTE_MS
    series = Series(ts, mid, mid + 0.001, mid - 0.001, mid, np.full(size, 0.01))
    signals = generate_signals("rsi_reversal", series)
    assert signals and {d for _, d in signals} == {1}


def test_donchian_breakout_up():
    series = flat(2000, after=[(1500, 105.0)])
    signals = generate_signals("donchian_breakout", series)
    assert [d for _, d in signals] == [1]
    assert 1500 <= signals[0][0] < 1500 + 15


def test_prev_day_breakout_up():
    series = flat(3 * 1440, after=[(2 * 1440, 101.0)])
    signals = generate_signals("prev_day_breakout", series)
    assert signals and signals[0][1] == 1
    assert all(p >= 2 * 1440 - 15 for p, _ in signals)


def test_direction_now():
    series = walk(6)
    ends = series.ts_ms + MINUTE_MS + JST_MS
    nine = np.flatnonzero(ends % DAY_MS == 9 * 3_600_000)
    assert direction_now("tokyo_open", cut(series, int(nine[2]) + 1)) == 1
    assert direction_now("tokyo_open", cut(series, int(nine[2]) + 2)) == 0
    with pytest.raises(ValueError):
        direction_now("unknown", series)
