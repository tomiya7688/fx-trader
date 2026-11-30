from datetime import UTC, date, datetime, timedelta

import numpy as np

from fx_trader.macro import MacroSpec
from fx_trader.models import to_ms
from fx_trader.predict.macro import make_daily

DAY_MS = 86_400_000


def spec(symbol="^GSPC", name="gspc", **changes):
    values = {
        "zone": "us",
        "close_time": "16:00",
        "lag_days": 0,
        "features": ("1d", "5d"),
    }
    return MacroSpec(symbol, name, **(values | changes))


def weekdays(last, count):
    # 最後の日までの平日を、古い順に返す
    days, day = [], last
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    return days[::-1]


def open_ms(day, hour=14, minute=30):
    # 米国の場が開く時刻(冬は14:30 UTC)。足の開始
    return to_ms(datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC))


def walk_closes(count, seed=3, level=100.0):
    steps = np.random.default_rng(seed).normal(0.0, 0.01, count)
    return level * np.exp(np.cumsum(steps))


def daily(macro_spec, last=date(2026, 3, 2), count=40, seed=3, closes=None, days=None):
    days = days if days is not None else weekdays(last, count)
    closes = walk_closes(len(days), seed) if closes is None else np.asarray(closes, dtype=float)
    starts = np.array([open_ms(day) for day in days], dtype=np.int64)
    return make_daily(macro_spec, starts, closes)
