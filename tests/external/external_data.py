import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series

DAY_MS = 86_400_000
# 2024-01-08 00:00 UTC(月曜日)
START_MS = 1_704_672_000_000
NAMES = ("ts_ms", "open", "high", "low", "close", "spread")


# {
#   "責務": {"walk": "欠けのない1分足の、合成のランダムウォークを作る"},
#   "引数": {"days": "日数", "seed": "乱数の種", "drift": "1分の平均変化", "step": "動き"},
#   "戻り値": {"series": "中値の足。スプレッドは0.01"}
# }
def walk(days=6, seed=1, drift=0.0, step=0.02, start=START_MS):
    rng = np.random.default_rng(seed)
    size = days * 1440
    ts = start + np.arange(size, dtype=np.int64) * MINUTE_MS
    close = 100.0 + np.cumsum(rng.normal(drift, step, size))
    open_ = np.concatenate([[100.0], close[:-1]])
    wiggle = np.abs(rng.normal(0, step / 2, size))
    high = np.maximum(open_, close) + wiggle
    low = np.minimum(open_, close) - wiggle
    return Series(ts, open_, high, low, close, np.full(size, 0.01))


# {
#   "責務": {"bars_of": "指定の始値、高値、安値、終値から、足の列を作る"},
#   "引数": {"o": "始値", "h": "高値", "low": "安値", "c": "終値", "step_min": "足の分"},
#   "戻り値": {"series": "足"}
# }
def bars_of(o, h, low, c, step_min=15):
    size = len(c)
    ts = START_MS + np.arange(size, dtype=np.int64) * step_min * MINUTE_MS
    return Series(
        ts,
        np.asarray(o, float),
        np.asarray(h, float),
        np.asarray(low, float),
        np.asarray(c, float),
        np.full(size, 0.01),
    )


# {
#   "責務": {"cut": "系列の先頭からn本だけを返す"},
#   "引数": {"series": "足", "size": "本数"},
#   "戻り値": {"part": "短くした足"}
# }
def cut(series, size):
    return Series(*(getattr(series, name)[:size] for name in NAMES))


# {
#   "責務": {"without": "系列から、指定の位置の足を除く(欠けを作る)"},
#   "引数": {"series": "足", "drop": "除く位置"},
#   "戻り値": {"part": "足"}
# }
def without(series, drop):
    keep = np.ones(len(series.ts_ms), dtype=bool)
    keep[list(drop)] = False
    return Series(*(getattr(series, name)[keep] for name in NAMES))
