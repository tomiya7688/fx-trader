import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series

DAY_MS = 86_400_000
# 2024-01-08 00:00 UTC(月曜日)
START_MS = 1_704_672_000_000


# {
#   "責務": {"walk": "欠けのない1分足の、合成のランダムウォークを作る"},
#   "引数": {
#     "days": "日数", "seed": "乱数の種", "drift": "1分あたりの平均の変化",
#     "step": "1分の動きの大きさ"
#   },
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
#   "責務": {"cut": "系列の先頭からn本だけを返す"},
#   "引数": {"series": "足", "size": "本数"},
#   "戻り値": {"part": "短くした足"}
# }
def cut(series, size):
    names = ("ts_ms", "open", "high", "low", "close", "spread")
    return Series(*(getattr(series, name)[:size] for name in names))


# {
#   "責務": {"flat": "一定の価格の足を作り、指定の位置から価格を変える"},
#   "引数": {"size": "本数", "level": "最初の価格", "after": "位置と価格の組"},
#   "戻り値": {"series": "足"}
# }
def flat(size, level=100.0, after=()):
    ts = START_MS + np.arange(size, dtype=np.int64) * MINUTE_MS
    mid = np.full(size, level)
    for position, price in after:
        mid[position:] = price
    return Series(ts, mid, mid + 0.001, mid - 0.001, mid.copy(), np.full(size, 0.01))
