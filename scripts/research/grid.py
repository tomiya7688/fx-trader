# 価格を5分の格子にそろえて保存する(以後の構造分析の入力)
import sys, numpy as np
from fx_trader.storage import Store
from fx_trader.predict.series import load_series

OUT = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
store = Store(
    "/home/user/fx-trader/data/fx_trader.sqlite3",
)
jobs = [("fxcm", s) for s in ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"]]
B = 5 * 60000
import os

for v, s in jobs:
    if os.path.exists(OUT + f"{s}.npz"):
        continue
    try:
        x = load_series(store, v, s, 0, 2**62)
    except Exception as e:
        print(v, s, "失敗", e)
        continue
    if len(x.ts_ms) < 1000:
        print(v, s, "少ない", len(x.ts_ms))
        continue
    b = x.ts_ms // B
    last = np.r_[b[1:] != b[:-1], True]
    g = b[last]
    c = x.close[last]
    full = np.arange(g[0], g[-1] + 1)
    arr = np.full(len(full), np.nan)
    arr[g - g[0]] = c
    np.savez(OUT + f"{s}.npz", t0=g[0] * B, close=arr)
    print(v, s, len(full), "枠、欠け", round(float(np.isnan(arr).mean()), 3), flush=True)
