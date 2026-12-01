# 暗号資産の約定の足(1分)を5分の格子に: 終値、出来高、高値、安値
import sqlite3

import numpy as np

OUT = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
c = sqlite3.connect("/home/user/fx-trader/data/fx_trader.sqlite3")
B = 300000
for s in ["BTC", "ETH", "XRP", "SOL"]:
    r = np.array(
        c.execute(
            "select start_ms,high,low,close,volume from bars where source='gmo_crypto' and symbol=? and price_type='trade' order by start_ms",
            (s,),
        ).fetchall(),
        float,
    )
    b = (r[:, 0] // B).astype(np.int64)
    g0 = b[0]
    n = b[-1] - g0 + 1
    i = b - g0
    close = np.full(n, np.nan)
    last = np.r_[b[1:] != b[:-1], True]
    close[i[last]] = r[last, 3]
    vol = np.bincount(i, r[:, 4], minlength=n)
    hi = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    np.maximum.at(hi := np.full(n, -np.inf), i, r[:, 1])
    np.minimum.at(lo := np.full(n, np.inf), i, r[:, 2])
    hi[~np.isfinite(hi)] = np.nan
    lo[~np.isfinite(lo)] = np.nan
    have = np.zeros(n, bool)
    have[i] = True
    vol[~have] = np.nan
    np.savez(OUT + f"{s}.npz", t0=g0 * B, close=close, volume=vol, high=hi, low=lo)
    print(s, n, "枠、欠け", round(float(np.isnan(close).mean()), 3), flush=True)
