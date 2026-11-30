# BTC主導→アルトの先行遅行が、「古い価格」の見かけでないかを確かめる: 1分足で、実際に約定のあった分だけ使い、約定の遅れを入れる
import sqlite3
import sys

import numpy as np

c = sqlite3.connect("/home/user/fx-trader/data/fx_trader.sqlite3")


def load(s):
    r = np.array(
        c.execute(
            "select start_ms,close,volume from bars where source='gmo_crypto' and symbol=? and price_type='trade' order by start_ms",
            (s,),
        ).fetchall(),
        float,
    )
    t0 = int(r[0, 0] // 60000)
    n = int(r[-1, 0] // 60000) - t0 + 1
    cl = np.full(n, np.nan)
    vol = np.zeros(n)
    i = (r[:, 0] // 60000 - t0).astype(int)
    cl[i] = r[:, 1]
    vol[i] = r[:, 2]
    return t0, np.log(cl), vol


tb, b, vb = load("BTC")
for alt in sys.argv[1:]:
    ta, a, va = load(alt)
    t0 = max(tb, ta)
    n = min(tb + len(b), ta + len(a)) - t0
    B = b[t0 - tb :][:n]
    A = a[t0 - ta :][:n]
    VA = va[t0 - ta :][:n]
    VB = vb[t0 - tb :][:n]
    ts = (t0 + np.arange(n)) * 60000
    k = 5
    pb = B - np.r_[np.full(k, np.nan), B[:-k]]
    sd = np.nanstd(pb)
    big = np.abs(pb) > 1.5 * sd
    for delay in (0, 1, 2, 3):
        for h in (5, 15):
            idx = np.where(big & np.isfinite(pb) & (np.arange(n) % 5 == 0))[0]
            e = idx + delay
            x = e + h
            ok = (
                (x < n)
                & (VA[np.minimum(e, n - 1)] > 0)
                & (VA[np.minimum(x, n - 1)] > 0)
                & np.isfinite(A[np.minimum(e, n - 1)])
                & np.isfinite(A[np.minimum(x, n - 1)])
            )
            idx = idx[ok]
            e = e[ok]
            x = x[ok]
            g = (A[x] - A[e]) * np.sign(pb[idx]) * 1e4
            day = ts[idx] // 86400000
            ud, inv = np.unique(day, return_inverse=True)
            s = np.bincount(inv, g)
            kk = np.bincount(inv)
            mu = g.mean()
            se = np.sqrt(((s - mu * kk) ** 2).sum()) / len(g)
            mid = len(g) // 2
            print(
                f"{alt} 遅れ{delay}分 保有{h}分: n={len(g)} 費用前 {mu:+.2f}bp t={mu / se:+.1f} 前半{g[:mid].mean():+.2f} 後半{g[mid:].mean():+.2f} 勝率{(g > 0).mean():.3f} 出来高(アルト,建て分)中央値{np.median(VA[e]):.2f}"
            )
