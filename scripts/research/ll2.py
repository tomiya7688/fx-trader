# 約定の向き(買い/売り)つきで、実際に買える/売れる価格(次の買い手/売り手の約定)で入って出る。スプレッドを含む損益
import io
import sys
import zipfile

import numpy as np
import pandas as pd

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/tick/"
FEE = 0.0  # GMOは取引所の手数料はMaker/Takerで別。ここでは0として、スプレッドだけを見る


def tsec(x):
    return pd.to_datetime(x).dt.floor("ms").astype("datetime64[ms]").astype("int64") / 1e3


for sym in sys.argv[1:]:
    G = []
    Bn = []
    for d in range(1, 8):
        g = pd.read_csv(D + f"gmo_{sym}_0{d}.csv.gz")
        g["t"] = tsec(g["timestamp"])
        G.append(g[["t", "price", "side"]])
        b = pd.read_csv(
            io.BytesIO(
                zipfile.ZipFile(D + f"bn_{sym}_0{d}.zip").read(
                    f"{sym}USDT-aggTrades-2025-06-0{d}.csv"
                )
            ),
            header=None,
        )
        b["t"] = b[5] / 1e6
        Bn.append(b[["t", 1]].rename(columns={1: "price"}))
    g = pd.concat(G).sort_values("t").reset_index(drop=True)
    b = pd.concat(Bn).sort_values("t").reset_index(drop=True)
    t0 = int(max(g.t.min(), b.t.min())) + 1
    t1 = int(min(g.t.max(), b.t.max())) - 1
    n = t1 - t0
    # Binanceの秒ごとの最後の値
    idx = (b.t.values - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    s = np.full(n, np.nan)
    s[idx[ok]] = np.log(b.price.values[ok])
    bp = pd.Series(s).ffill().values
    gt = g.t.values
    gpx = g.price.values
    buy = g.side.values == "BUY"
    # 買い手の約定(askで買い)と売り手の約定(bidで売り)の時刻と価格
    tb, pb = gt[buy], gpx[buy]
    ts_, ps_ = gt[~buy], gpx[~buy]
    # 実効スプレッド: 近い時刻の買い約定と売り約定の価格差
    j = np.searchsorted(ts_, tb) - 1
    ok = (j >= 0) & (tb - ts_[np.clip(j, 0, None)] < 2)
    sp = (pb[ok] - ps_[j[ok]]) / pb[ok] * 1e4
    print(
        f"\n=== {sym}: GMO約定 {len(g) / 7:.0f}/日、買い約定と直前2秒の売り約定の価格差(スプレッド近似)の中央値 {np.median(sp):.2f}bp 平均 {np.mean(np.clip(sp, 0, None)):.2f}bp"
    )
    rr = lambda x, k: np.r_[np.full(k, np.nan), x[k:] - x[:-k]]
    for w in (3, 10):
        pw = rr(bp, w)
        sd = np.nanstd(pw)
        for thr in (2.0, 3.0, 4.0):
            sig = np.where(np.abs(pw) > thr * sd, np.sign(pw), 0)
            out = []
            for L in (1, 3):
                for hold in (10, 30, 60):
                    P = []
                    last = -1e9
                    days = []
                    for i in np.where(sig != 0)[0]:
                        if i < w + 1 or i - last < hold + L + 5:
                            continue
                        te = t0 + i + L
                        if sig[i] > 0:
                            k = np.searchsorted(tb, te)
                        else:
                            k = np.searchsorted(ts_, te)
                        arr_t, arr_p = (tb, pb) if sig[i] > 0 else (ts_, ps_)
                        if k >= len(arr_t) or arr_t[k] - te > 5:
                            continue
                        entry = arr_p[k]
                        tx = arr_t[k] + hold
                        o_t, o_p = (ts_, ps_) if sig[i] > 0 else (tb, pb)
                        m = np.searchsorted(o_t, tx)
                        if m >= len(o_t) or o_t[m] - tx > 5:
                            continue
                        ret = np.log(o_p[m] / entry) * sig[i] * 1e4
                        P.append(ret)
                        days.append(int((te - t0) // 86400))
                        last = i
                    P = np.array(P)
                    if len(P) < 50:
                        continue
                    ud, inv = np.unique(days, return_inverse=True)
                    sm = np.bincount(inv, P)
                    kk = np.bincount(inv)
                    mu = P.mean()
                    se = np.sqrt(((sm - mu * kk) ** 2).sum()) / len(P)
                    out.append(
                        f"L{L}s保有{hold}s n={len(P)} {mu:+.2f}bp t={mu / se:+.1f} 勝率{(P > 0).mean():.2f}"
                    )
            if out:
                print(f"  窓{w}s {thr}σ({sd * 1e4:.1f}bp): " + " | ".join(out))
