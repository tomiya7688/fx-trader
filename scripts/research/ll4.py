# 先行遅行の日ごとの損益(取引日は日本時間7時区切り): 実際に買える/売れる価格で入って出る。1取引あたり1単位
import numpy as np, pandas as pd, zipfile, io, sys

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/tick/"


def tsec(x):
    return pd.to_datetime(x).dt.floor("ms").astype("datetime64[ms]").astype("int64") / 1e3


for sym in ("BTC", "ETH", "SOL"):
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
    idx = (b.t.values - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    s = np.full(n, np.nan)
    s[idx[ok]] = np.log(b.price.values[ok])
    bp = pd.Series(s).ffill().values
    gt = g.t.values
    gpx = g.price.values
    buy = g.side.values == "BUY"
    tb, pb = gt[buy], gpx[buy]
    ts_, ps_ = gt[~buy], gpx[~buy]
    w = 10
    pw = np.r_[np.full(w, np.nan), bp[w:] - bp[:-w]]
    sd = np.nanstd(pw)
    for thr, L, hold in ((3.0, 1, 30), (4.0, 1, 30), (2.0, 1, 30), (3.0, 3, 30)):
        sig = np.where(np.abs(pw) > thr * sd, np.sign(pw), 0)
        P = []
        days = []
        last = -1e9
        for i in np.where(sig != 0)[0]:
            if i < w + 1 or i - last < hold + L + 5:
                continue
            te = t0 + i + L
            at, ap = (tb, pb) if sig[i] > 0 else (ts_, ps_)
            k = np.searchsorted(at, te)
            if k >= len(at) or at[k] - te > 5:
                continue
            entry = ap[k]
            tx = at[k] + hold
            ot, op = (ts_, ps_) if sig[i] > 0 else (tb, pb)
            m = np.searchsorted(ot, tx)
            if m >= len(ot) or ot[m] - tx > 5:
                continue
            P.append(np.log(op[m] / entry) * sig[i] * 1e4)
            days.append(int((te + 2 * 3600) // 86400))
            last = i
        P = np.array(P)
        days = np.array(days)
        ud, inv = np.unique(days, return_inverse=True)
        pnl = np.bincount(inv, P)
        cnt = np.bincount(inv)
        print(
            f"{sym} 閾値{thr}σ 遅れ{L}s 保有{hold}s: {len(P)}取引/{len(ud)}日 平均{P.mean():+.2f}bp/回  日の損益 "
            + " ".join(f"{x:+.0f}" for x in pnl)
            + f"  → 日の勝率 {(pnl > 0).mean() * 100:.0f}% (取引{cnt.min()}〜{cnt.max()}回/日)"
        )
