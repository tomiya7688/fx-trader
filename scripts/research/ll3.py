# 先行遅行の外の標本の確認: 1週目で決めた仕様(窓10秒、3σ、遅れ1秒と3秒、保有30秒)を、別の月の週で測る
import datetime as dt
import io
import os
import subprocess
import zipfile

import numpy as np
import pandas as pd

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/tick/w/"
os.makedirs(D, exist_ok=True)
WEEKS = [
    "2024-02-05",
    "2024-04-08",
    "2024-06-10",
    "2024-08-05",
    "2024-10-07",
    "2024-12-02",
    "2025-02-03",
    "2025-04-07",
    "2025-08-04",
    "2025-10-06",
    "2025-11-03",
    "2025-06-02",
]
SYMS = ["BTC", "ETH", "SOL"]


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return True
    subprocess.run(
        ["curl", "-s", "-m", "180", "-A", "fx-trader-research", "-o", path, url], check=False
    )
    return os.path.exists(path) and os.path.getsize(path) > 1000


def tsec(x):
    return pd.to_datetime(x).dt.floor("ms").astype("datetime64[ms]").astype("int64") / 1e3


def week(start, sym):
    G = []
    Bn = []
    d0 = dt.date.fromisoformat(start)
    for k in range(7):
        d = d0 + dt.timedelta(days=k)
        gp = D + f"g_{sym}_{d}.csv.gz"
        bpth = D + f"b_{sym}_{d}.zip"
        if not fetch(
            f"https://api.coin.z.com/data/trades/{sym}/{d:%Y/%m}/{d:%Y%m%d}_{sym}.csv.gz", gp
        ):
            continue
        if not fetch(
            f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip",
            bpth,
        ):
            continue
        try:
            g = pd.read_csv(gp)
            g["t"] = tsec(g["timestamp"])
            G.append(g[["t", "price", "side"]])
            b = pd.read_csv(
                io.BytesIO(zipfile.ZipFile(bpth).read(f"{sym}USDT-aggTrades-{d}.csv")), header=None
            )
            if not str(b.iloc[0, 0]).isdigit():
                b = b.iloc[1:].astype(float)
            tt = b[5].astype(float)
            b["t"] = np.where(tt > 1e14, tt / 1e6, tt / 1e3)
            Bn.append(b[["t", 1]].rename(columns={1: "price"}))
        except Exception as e:
            print("読めない", sym, d, e)
        os.remove(bpth)  # 容量のため、使ったら捨てる
    if not G or not Bn:
        return None
    return pd.concat(G).sort_values("t").reset_index(drop=True), pd.concat(Bn).sort_values(
        "t"
    ).reset_index(drop=True)


def trade(g, b, w=10, thr=3.0, Ls=(1, 3), hold=30):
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
    pw = np.r_[np.full(w, np.nan), bp[w:] - bp[:-w]]
    sd = np.nanstd(pw)
    sig = np.where(np.abs(pw) > thr * sd, np.sign(pw), 0)
    out = {}
    for L in Ls:
        P = []
        last = -1e9
        for i in np.where(sig != 0)[0]:
            if i < w + 1 or i - last < hold + L + 5:
                continue
            te = t0 + i + L
            arr_t, arr_p = (tb, pb) if sig[i] > 0 else (ts_, ps_)
            k = np.searchsorted(arr_t, te)
            if k >= len(arr_t) or arr_t[k] - te > 5:
                continue
            entry = arr_p[k]
            tx = arr_t[k] + hold
            o_t, o_p = (ts_, ps_) if sig[i] > 0 else (tb, pb)
            m = np.searchsorted(o_t, tx)
            if m >= len(o_t) or o_t[m] - tx > 5:
                continue
            P.append(np.log(o_p[m] / entry) * sig[i] * 1e4)
            last = i
        out[L] = np.array(P)
    return out, sd * 1e4


tot = {}
for wk in WEEKS:
    for sym in SYMS:
        r = week(wk, sym)
        if r is None:
            print(wk, sym, "データなし")
            continue
        out, sd = trade(*r)
        line = []
        for L, P in out.items():
            if len(P) < 20:
                line.append(f"L{L}s n={len(P)}")
                continue
            line.append(f"L{L}s n={len(P)} {P.mean():+.2f}bp 勝率{(P > 0).mean():.2f}")
            tot.setdefault((sym, L), []).append(P)
        print(wk, sym, f"(窓10秒の動きの標準偏差{sd:.1f}bp)", " | ".join(line), flush=True)
print("\n=== 全週をまとめた結果 ===")
for (sym, L), Ps in sorted(tot.items()):
    P = np.concatenate(Ps)
    wm = np.array([p.mean() for p in Ps])
    print(
        f"{sym} 遅れ{L}s: 週数{len(Ps)} 件数{len(P)} 平均{P.mean():+.2f}bp 勝率{(P > 0).mean():.3f} 正の週{(wm > 0).sum()}/{len(wm)} 週の平均のt={wm.mean() / (wm.std(ddof=1) / np.sqrt(len(wm)) + 1e-9):+.1f}"
    )
