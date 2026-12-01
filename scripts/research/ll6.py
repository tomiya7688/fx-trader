# 先行遅行の連続期間の取引一覧: 日ごとにGMOとBinanceの約定を取り、取引(時刻・損益)をCSVに追記する
# 仕様は固定(窓10秒、変動の3倍、保有30秒)。変動は、直前の1時間の標準偏差で測る(未来を使わない)
# 使い方: python ll6.py 開始日 終了日 出力CSV [作業フォルダ]
import datetime as dt
import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

START, END, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
WORK = sys.argv[4] if len(sys.argv) > 4 else "/tmp/ll6w"
SYMS = os.environ.get("LL_SYMS", "BTC,ETH,SOL").split(",")
# GMO側の銘柄の接尾辞。空なら取引所(現物)、"_JPY"ならレバレッジ取引(証拠金)の約定を使う
SUFFIX = os.environ.get("LL_GMO_SUFFIX", "")
os.makedirs(WORK, exist_ok=True)
W, THR, HOLD, LAGS, TRAIL = 10, 3.0, 30, (1, 3), 3600


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return True
    subprocess.run(
        ["curl", "-s", "-m", "180", "-A", "fx-trader-research", "-o", path, url], check=False
    )
    return os.path.exists(path) and os.path.getsize(path) > 1000


def tsec(x):
    return pd.to_datetime(x).dt.floor("ms").astype("datetime64[ms]").astype("int64") / 1e3


def load(sym, d):
    gp, bp = f"{WORK}/g_{sym}_{d}.csv.gz", f"{WORK}/b_{sym}_{d}.zip"
    if not fetch(
        f"https://api.coin.z.com/data/trades/{sym}{SUFFIX}/{d:%Y/%m}/{d:%Y%m%d}_{sym}{SUFFIX}.csv.gz",
        gp,
    ):
        return None
    if not fetch(
        f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip",
        bp,
    ):
        return None
    g = pd.read_csv(gp)
    g["t"] = tsec(g["timestamp"])
    b = pd.read_csv(
        io.BytesIO(zipfile.ZipFile(bp).read(f"{sym}USDT-aggTrades-{d}.csv")), header=None
    )
    if not str(b.iloc[0, 0]).isdigit():
        b = b.iloc[1:].astype(float)
    tt = b[5].astype(float)
    b["t"] = np.where(tt > 1e14, tt / 1e6, tt / 1e3)
    b = b.rename(columns={1: "price"})
    os.remove(gp)
    os.remove(bp)
    return g[["t", "price", "side"]].sort_values("t"), b[["t", "price"]].sort_values("t")


def trade(g, b):
    t0 = int(max(g.t.min(), b.t.min())) + 1
    t1 = int(min(g.t.max(), b.t.max())) - 1
    n = t1 - t0
    if n < 3 * TRAIL:
        return {}
    idx = (b.t.values - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    s = np.full(n, np.nan)
    s[idx[ok]] = np.log(b.price.values[ok].astype(float))
    bp = pd.Series(s).ffill().values
    gt, gpx = g.t.values, g.price.values.astype(float)
    buy = g.side.values == "BUY"
    tb, pb, ts_, ps_ = gt[buy], gpx[buy], gt[~buy], gpx[~buy]
    pw = np.r_[np.full(W, np.nan), bp[W:] - bp[:-W]]
    sd = pd.Series(pw).rolling(TRAIL, min_periods=TRAIL).std().shift(1).values
    sig = np.where(np.abs(pw) > THR * sd, np.sign(pw), 0)
    sig[np.isnan(sd)] = 0
    out = {}
    for lag in LAGS:
        rows, last = [], -1e9
        for i in np.where(sig != 0)[0]:
            if i - last < HOLD + lag + 5:
                continue
            te = t0 + i + lag
            at, ap = (tb, pb) if sig[i] > 0 else (ts_, ps_)
            k = np.searchsorted(at, te)
            if k >= len(at) or at[k] - te > 5:
                continue
            entry, tx = ap[k], at[k] + HOLD
            ot, op = (ts_, ps_) if sig[i] > 0 else (tb, pb)
            m = np.searchsorted(ot, tx)
            if m >= len(ot) or ot[m] - tx > 5:
                continue
            rows.append(
                (ot[m], np.log(op[m] / entry) * sig[i] * 1e4, abs(pw[i]) / sd[i], entry, op[m])
            )
            last = i
        out[lag] = rows
    return out


if os.path.exists(OUT):
    pass
else:
    open(OUT, "w").write("sym,lag,ts_s,pnl_bp,z,entry_px,exit_px\n")
d = dt.date.fromisoformat(START)
end = dt.date.fromisoformat(END)
while d <= end:
    for sym in SYMS:
        r = load(sym, d)
        if r is None:
            print(d, sym, "データなし", flush=True)
            continue
        res = trade(*r)
        with open(OUT, "a") as f:
            for lag, rows in res.items():
                for t, p, z, en, ex in rows:
                    f.write(f"{sym},{lag},{t:.0f},{p:.4f},{z:.2f},{en},{ex}\n")
        print(d, sym, {k: len(v) for k, v in res.items()}, flush=True)
    d += dt.timedelta(days=1)
