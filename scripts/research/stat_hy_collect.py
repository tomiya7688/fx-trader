# ruff: noqa: E501, B007
# Hayashi-Yoshida(HY)で、Binance→GMOの先行遅行を測る。1日ずつ約定を取って、結果(小さい配列)だけ保存し、元データは捨てる
# 保存先: data/stat_methods/hy/{銘柄}_{日付}.npz(HYの遅れ曲線のブロック別の項、Epps曲線)と、trades.csv(仕様の格子の取引)
# 使い方: python stat_hy_collect.py 日付1,日付2,... [銘柄,銘柄] [作業フォルダ]
import datetime as dt
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.analysis.leadlag_estimators import default_lag_grid, epps_curve, hy_lag_blocks  # noqa: E402

DAYS = sys.argv[1].split(",")
SYMS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["BTC", "ETH", "SOL"]
WORK = sys.argv[3] if len(sys.argv) > 3 else "/tmp/stat_hy_work"
OUT = ROOT / "data" / "stat_methods" / "hy"
TRADES = ROOT / "data" / "stat_methods" / "hy_trades.csv"
os.makedirs(WORK, exist_ok=True)
GRID_W, GRID_THR, GRID_HOLD, GRID_LAG, TRAIL = (
    (5, 10, 30),
    (2.0, 3.0, 4.0),
    (10, 30, 60),
    (1, 3),
    3600,
)


def fetch(url, path):
    subprocess.run(
        ["curl", "-s", "-m", "300", "-A", "fx-trader-research", "-o", path, url], check=False
    )
    return os.path.exists(path) and os.path.getsize(path) > 1000


def load(sym, d):
    gp, bp = f"{WORK}/g_{sym}_{d}.csv.gz", f"{WORK}/b_{sym}_{d}.zip"
    try:
        if not fetch(
            f"https://api.coin.z.com/data/trades/{sym}/{d:%Y/%m}/{d:%Y%m%d}_{sym}.csv.gz", gp
        ):
            return None
        if not fetch(
            f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip",
            bp,
        ):
            return None
        g = pd.read_csv(gp)
        gt = (
            pd.to_datetime(g["timestamp"], utc=True).astype("datetime64[ms, UTC]").astype("int64")
            / 1e3
        )
        g = pd.DataFrame(
            {"t": gt, "price": g["price"].astype(float), "side": g["side"]}
        ).sort_values("t")
        b = pd.read_csv(
            io.BytesIO(zipfile.ZipFile(bp).read(f"{sym}USDT-aggTrades-{d}.csv")), header=None
        )
        if not str(b.iloc[0, 0]).isdigit():
            b = b.iloc[1:].astype(float)
        tt = b[5].astype(float)
        b = pd.DataFrame(
            {"t": np.where(tt > 1e14, tt / 1e6, tt / 1e3), "price": b[1].astype(float)}
        ).sort_values("t")
        return g, b
    finally:
        for p in (gp, bp):
            if os.path.exists(p):
                os.remove(p)


def trades(g, b, day_start):
    # 取引日の境(日本時間7:00=UTC22:00)の2時間前から後は、次の取引日の端なので使わない
    t0 = int(max(g.t.min(), b.t.min(), day_start)) + 1
    t1 = int(min(g.t.max(), b.t.max(), day_start + 22 * 3600)) - 1
    n = t1 - t0
    if n < 3 * TRAIL:
        return []
    idx = (b.t.values - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    s = np.full(n, np.nan)
    s[idx[ok]] = np.log(b.price.values[ok])
    bp = pd.Series(s).ffill().values
    gt, gpx = g.t.values, g.price.values
    buy = g.side.values == "BUY"
    tb, pb, ts_, ps_ = gt[buy], gpx[buy], gt[~buy], gpx[~buy]
    rows = []
    for w in GRID_W:
        pw = np.r_[np.full(w, np.nan), bp[w:] - bp[:-w]]
        sd = pd.Series(pw).rolling(TRAIL, min_periods=TRAIL).std().shift(1).values
        for thr in GRID_THR:
            sig = np.where(np.abs(pw) > thr * sd, np.sign(pw), 0)
            sig[np.isnan(sd)] = 0
            where = np.where(sig != 0)[0]
            for hold in GRID_HOLD:
                for lag in GRID_LAG:
                    last = -1e9
                    for i in where:
                        if i - last < hold + lag + 5:
                            continue
                        te = t0 + i + lag
                        at, ap = (tb, pb) if sig[i] > 0 else (ts_, ps_)
                        k = np.searchsorted(at, te)
                        if k >= len(at) or at[k] - te > 5:
                            continue
                        entry, tx = ap[k], at[k] + hold
                        ot, op = (ts_, ps_) if sig[i] > 0 else (tb, pb)
                        m = np.searchsorted(ot, tx)
                        if m >= len(ot) or ot[m] - tx > 5:
                            continue
                        rows.append(
                            (w, thr, hold, lag, ot[m], np.log(op[m] / entry) * sig[i] * 1e4)
                        )
                        last = i
    return rows


def hy_part(g, b, sym, d):
    # 窓の外の端は避け、UTCの1日の中の約定でHYを測る
    tg, pg = g.t.values, np.log(g.price.values)
    tb_, pb_ = b.t.values, np.log(b.price.values)
    lags = default_lag_grid()
    r = hy_lag_blocks(tb_, pb_, tg, pg, lags, 12)
    e = epps_curve(tb_, pb_, tg, pg, (1, 2, 5, 10, 30, 60, 300), lag=0.0)
    np.savez_compressed(OUT / f"{sym}_{d}.npz", lags=lags, cov=r["cov"], rvx=r["rvx"], rvy=r["rvy"],
                        epps_d=e["deltas"], epps=e["corr"], hy0=e["hy"], n_binance=len(tb_), n_gmo=len(tg))  # fmt: skip


if not TRADES.exists():
    TRADES.write_text("sym,w,thr,hold,lag,ts_s,pnl_bp\n")
for ds in DAYS:
    d = dt.date.fromisoformat(ds)
    for sym in SYMS:
        if (OUT / f"{sym}_{d}.npz").exists():
            continue
        r = load(sym, d)
        if r is None:
            print(d, sym, "データなし", flush=True)
            continue
        g, b = r
        day_start = dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC).timestamp()
        hy_part(g, b, sym, d)
        rows = trades(g, b, day_start)
        with TRADES.open("a") as f:
            for w, thr, hold, lag, t, p in rows:
                f.write(f"{sym},{w},{thr},{hold},{lag},{t:.0f},{p:.4f}\n")
        print(d, sym, "ok", len(g), len(b), len(rows), flush=True)
