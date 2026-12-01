# 暗号資産の先行遅行の材料を日ごとに取り、1秒の配列に縮めて保存する(生データは捨てる)
# 取得元: GMO約定、Binance現物/先物のaggTrades、Bybit先物、OKX現物、Binance先物のbookDepthとmetrics
# 使い方: python cx_cache.py 開始日 終了日 保存先 銘柄(カンマ区切り, 例 BTC,ETH,XRP,SOL)
# 保存: g_{SYM}_{日}.npz (GMOの約定 t,p,s)、l_{取得元}_{SYM}_{UTC日}.npz (start,p,bv,sv)、
#       bd_{SYM}_{日}.npz、me_{SYM}_{日}.npz。あれば再取得しない
import datetime as dt
import gzip
import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

START, END, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SYMS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["BTC", "ETH", "XRP", "SOL"]
TMP = OUT + "/_tmp"
os.makedirs(TMP, exist_ok=True)
UA = "fx-trader-research"


# {
#   "責務": {"fetch": "URLを取得して保存する(0.3秒以上の間隔は呼び出し側が守る)"},
#   "引数": {"url": "URL", "path": "保存先"},
#   "戻り値": {"ok": "取れたらTrue"}
# }
def fetch(url, path):
    subprocess.run(["curl", "-s", "-m", "300", "-A", UA, "-o", path, url], check=False)
    ok = os.path.exists(path) and os.path.getsize(path) > 1000
    if not ok and os.path.exists(path):
        os.remove(path)
    return ok


# {
#   "責務": {"reduce": "約定の列を、開始時刻から始まる1秒ごとの(最後の価格, 買いの約定額, 売りの約定額)に縮める"},
#   "引数": {"t": "秒(昇順)", "p": "価格", "q": "約定額", "buy": "買い手が仕掛けた約定ならTrue", "start": "開始秒", "n": "長さ"},
#   "戻り値": {"arrays": "(価格, 買い額, 売り額)"}
# }
def reduce(t, p, q, buy, start, n):
    idx = (t - start).astype(np.int64)
    ok = (idx >= 0) & (idx < n)
    idx, p, q, buy = idx[ok], p[ok], q[ok], buy[ok]
    px = np.full(n, np.nan)
    px[idx] = p
    bv = np.bincount(idx[buy], weights=q[buy], minlength=n).astype(np.float32)
    sv = np.bincount(idx[~buy], weights=q[~buy], minlength=n).astype(np.float32)
    return px, bv, sv


def day_start(d):
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp())


def read_zip_csv(path, **kw):
    z = zipfile.ZipFile(path)
    return pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), **kw)


def parse_binance(path):
    df = read_zip_csv(
        path,
        header=None,
        usecols=[1, 2, 5, 6],
        names=["price", "qty", "ts", "bm"],
        skiprows=lambda i: False,
    )
    if not str(df.iloc[0, 0])[0].isdigit():
        df = df.iloc[1:]
    price = df["price"].astype(float).values
    qty = df["qty"].astype(float).values
    ts = df["ts"].astype(float).values
    ts = np.where(ts > 1e14, ts / 1e6, ts / 1e3)
    bm = df["bm"].astype(str).str.lower().values == "true"
    return ts, price, price * qty, ~bm  # 買い手が仕掛けた=売り手が受けた(maker)でない


def parse_bybit(path):
    df = pd.read_csv(
        path, compression="gzip", usecols=["timestamp", "side", "price", "foreignNotional"]
    )
    return (
        df["timestamp"].values.astype(float),
        df["price"].values.astype(float),
        df["foreignNotional"].values.astype(float),
        (df["side"].values == "Buy"),
    )


def parse_okx(path):
    df = read_zip_csv(path, usecols=["side", "price", "size", "created_time"])
    p = df["price"].values.astype(float)
    return (
        df["created_time"].values.astype(float) / 1e3,
        p,
        p * df["size"].values.astype(float),
        (df["side"].values == "buy"),
    )


# {
#   "責務": {"leader_day": "1つの取得元・銘柄・日(UTCまたは取得元の日)を取り、1秒に縮めて保存する"},
#   "引数": {"src": "取得元名", "sym": "銘柄", "d": "日"},
#   "戻り値": {"done": "保存したらTrue"}
# }
def leader_day(src, sym, d):
    out = f"{OUT}/l_{src}_{sym}_{d}.npz"
    if os.path.exists(out):
        return True
    raw = f"{TMP}/{src}_{sym}_{d}"
    if src == "bn_spot":
        url = f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip"
        ok, parse = fetch(url, raw), parse_binance
    elif src == "bn_perp":
        url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip"
        ok, parse = fetch(url, raw), parse_binance
    elif src == "bybit":
        url = f"https://public.bybit.com/trading/{sym}USDT/{sym}USDT{d}.csv.gz"
        ok, parse = fetch(url, raw), parse_bybit
    else:
        url = f"https://www.okx.com/cdn/okex/traderecords/trades/daily/{d:%Y%m%d}/{sym}-USDT-trades-{d}.zip"
        ok, parse = fetch(url, raw), parse_okx
    if not ok:
        return False
    t, p, q, buy = parse(raw)
    os.remove(raw)
    o = np.argsort(t, kind="stable")
    t, p, q, buy = t[o], p[o], q[o], buy[o]
    start = day_start(d) if src != "okx" else day_start(d) - 8 * 3600
    px, bv, sv = reduce(t, p, q, buy, start, 86400)
    np.savez_compressed(out, start=start, p=px, bv=bv, sv=sv)
    return True


def gmo_day(sym, d):
    out = f"{OUT}/g_{sym}_{d}.npz"
    if os.path.exists(out):
        return True
    raw = f"{TMP}/g_{sym}_{d}.csv.gz"
    if not fetch(
        f"https://api.coin.z.com/data/trades/{sym}/{d:%Y/%m}/{d:%Y%m%d}_{sym}.csv.gz", raw
    ):
        return False
    g = pd.read_csv(raw)
    os.remove(raw)
    t = pd.to_datetime(g["timestamp"]).astype("datetime64[ms]").astype("int64").values / 1e3
    np.savez_compressed(
        out,
        t=t,
        p=g["price"].values.astype(float),
        s=np.where(g["side"].values == "BUY", 1, -1).astype(np.int8),
        q=g["size"].values.astype(float),
    )
    return True


def aux_day(sym, d):
    out_b, out_m = f"{OUT}/bd_{sym}_{d}.npz", f"{OUT}/me_{sym}_{d}.npz"
    if not os.path.exists(out_b):
        raw = f"{TMP}/bd_{sym}_{d}.zip"
        if fetch(
            f"https://data.binance.vision/data/futures/um/daily/bookDepth/{sym}USDT/{sym}USDT-bookDepth-{d}.zip",
            raw,
        ):
            b = read_zip_csv(raw)
            os.remove(raw)
            b["t"] = pd.to_datetime(b["timestamp"]).astype("datetime64[s]").astype("int64")
            pv = b.pivot_table(index="t", columns="percentage", values="notional", aggfunc="last")
            np.savez_compressed(
                out_b, t=pv.index.values, pct=pv.columns.values, v=pv.values.astype(np.float64)
            )
    if not os.path.exists(out_m):
        raw = f"{TMP}/me_{sym}_{d}.zip"
        if fetch(
            f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}USDT/{sym}USDT-metrics-{d}.zip",
            raw,
        ):
            m = read_zip_csv(raw)
            os.remove(raw)
            t = pd.to_datetime(m["create_time"]).astype("datetime64[s]").astype("int64").values
            cols = [
                "sum_open_interest_value",
                "count_toptrader_long_short_ratio",
                "count_long_short_ratio",
                "sum_taker_long_short_vol_ratio",
            ]
            np.savez_compressed(out_m, t=t, v=m[cols].values.astype(np.float64))


d0, d1 = dt.date.fromisoformat(START), dt.date.fromisoformat(END)
d = d0 - dt.timedelta(days=1)
while d <= d1 + dt.timedelta(days=1):
    for sym in SYMS:
        r = {}
        if d >= d0:
            r["gmo"] = gmo_day(sym, d) if d <= d1 else None
        for src in ("bn_spot", "bn_perp", "bybit", "okx"):
            if src == "okx" and d < d0:
                continue
            if src != "okx" and d > d1:
                continue
            r[src] = leader_day(src, sym, d)
        if d <= d1:
            aux_day(sym, d)
        print(d, sym, r, flush=True)
    d += dt.timedelta(days=1)
