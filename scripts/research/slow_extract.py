# ruff: noqa: E501
# 遅延に強い先行遅行の抽出: 日ごとに、先行元(Binance現物・先物、Bybit)の1秒の価格と、GMOの全銘柄(レバレッジ{SYM}_JPYと現物)の約定を取り、小さなnpzに保存する
# 先行元は 1秒ごとの最後の約定価格(最初の価格からの対数の差、bp)。GMOは約定を1件ずつ(時刻・価格・向き・数量)。取得したファイルは日ごとに消す
# 使い方: python slow_extract.py 出力フォルダ 日付(YYYY-MM-DD)... (環境変数 SL_BYBIT=1 でBybitも取る)
import datetime as dt
import gzip
import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

OUT = sys.argv[1]
DAYS = sys.argv[2:]
WORK = os.environ.get("SL_WORK", "/tmp/slow_w")
BYBIT = os.environ.get("SL_BYBIT", "0") == "1"
GMO_SYMS = ["BTC", "ETH", "XRP", "SOL", "DOGE", "LTC", "ADA", "DOT", "LINK", "ATOM", "XLM", "BCH"]
BN_SPOT = ["BTC", "ETH", "XRP", "SOL", "DOGE", "LTC", "ADA", "DOT", "LINK", "ATOM", "XLM", "BCH"]
BN_PERP = ["BTC", "ETH"]
UA = "fx-trader-research"
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


# {
#   "責務": {"fetch": "URLを取得して保存する。取れたらTrue(小さすぎる・404はFalse)"},
#   "引数": {"url": "取得先", "path": "保存先"},
#   "副作用": "curlでファイルを書く"
# }
def fetch(url, path):
    subprocess.run(["curl", "-s", "-m", "300", "-A", UA, "-o", path, url], check=False)
    ok = os.path.exists(path) and os.path.getsize(path) > 500
    if not ok and os.path.exists(path):
        os.remove(path)
    return ok


# {
#   "責務": {"grid1s": "約定(時刻秒, 価格)を、その日の1秒ごとの最後の価格(最初の価格からの対数の差、bp)にする。無い秒は直前の値"},
#   "引数": {"t": "約定の時刻(秒)", "p": "価格", "t0": "その日の開始(UTC秒)"},
#   "戻り値": "(86400本のfloat32の配列, 最初の価格)"
# }
def grid1s(t, p, t0):
    n = 86400
    idx = np.floor(t - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    idx, p = idx[ok], p[ok]
    s = np.full(n, np.nan)
    o = np.argsort(idx, kind="stable")
    s[idx[o]] = np.log(p[o])  # 同じ秒は後の値が残る
    s = pd.Series(s).ffill().bfill().values
    base = s[0]
    return ((s - base) * 1e4).astype(np.float32), float(np.exp(base))


# {
#   "責務": {"read_binance": "Binanceのaggtradesのzipから(時刻秒, 価格)を読む。時刻が桁違い(マイクロ秒)でも直す"},
#   "引数": {"path": "zipのパス"},
#   "戻り値": "(時刻秒, 価格)"
# }
def read_binance(path):
    z = zipfile.ZipFile(path)
    raw = z.read(z.namelist()[0])
    skip = 0 if raw[:1].isdigit() else 1  # 先物はヘッダ行がある
    b = pd.read_csv(io.BytesIO(raw), header=None, usecols=[1, 5], skiprows=skip, dtype=float)
    tt = b[5].values
    t = np.where(tt > 1e14, tt / 1e6, tt / 1e3)
    o = np.argsort(t, kind="stable")
    return t[o], b[1].values[o]


# {
#   "責務": {"read_gmo": "GMOの1日の約定(csv.gz)を読む"},
#   "戻り値": "(時刻秒, 価格, 向き(+1買/-1売), 数量)"
# }
def read_gmo(path):
    g = pd.read_csv(path)
    t = (
        pd.to_datetime(g["timestamp"])
        .dt.floor("ms")
        .astype("datetime64[ms]")
        .astype("int64")
        .values
        / 1e3
    )
    o = np.argsort(t, kind="stable")
    return (
        t[o],
        g.price.values.astype(float)[o],
        np.where(g.side.values == "BUY", 1, -1).astype(np.int8)[o],
        g["size"].values.astype(np.float32)[o],
    )


# {
#   "責務": {"one_day": "1日分を取って保存する"},
#   "引数": {"d": "日付(date)"},
#   "副作用": "ダウンロード・削除・npzの書き出し"
# }
def one_day(d):
    fn = f"{OUT}/{d}.npz"
    if os.path.exists(fn):
        return
    t0 = dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp()
    arr = {"t0": np.array(t0)}
    for sym in BN_SPOT:
        p = f"{WORK}/bs_{sym}_{d}.zip"
        if fetch(
            f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip",
            p,
        ):
            t, px = read_binance(p)
            arr[f"bs_{sym}"], arr[f"bs_{sym}_p0"] = grid1s(t, px, t0)
            os.remove(p)
    for sym in BN_PERP:
        p = f"{WORK}/bp_{sym}_{d}.zip"
        if fetch(
            f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip",
            p,
        ):
            t, px = read_binance(p)
            arr[f"bp_{sym}"], arr[f"bp_{sym}_p0"] = grid1s(t, px, t0)
            os.remove(p)
    if BYBIT:
        for sym in ["BTC", "ETH"]:
            p = f"{WORK}/by_{sym}_{d}.csv.gz"
            if fetch(f"https://public.bybit.com/trading/{sym}USDT/{sym}USDT{d}.csv.gz", p):
                b = pd.read_csv(p, usecols=["timestamp", "price"])
                t = b.timestamp.values.astype(float)
                arr[f"by_{sym}"], arr[f"by_{sym}_p0"] = grid1s(t, b.price.values.astype(float), t0)
                os.remove(p)
    for sym in GMO_SYMS:
        for suf in ["", "_JPY"]:
            p = f"{WORK}/g_{sym}{suf}_{d}.csv.gz"
            if fetch(
                f"https://api.coin.z.com/data/trades/{sym}{suf}/{d:%Y/%m}/{d:%Y%m%d}_{sym}{suf}.csv.gz",
                p,
            ):
                t, px, sd, q = read_gmo(p)
                k = f"g{suf or '_S'}_{sym}"  # g_JPY_BTC = レバレッジ、g_S_BTC = 現物
                arr[k + "_t"], arr[k + "_p"], arr[k + "_s"], arr[k + "_q"] = t, px, sd, q
                os.remove(p)
    np.savez_compressed(fn, **arr)


if __name__ == "__main__":
    for s in DAYS:
        try:
            one_day(dt.date.fromisoformat(s))
        except Exception as e:  # 1日の失敗で全体を止めない
            print("fail", s, repr(e), flush=True)
        print("done", s, flush=True)
