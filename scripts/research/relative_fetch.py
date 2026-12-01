# ruff: noqa: E501
# {
#   "責務": {"relative_fetch": "通貨の相対値の研究用に、HistDataの28ペアの1分足(買値)とBinance現物の1分足を、作業用の場所へ取り、終値だけの小さな配列にする"},
#   "補足": ["data/ には書かない。出力先は引数で渡す", "終値(bid)だけをnpzにし、zipは捨てる"]
# }
import argparse
import io
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CCY = ("USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF")
# 市場の慣習順(左が基準通貨)
PAIRS = (
    "EURUSD GBPUSD AUDUSD NZDUSD USDCAD USDCHF USDJPY EURGBP EURAUD EURNZD EURCAD EURCHF EURJPY "
    "GBPAUD GBPNZD GBPCAD GBPCHF GBPJPY AUDNZD AUDCAD AUDCHF AUDJPY NZDCAD NZDCHF NZDJPY CADCHF CADJPY CHFJPY"
).split()
BN_SYMBOLS = "BNB ADA DOGE AVAX LINK DOT LTC TRX BCH ATOM".split()
UA = {"User-Agent": "Mozilla/5.0 (research client)"}


# {
#   "責務": {"_get": "URLを取る(再試行つき)"},
#   "引数": {"url": "URL", "data": "POST本体(任意)", "ref": "参照元(任意)"},
#   "戻り値": {"body": "バイト列。取れなければNone"}
# }
def _get(url, data=None, ref=None, tries=3):
    headers = dict(UA)
    if ref:
        headers["Referer"] = ref
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception:
            time.sleep(2 * (k + 1))
    return None


# {
#   "責務": {"_hd_zip": "HistDataの1年(または1か月)のzipを取る"},
#   "引数": {"pair": "EURUSDの形", "year": "年", "month": "月(年全体ならNone)"},
#   "戻り値": {"body": "zipのバイト列。取れなければNone"}
# }
def _hd_zip(pair, year, month=None):
    seg = f"{year}/{month}" if month else f"{year}"
    page = f"https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair.lower()}/{seg}"
    html = _get(page)
    if html is None:
        return None
    m = re.search(rb'id="tk" value="([0-9a-f]+)"', html)
    if not m:
        return None
    date = f"{year}" if not month else f"{year}"
    dm = f"{year}" if not month else f"{year}{month:02d}"
    form = urllib.parse.urlencode(
        {
            "tk": m.group(1).decode(),
            "date": date,
            "datemonth": dm,
            "platform": "ASCII",
            "timeframe": "M1",
            "fxpair": pair,
        }
    ).encode()
    body = _get("https://www.histdata.com/get.php", data=form, ref=page)
    if body is None or body[:2] != b"PK":
        return None
    return body


# {
#   "責務": {"_parse_hd": "HistDataのzipから、UTCミリ秒と終値の配列を作る"},
#   "引数": {"body": "zipのバイト列"},
#   "戻り値": {"ts": "UTCミリ秒", "close": "終値"}
# }
def _parse_hd(body):
    import pandas as pd

    z = zipfile.ZipFile(io.BytesIO(body))
    name = next(n for n in z.namelist() if n.endswith(".csv"))
    df = pd.read_csv(io.BytesIO(z.read(name)), sep=";", header=None)
    t = pd.to_datetime(df[0], format="%Y%m%d %H%M%S")
    ts = t.values.astype("datetime64[ms]").astype(np.int64) + 5 * 3_600_000  # EST(UTC-5)をUTCへ
    return ts, df[4].to_numpy(dtype=np.float64)


# {
#   "責務": {"fetch_pair": "1ペアの全年を取り、1つのnpzにする"},
#   "引数": {"pair": "ペア", "out": "出力先", "y0": "開始年"},
#   "戻り値": {"rows": "行数"}
# }
def fetch_pair(pair, out: Path, y0=2012):
    dest = out / f"hd_{pair}.npz"
    if dest.exists():
        return -1
    now = datetime.now(timezone.utc)
    ts_all, cl_all = [], []
    for y in range(y0, now.year + 1):
        body = _hd_zip(pair, y)
        if body is not None:
            t, c = _parse_hd(body)
            ts_all.append(t)
            cl_all.append(c)
        elif y == now.year:
            for mo in range(1, now.month):
                b = _hd_zip(pair, y, mo)
                if b is not None:
                    t, c = _parse_hd(b)
                    ts_all.append(t)
                    cl_all.append(c)
        time.sleep(1)
    if not ts_all:
        return 0
    ts = np.concatenate(ts_all)
    cl = np.concatenate(cl_all)
    order = np.argsort(ts, kind="stable")
    np.savez_compressed(dest, ts=ts[order], close=cl[order])
    return len(ts)


# {
#   "責務": {"fetch_binance": "Binance現物USDT建ての1分足を月ごとに取り、終値と売買代金のnpzにする"},
#   "引数": {"sym": "銘柄(BNBなど)", "out": "出力先", "start": "開始(年,月)"},
#   "戻り値": {"rows": "行数"}
# }
def fetch_binance(sym, out: Path, start=(2022, 6)):
    dest = out / f"bn_{sym}.npz"
    if dest.exists():
        return -1
    now = datetime.now(timezone.utc)
    ts_all, cl_all, qv_all = [], [], []
    y, m = start
    while (y, m) < (now.year, now.month):
        url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}USDT/1m/{sym}USDT-1m-{y}-{m:02d}.zip"
        body = _get(url, tries=2)
        if body is not None:
            z = zipfile.ZipFile(io.BytesIO(body))
            arr = np.loadtxt(
                io.StringIO(z.read(z.namelist()[0]).decode()), delimiter=",", usecols=(0, 4, 7)
            )
            t = arr[:, 0].astype(np.int64)
            t = np.where(t > 10**14, t // 1000, t)  # 2025年以降はマイクロ秒
            ts_all.append(t)
            cl_all.append(arr[:, 1])
            qv_all.append(arr[:, 2])
        m += 1
        if m == 13:
            y, m = y + 1, 1
    if not ts_all:
        return 0
    np.savez_compressed(
        dest, ts=np.concatenate(ts_all), close=np.concatenate(cl_all), qv=np.concatenate(qv_all)
    )
    return int(sum(len(t) for t in ts_all))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--what", choices=["fx", "bn", "all"], default="all")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as ex:
        if a.what in ("fx", "all"):
            for p, n in zip(PAIRS, ex.map(lambda p: fetch_pair(p, a.out), PAIRS)):
                print("fx", p, n, flush=True)
        if a.what in ("bn", "all"):
            for s, n in zip(BN_SYMBOLS, ex.map(lambda s: fetch_binance(s, a.out), BN_SYMBOLS)):
                print("bn", s, n, flush=True)
    print("done", flush=True)
