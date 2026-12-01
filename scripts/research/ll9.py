# 先行遅行の銘柄拡張(P24): 先行元(binance/bybit/okx)→GMO(現物 or レバレッジ)を、ll6と同じ仕様で銘柄ごとに測る
# 仕様は固定(窓10秒、直前1時間の変動の3倍、保有30秒、遅れ1・3秒)。ll6と同じ判定ロジックを複数の銘柄・先行元へ一般化したもの
# 使い方: python ll9.py 開始日 終了日 出力CSV 銘柄カンマ区切り 先行元カンマ区切り [作業フォルダ]
# 出力: 出力CSV(取引)と、出力CSVの末尾を _spread.csv に変えた売買差の記録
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
SYMS = sys.argv[4].split(",")
LEADS = sys.argv[5].split(",")
WORK = sys.argv[6] if len(sys.argv) > 6 else "/tmp/ll9w"
os.makedirs(WORK, exist_ok=True)
W, THR, HOLD, LAGS, TRAIL = 10, 3.0, 30, (1, 3), 3600
VENUES = {"spot": "", "lev": "_JPY"}


# {
#   "責務": {"fetch": "URLをファイルに保存する(既にあれば再取得しない)"},
#   "引数": {"url": "取得元", "path": "保存先"},
#   "戻り値": {"ok": "取得できて1KB超ならTrue"},
#   "副作用": ["curlでネットワークを使う"]
# }
def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 200:
        return True
    subprocess.run(
        ["curl", "-s", "-m", "180", "-A", "fx-trader-research", "-o", path, url], check=False
    )
    return os.path.exists(path) and os.path.getsize(path) > 200


# {
#   "責務": {"tsec": "日時の列を秒(小数)のエポックへ"}, "引数": {"x": "日時の列"}, "戻り値": {"t": "秒"}
# }
def tsec(x):
    return pd.to_datetime(x).dt.floor("ms").astype("datetime64[ms]").astype("int64") / 1e3


# {
#   "責務": {"load_gmo": "GMOの1日の約定(時刻・価格・向き)を取る。無ければNone"},
#   "引数": {"sym": "GMOの銘柄名(例 XRP, XRP_JPY)", "d": "日付"}, "戻り値": {"df": "t, price, side"}
# }
def load_gmo(sym, d):
    p = f"{WORK}/g_{sym}_{d}.csv.gz"
    if not fetch(f"https://api.coin.z.com/data/trades/{sym}/{d:%Y/%m}/{d:%Y%m%d}_{sym}.csv.gz", p):
        return None
    try:
        g = pd.read_csv(p)
    except Exception:
        return None
    os.remove(p)
    if len(g) == 0:
        return None
    g["t"] = tsec(g["timestamp"])
    return g[["t", "price", "side"]].sort_values("t")


# {
#   "責務": {"load_lead": "先行元の1日の約定(時刻秒・価格)を取る。取引所ごとの形式の違いを吸収する"},
#   "引数": {"lead": "binance/bybit/okx", "sym": "基軸の名前(XRPなど)", "d": "日付"}, "戻り値": {"df": "t, price。無ければNone"}
# }
def load_lead(lead, sym, d):
    if lead == "binance":
        p = f"{WORK}/b_{sym}_{d}.zip"
        if not fetch(
            f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip",
            p,
        ):
            return None
        b = pd.read_csv(
            io.BytesIO(zipfile.ZipFile(p).read(f"{sym}USDT-aggTrades-{d}.csv")), header=None
        )
        os.remove(p)
        if not str(b.iloc[0, 0]).isdigit():
            b = b.iloc[1:].astype(float)
        tt = b[5].astype(float)
        return pd.DataFrame(
            {"t": np.where(tt > 1e14, tt / 1e6, tt / 1e3), "price": b[1].astype(float)}
        ).sort_values("t")
    if lead == "bybit":
        p = f"{WORK}/y_{sym}_{d}.csv.gz"
        if not fetch(f"https://public.bybit.com/spot/{sym}USDT/{sym}USDT_{d}.csv.gz", p):
            return None
        b = pd.read_csv(p)
        os.remove(p)
        return pd.DataFrame(
            {"t": b["timestamp"].astype(float) / 1e3, "price": b["price"].astype(float)}
        ).sort_values("t")
    if lead == "okx":
        p = f"{WORK}/o_{sym}_{d}.zip"
        if not fetch(
            f"https://www.okx.com/cdn/okex/traderecords/trades/daily/{d:%Y%m%d}/{sym}-USDT-trades-{d}.zip",
            p,
        ):
            return None
        z = zipfile.ZipFile(p)
        b = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), encoding="utf-8")
        os.remove(p)
        return pd.DataFrame(
            {"t": b["created_time"].astype(float) / 1e3, "price": b["price"].astype(float)}
        ).sort_values("t")
    raise ValueError(lead)


# {
#   "責務": {"lead_signal": "先行元の約定から、1秒ごとの対数価格・10秒の変化・直前1時間の標準偏差・合図を作る"},
#   "引数": {"b": "先行元の約定", "t0": "開始秒", "n": "秒数"},
#   "戻り値": {"pw": "10秒の変化", "sd": "直前1時間の標準偏差", "sig": "合図(+1/-1/0)"}
# }
def lead_signal(b, t0, n):
    idx = (b.t.values - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    s = np.full(n, np.nan)
    s[idx[ok]] = np.log(b.price.values[ok].astype(float))
    bp = pd.Series(s).ffill().values
    pw = np.r_[np.full(W, np.nan), bp[W:] - bp[:-W]]
    sd = pd.Series(pw).rolling(TRAIL, min_periods=TRAIL).std().shift(1).values
    sig = np.where(np.abs(pw) > THR * sd, np.sign(pw), 0)
    sig[np.isnan(sd)] = 0
    return pw, sd, sig


# {
#   "責務": {"trade": "合図ごとに、GMOの同じ向きの約定で入り、30秒後の逆向きの約定で出た時の損益(bp)を返す"},
#   "引数": {"g": "GMOの約定", "t0": "開始秒", "pw": "10秒の変化", "sd": "標準偏差", "sig": "合図"},
#   "戻り値": {"out": "遅れ→[(出の秒, 損益bp, z, 入値, 出値)]"}
# }
def trade(g, t0, pw, sd, sig):
    gt, gpx = g.t.values, g.price.values.astype(float)
    buy = g.side.values == "BUY"
    tb, pb, ts_, ps_ = gt[buy], gpx[buy], gt[~buy], gpx[~buy]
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


# {
#   "責務": {"spread_proxy": "1分ごとの買い約定の平均価格と売り約定の平均価格の差(bp)の中央値。実効スプレッドの近似"},
#   "引数": {"g": "GMOの約定"}, "戻り値": {"bp": "中央値(両方ある分が無ければnan)", "n": "約定数"}
# }
def spread_proxy(g):
    m = (g.t // 60).astype(int)
    a = g.assign(m=m).groupby(["m", "side"]).price.mean().unstack()
    if "BUY" not in a or "SELL" not in a:
        return float("nan"), len(g)
    a = a.dropna()
    if len(a) == 0:
        return float("nan"), len(g)
    return float(np.median((a["BUY"] - a["SELL"]) / ((a["BUY"] + a["SELL"]) / 2)) * 1e4), len(g)


if not os.path.exists(OUT):
    open(OUT, "w").write("lead,sym,venue,lag,ts_s,pnl_bp,z,entry_px,exit_px\n")
SP = OUT.replace(".csv", "_spread.csv")
if not os.path.exists(SP):
    open(SP, "w").write("lead,sym,venue,day,gmo_trades,spread_bp\n")
d = dt.date.fromisoformat(START)
end = dt.date.fromisoformat(END)
while d <= end:
    for sym in SYMS:
        gs = {v: load_gmo(sym + suf, d) for v, suf in VENUES.items()}
        for lead in LEADS:
            gs_ok = {v: g for v, g in gs.items() if g is not None}
            if not gs_ok:
                continue
            b = load_lead(lead, sym, d)
            if b is None or len(b) < 100:
                print(d, sym, lead, "先行元なし", flush=True)
                continue
            for v, g in gs_ok.items():
                t0 = int(max(g.t.min(), b.t.min())) + 1
                t1 = int(min(g.t.max(), b.t.max())) - 1
                n = t1 - t0
                res = {}
                if n >= 3 * TRAIL:
                    pw, sd, sig = lead_signal(b, t0, n)
                    res = trade(g, t0, pw, sd, sig)
                with open(OUT, "a") as f:
                    for lag, rows in res.items():
                        for t, p, z, en, ex in rows:
                            f.write(f"{lead},{sym},{v},{lag},{t:.0f},{p:.4f},{z:.2f},{en},{ex}\n")
                sp, ng = spread_proxy(g)
                with open(SP, "a") as f:
                    f.write(f"{lead},{sym},{v},{d},{ng},{sp:.3f}\n")
            print(d, sym, lead, {v: len(g) for v, g in gs_ok.items()}, flush=True)
    d += dt.timedelta(days=1)
