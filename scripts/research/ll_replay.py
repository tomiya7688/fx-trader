# 先行遅行の判断部品(LeadLagEngine)を、1日の実約定で動かし、一括計算(ll6.py)の結果と比べる
# 使い方: python ll_replay.py 日付 銘柄 [作業フォルダ]   (遅れ1秒の設定)
import datetime as dt
import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from fx_trader.strategies.leadlag_engine import EngineSettings, LeadLagEngine

D, SYM = dt.date.fromisoformat(sys.argv[1]), sys.argv[2]
WORK = sys.argv[3] if len(sys.argv) > 3 else "/tmp/llrw"
os.makedirs(WORK, exist_ok=True)
gp, bp = f"{WORK}/g.csv.gz", f"{WORK}/b.zip"
UA = ["curl", "-s", "-m", "180", "-A", "fx-trader-research", "-o"]
subprocess.run(
    [*UA, gp, f"https://api.coin.z.com/data/trades/{SYM}/{D:%Y/%m}/{D:%Y%m%d}_{SYM}.csv.gz"],
    check=False,
)
subprocess.run(
    [
        *UA,
        bp,
        f"https://data.binance.vision/data/spot/daily/aggTrades/{SYM}USDT/{SYM}USDT-aggTrades-{D}.zip",
    ],
    check=False,
)
g = pd.read_csv(gp)
g["t"] = pd.to_datetime(g["timestamp"]).astype("datetime64[ms]").astype("int64") / 1e3
b = pd.read_csv(io.BytesIO(zipfile.ZipFile(bp).read(f"{SYM}USDT-aggTrades-{D}.csv")), header=None)
if not str(b.iloc[0, 0]).isdigit():
    b = b.iloc[1:].astype(float)
tt = b[5].astype(float)
b["t"] = np.where(tt > 1e14, tt / 1e6, tt / 1e3)
ev = [(t, 0, float(p), 0) for t, p in zip(b["t"], b[1].astype(float), strict=True)]
ev += [
    (t, 1, float(p), 1 if s == "BUY" else -1)
    for t, p, s in zip(g["t"], g["price"], g["side"], strict=True)
]
ev.sort(key=lambda e: (e[0], e[1]))
eng = LeadLagEngine(EngineSettings(delay=1))
for t, kind, p, s in ev:
    eng.on_binance(t, p) if kind == 0 else eng.on_gmo(t, p, s)
pn = np.array([x.pnl_bp for x in eng.trades])
print(
    f"{D} {SYM} 取引{len(pn)} 平均{pn.mean():+.2f}bp 日合計{pn.sum():+.0f}bp 勝ち取引{(pn > 0).mean() * 100:.0f}%"
)
