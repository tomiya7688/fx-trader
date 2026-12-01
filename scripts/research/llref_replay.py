# 先行遅行の改善の選択肢を、判断部品(LeadLagEngine)で1日の実約定に流し、既定の設定と並べる(研究の経路計算との整合の確認)
# 使い方: python llref_replay.py 日付 銘柄 [作業フォルダ]   (GMOはレバレッジ取引 {銘柄}_JPY)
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
WORK = sys.argv[3] if len(sys.argv) > 3 else "/tmp/llref_rw"
os.makedirs(WORK, exist_ok=True)
gp, bp = f"{WORK}/g.csv.gz", f"{WORK}/b.zip"
UA = ["curl", "-s", "-m", "300", "-A", "fx-trader-research", "-o"]
subprocess.run(
    [
        *UA,
        gp,
        f"https://api.coin.z.com/data/trades/{SYM}_JPY/{D:%Y/%m}/{D:%Y%m%d}_{SYM}_JPY.csv.gz",
    ],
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
CFG = {
    "既定": {},
    "戻り2": {"revert_bp": 2.0},
    "追随残量2+利確4+戻り2+z比例": {
        "min_catch_bp": 2.0,
        "target_bp": 4.0,
        "revert_bp": 2.0,
        "size_by_z": True,
        "size_ref_z": 4.0,
        "size_cap": 3.0,
    },
}
engines = {k: LeadLagEngine(EngineSettings(delay=1, **v)) for k, v in CFG.items()}
for t, kind, p, s in ev:
    for e in engines.values():
        e.on_binance(t, p) if kind == 0 else e.on_gmo(t, p, s)
for k, e in engines.items():
    pn = np.array([x.pnl_bp for x in e.trades])
    sz = np.array([x.size for x in e.trades])
    print(
        f"{D} {SYM} [{k}] 取引{len(pn)} 1回{pn.mean():+.2f}bp 大きさ加重の日合計{(pn * sz).sum():+.0f}bp 勝ち取引{(pn > 0).mean() * 100:.0f}% 最悪の1回{pn.min():+.0f}bp 出の理由{pd.Series([x.reason for x in e.trades]).value_counts().to_dict()}"
    )
os.remove(gp)
os.remove(bp)
