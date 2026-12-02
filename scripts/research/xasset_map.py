# {
#   "責務": {"xasset_map": "FX5銘柄と暗号資産11銘柄の全組(16×16)で、『ある銘柄の過去の動き→別の銘柄の先の動き』を、時間足のキャッシュだけで総当たりに測る(生データからの関係の地図)"},
#   "補足": [
#     "特徴=銘柄jの過去k時間の対数収益を直近の荒さで割った値、目的=銘柄iの先h時間の対数収益を荒さで割った値。積の平均がICに比例する(各時刻の積の系列にNewey-West t)",
#     "判断は足の終わりで、特徴は判断時刻までの足だけを使う。FXが閉まる週末は、FX側がNaNなので暗号資産→月曜のFXの関係は『週明けの最初の足』で別に測る(--weekend)",
#     "期間: FXと暗号資産が重なる2021-04以降を、発見(〜2023-06)・確認(2023-07〜2024)・直近(2025〜2026-08-28)に分ける。2026-08-29以降は使わない",
#     "試した組の数(2304)をすべて数え、発見のp値でBenjamini-Hochberg。確認で同じ向きかつ|t|>=2になった割合が『複製率』",
#     "使い方: .venv/Scripts/python.exe scripts/research/xasset_map.py"
#   ]
# }
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat

CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
OUT = Path(__file__).resolve().parents[2] / "results" / "layers"
FX = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD")
CRYPTO = (
    "BTC_JPY",
    "ETH_JPY",
    "XRP_JPY",
    "SOL_JPY",
    "DOGE_JPY",
    "LTC_JPY",
    "BCH_JPY",
    "ADA_JPY",
    "DOT_JPY",
    "LINK_JPY",
    "ATOM_JPY",
)
HOLDOUT = pd.Timestamp("2026-08-29")
SPLIT = {
    "disc": ("2021-04-01", "2023-07-01"),
    "conf": ("2023-07-01", "2025-01-01"),
    "recent": ("2025-01-01", "2026-08-29"),
}
LAGS = (1, 4, 24)
HORIZONS = (1, 4, 24)


# {
#   "責務": {"load_all": "FXの中値と暗号資産の終値を、1時間ごとの共通の格子に並べた対数価格の表にする"},
#   "引数": {},
#   "戻り値": {"logc": "対数終値の表(行=足の始まり、列=21銘柄、取引が無い足はNaN)"}
# }
def load_all() -> pd.DataFrame:
    cols = {}
    for s in FX:
        b, a = np.load(CACHE / f"fxcm_{s}_bid_1h.npz"), np.load(CACHE / f"fxcm_{s}_ask_1h.npz")
        sb = pd.Series(b["c"], index=pd.to_datetime(b["t"], unit="ms"))
        sa = pd.Series(a["c"], index=pd.to_datetime(a["t"], unit="ms"))
        idx = sb.index.intersection(sa.index)
        cols[s] = (sb[idx] + sa[idx]) / 2
    for s in CRYPTO:
        d = np.load(CACHE / f"gmo_crypto_{s}_trade_1h.npz")
        cols[s] = pd.Series(d["c"], index=pd.to_datetime(d["t"], unit="ms"))
    c = pd.DataFrame(cols)
    c = c[(c.index >= pd.Timestamp("2021-04-01")) & (c.index < HOLDOUT)]
    c = c.reindex(pd.date_range(c.index.min(), c.index.max(), freq="h"))
    return np.log(c)


def main() -> None:
    t0 = time.time()
    logc = load_all()
    r1 = logc.diff()
    vol = r1.rolling(168, min_periods=72).std()
    feats, targs = {}, {}
    for k in LAGS:
        feats[k] = (logc - logc.shift(k)) / (vol * math.sqrt(k))
    for h in HORIZONS:
        targs[h] = (logc.shift(-h) - logc) / (vol * math.sqrt(h))
    names = list(logc.columns)
    cells = []
    for h in HORIZONS:
        y = targs[h].clip(-5, 5)
        for k in LAGS:
            x = feats[k].clip(-5, 5)
            for j in names:
                xj = x[j]
                for i in names:
                    prod = xj * y[i]
                    row = {"source": j, "target": i, "lag": k, "h": h}
                    for pname, (a, b) in SPLIT.items():
                        sel = (prod.index >= pd.Timestamp(a)) & (prod.index < pd.Timestamp(b))
                        v = prod[sel].dropna().to_numpy()
                        if len(v) < 500 or (i == j and False):
                            row[pname] = None
                            continue
                        ht = hac_tstat(v, lags=max(h, k))
                        row[pname] = {
                            "n": len(v),
                            "ic": round(ht["mean"], 5),
                            "t": round(ht["t"], 2),
                            "p": ht["p"],
                        }
                    cells.append(row)
        print(f"h={h} 完了 {time.time() - t0:.0f}秒", flush=True)
    pv = np.array([c["disc"]["p"] if c["disc"] else 1.0 for c in cells])
    bh = benjamini_hochberg(pv, q=0.05)
    for c, rej, adj in zip(cells, bh["reject"], bh["adj_p"], strict=True):
        c["bh"] = bool(rej)
        c["adj_p"] = float(adj)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "xasset_map.json").write_text(
        json.dumps({"n_cells": len(cells), "cells": cells}, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    print(f"セル数 {len(cells)}、秒 {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
