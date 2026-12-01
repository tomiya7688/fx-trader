# 探索(b): 特徴を総当たりし、日でまとめたt値のBH-FDRとBonferroniで選ぶ
# 各特徴を行内の順位(-1〜1)にして、先の損益(winsor、bp)との積を日ごとに足し、t値。試した数=特徴数×目標数
import json
import sys

import numpy as np
from scipy import stats as st
from scipy.stats import rankdata

from disc_load import load_ds
from fx_trader.discovery.stats import bh_fdr, bonferroni_z, day_sums, record_trials, winsor

ds = load_ds()
X, day = ds.X, ds.day
n, p = X.shape
Z = np.full((n, p), np.nan, dtype=np.float32)
for j in range(p):
    col = X[:, j]
    ok = np.isfinite(col)
    if ok.sum() > 1000:
        r = rankdata(col[ok]) / ok.sum()
        Z[ok, j] = (2 * r - 1).astype(np.float32)
out = []
ntest = 0
for key, y in ds.y.items():
    yw = winsor(y) / np.nanstd(y)
    yw = np.nan_to_num(yw)
    ok_y = np.isfinite(y)
    prod = np.nan_to_num(Z) * (yw * ok_y)[:, None]
    sums, ud = day_sums(prod, day)
    m = sums.mean(0)
    sd = sums.std(0, ddof=1)
    t = m / (sd / np.sqrt(len(ud)) + 1e-12)
    pv = 2 * st.norm.sf(np.abs(t))
    ntest += p
    rej, padj = bh_fdr(pv, 0.05)
    # 前半・後半(日の中央で分ける)の符号一致
    h = len(ud) // 2
    t1 = sums[:h].mean(0) / (sums[:h].std(0, ddof=1) / np.sqrt(h) + 1e-12)
    t2 = sums[h:].mean(0) / (sums[h:].std(0, ddof=1) / np.sqrt(len(ud) - h) + 1e-12)
    for j in range(p):
        out.append(
            dict(
                key=list(key),
                name=ds.names[j],
                t=float(t[j]),
                p=float(pv[j]),
                padj=float(padj[j]),
                fdr=bool(rej[j]),
                t_first=float(t1[j]),
                t_second=float(t2[j]),
            )
        )
record_trials("b_feature_scan", ntest, f"特徴{p}本×目標{len(ds.y)}(H,遅れ)。日でまとめたIC t値")
zb = bonferroni_z(ntest)
sig = [o for o in out if o["fdr"]]
bon = [o for o in out if abs(o["t"]) >= zb]
cons = [
    o
    for o in sig
    if np.sign(o["t_first"]) == np.sign(o["t_second"]) == np.sign(o["t"])
    and min(abs(o["t_first"]), abs(o["t_second"])) > 1.64
]
print(
    "tests",
    ntest,
    "bonf z",
    round(zb, 2),
    "FDR通過",
    len(sig),
    "Bonf通過",
    len(bon),
    "前後半とも一致(|t|>1.64)",
    len(cons),
)
for o in sorted(cons, key=lambda o: -abs(o["t"]))[:40]:
    print(o["key"], o["name"], round(o["t"], 2), round(o["t_first"], 2), round(o["t_second"], 2))
json.dump(
    out,
    open(
        "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/b_scan.json", "w"
    ),
)
