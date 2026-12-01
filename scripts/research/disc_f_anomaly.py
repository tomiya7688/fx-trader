# 探索(f): 異常(出来高・価格・取引件数・テイカー偏り・BinanceとGMOの差・範囲)の後の動き
# 異常 = 直近の基準(過去864本=3日)に対するz値が閾値を超えた時点。後の動きは継続か反転か、をすべての組で測る
import numpy as np
from scipy import stats as st

from disc_load import load_ds
from fx_trader.discovery.stats import bh_fdr, bonferroni_z, record_trials
from fx_trader.discovery.validate import evaluate

ds = load_ds()
names = ds.names


def col(n):
    return ds.X[:, names.index(n)]


# 異常の定義: 特徴 f の、銘柄ごとの順位が上位2%/下位2%、5%/下位5%。向きは『直近の動きの向き(own_rg_sum_w)』か『特徴自体の符号』
feats = [
    n
    for n in names
    if n.startswith("own_")
    and any(
        k in n
        for k in (
            "lvol_mean",
            "lq_mean",
            "ltr_mean",
            "tk_mean",
            "gap_mean",
            "rng_mean",
            "ab_mean",
            "std",
            "skew",
            "kurt",
            "stale_mean",
        )
    )
]
dirs = [n for n in names if n.startswith("own_rg_sum_") and n.endswith(("_3", "_12", "_48"))]
print("異常の特徴", len(feats), "向きの基準", len(dirs))
from scipy.stats import rankdata

rows = []
ntest = 0
cache = {}
for f in feats:
    c = col(f)
    ok = np.isfinite(c)
    r = np.full(len(c), np.nan)
    for s in range(4):
        m = ok & (ds.sym == s)
        if m.sum() > 5000:
            r[m] = rankdata(c[m]) / m.sum()
    cache[f] = r
for f in feats:
    r = cache[f]
    for q in (0.02, 0.05):
        for side, mask in (("上", r >= 1 - q), ("下", r <= q)):
            for d in dirs:
                dv = col(d)
                for mode in ("継続", "反転"):
                    sg = np.sign(dv) * (1 if mode == "継続" else -1)
                    pos = np.where(mask & np.isfinite(dv), sg, 0.0)
                    for key in ((12, 1), (48, 1)):
                        y = ds.y[key]
                        m = (pos != 0) & np.isfinite(y)
                        if m.sum() < 800:
                            continue
                        g = pos[m] * np.clip(y[m], *np.nanquantile(y, [0.001, 0.999]))
                        t = g.mean() / (g.std() / np.sqrt(m.sum()))
                        ntest += 1
                        rows.append((t, f, q, side, d, mode, key, int(m.sum()), float(g.mean())))
record_trials(
    "f_anomaly",
    ntest,
    f"異常特徴{len(feats)}×分位2×側2×向き基準{len(dirs)}×継続/反転2×目標2(件数800未満は除く)",
)
p = np.array([2 * st.norm.sf(abs(r[0])) for r in rows])
rej, padj = bh_fdr(p, 0.05)
zb = bonferroni_z(ntest)
print(
    "検定",
    ntest,
    "FDR通過",
    int(rej.sum()),
    "Bonf z",
    round(zb, 2),
    "Bonf通過",
    int((np.abs([r[0] for r in rows]) >= zb).sum()),
)
# 費用(2bp)を超える平均のもの
cand = [r for r, j in zip(rows, rej, strict=True) if j and abs(r[8]) > 2.0]
cand.sort(key=lambda r: -abs(r[0]))
print("FDR通過かつ粗い平均が費用超え", len(cand))
shown = 0
seen = set()
for t, f, q, side, d, mode, key, n, mean in cand:
    pos = np.where((cache[f] >= 1 - q) if side == "上" else (cache[f] <= q), 1.0, 0.0)
    dv = col(d)
    pos = pos * np.sign(dv) * (1 if mode == "継続" else -1)
    pos[~np.isfinite(dv)] = 0
    rep = evaluate(ds, pos, key)
    record_trials("f_anomaly_validate", 1, "")
    if shown < 25:
        print(f, f"{q}{side}", d, mode, key, f"粗t={t:.1f}", rep.line())
        shown += 1
