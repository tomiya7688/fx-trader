# (b)の続き: FDR+前後半一致の特徴を、両端の取引にして費用後で検証。全探索手順の逐次評価も出す
import json
import numpy as np
from disc_load import load_ds
from fx_trader.discovery.stats import record_trials, total_trials, bonferroni_z
from fx_trader.discovery.validate import evaluate, walk_forward_scan

ds = load_ds()
sc = json.load(
    open("/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/b_scan.json")
)
cons = [
    o for o in sc if o["fdr"] and np.sign(o["t_first"]) == np.sign(o["t_second"]) == np.sign(o["t"])
]
best = {}
for o in cons:
    best.setdefault(o["name"], o)
names = {n: i for i, n in enumerate(ds.names)}
from scipy.stats import rankdata

res = []
ntr = 0
for nm, o in best.items():
    col = ds.X[:, names[nm]]
    ok = np.isfinite(col)
    r = np.full(len(col), np.nan)
    r[ok] = rankdata(col[ok]) / ok.sum()
    for tail in (0.1, 0.2):
        for key in ((12, 1), (48, 1)):
            sg = np.sign(o["t"])
            pos = np.where(r >= 1 - tail, sg, np.where(r <= tail, -sg, 0.0))
            pos[~ok] = 0
            rep = evaluate(ds, pos, key)
            ntr += 1
            res.append((rep.t, nm, tail, key, rep))
record_trials("b_tail_strategy", ntr, "FDR通過特徴の両端取引(分位2×目標2)")
res.sort(key=lambda x: -x[0])
for t, nm, tail, key, rep in res[:25]:
    print(nm, tail, key, rep.line())
import sys

if "--wf" not in sys.argv:
    sys.exit()
print("--- 逐次(全特徴の総当たり→四半期ごとに上位5)")
for key in ((12, 1), (48, 1)):
    for tail in (0.1, 0.2):
        pos, picks = walk_forward_scan(ds, key, 5, tail)
        rep = evaluate(ds, pos, key)
        record_trials("b_walkforward", 1, f"{key},{tail}")
        print(key, tail, rep.line())
print(list(picks.items())[-3:])
