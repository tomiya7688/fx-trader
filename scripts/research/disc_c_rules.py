# 探索(c): 2条件のルールを総当たり(行列積)。前半・後半で同じ向きかつ費用を超えるものを、日でまとめて検証
import numpy as np
from disc_load import load_ds
from fx_trader.discovery.rules import make_items, pair_stats, pair_t, rule_position
from fx_trader.discovery.stats import bh_fdr, bonferroni_z, record_trials, winsor
from fx_trader.discovery.validate import evaluate
from scipy import stats as st

ds = load_ds()
A, nm = make_items(ds.X, ds.names)
print("項目", len(nm), flush=True)
mid = np.median(ds.ts_ms)
halves = (ds.ts_ms < mid, ds.ts_ms >= mid)
COST = 2.0
cands = []
ntests = 0
import sys

KEYS = {"12": (12, 1), "48": (48, 1)}
for key in [KEYS[a] for a in sys.argv[1:]]:
    y = winsor(ds.y[key])
    valid = np.isfinite(y)
    y0 = np.nan_to_num(y)
    n, s, q = pair_stats(A, y0, valid)
    m, t = pair_t(n, s, q)
    # 半分ずつ
    res = []
    for h in halves:
        res.append(pair_t(*pair_stats(A[h], y0[h], valid[h])))
    iu = np.triu_indices(len(nm))  # 対角=1条件、上三角=2条件
    ntests_k = len(iu[0])
    ntests += ntests_k
    p = 2 * st.norm.sf(np.abs(t[iu]))
    ok = (n[iu] >= 1500) & np.isfinite(p)
    rej, padj = bh_fdr(np.where(ok, p, 1.0), 0.05)
    m1, t1 = res[0][0][iu], res[0][1][iu]
    m2, t2 = res[1][0][iu], res[1][1][iu]
    mm = m[iu]
    good = (
        ok
        & rej
        & (np.sign(m1) == np.sign(m2))
        & (np.sign(m1) == np.sign(mm))
        & (np.abs(m1) > COST)
        & (np.abs(m2) > COST)
        & (np.abs(t1) > 1.64)
        & (np.abs(t2) > 1.64)
    )
    print(
        key,
        "検定",
        ntests_k,
        "FDR通過",
        int((ok & rej).sum()),
        "前後半一致かつ費用超え",
        int(good.sum()),
        flush=True,
    )
    for g in np.flatnonzero(good):
        cands.append(
            (abs(t[iu][g]), key, int(iu[0][g]), int(iu[1][g]), float(mm[g]), int(n[iu][g]))
        )
record_trials(
    "c_rule_pairs", ntests, f"項目{len(nm)}の1〜2条件(上三角)×目標2。件数1500以上のみ検定"
)
cands.sort(reverse=True)
print("候補", len(cands))
seen = 0
for tt, key, i, j, mean, nn in cands[:200]:
    idx = (i,) if i == j else (i, j)
    pos = rule_position(A, idx, np.sign(mean))
    rep = evaluate(ds, pos, key)
    seen += 1
    if seen <= 30 or (rep.t > 3.0 and rep.t_first > 1.64 and rep.t_second > 1.64):
        print(key, " & ".join(nm[k] for k in idx), f"粗mean={mean:+.1f}", rep.line())
record_trials("c_rule_validate", seen, "候補の日でまとめた検証")
