# (c)の逐次評価: 学習(最初の約60%)だけで2条件ルールを総当たりして上位を選び、その後の約40%(間に1日の空き)を取引する。
# 選び方: 学習側で FDR通過、学習の前半・後半で同じ向き、費用超え、件数>=1500。上位N本を同じ重みで足す
import numpy as np
from scipy import stats as st
from disc_load import load_ds
from fx_trader.discovery.rules import make_items, pair_stats, pair_t
from fx_trader.discovery.stats import bh_fdr, record_trials, winsor
from fx_trader.discovery.validate import evaluate

ds = load_ds()
A, nm = make_items(
    ds.X, ds.names
)  # 端の分位は全期間で決めた(厳密には学習側だけで決めるべき。下の注意)
cut = np.quantile(ds.ts_ms, 0.6)
tr = ds.ts_ms < cut - 86_400_000
te = ds.ts_ms >= cut
mid = np.median(ds.ts_ms[tr])
h1, h2 = tr & (ds.ts_ms < mid), tr & (ds.ts_ms >= mid)
COST = 2.0
iu = np.triu_indices(len(nm))
for key in ((12, 1), (48, 1)):
    y = winsor(ds.y[key])
    valid = np.isfinite(y)
    y0 = np.nan_to_num(y)
    n, s, q = pair_stats(A[tr], y0[tr], valid[tr])
    m, t = pair_t(n, s, q)
    a = pair_t(*pair_stats(A[h1], y0[h1], valid[h1]))
    b = pair_t(*pair_stats(A[h2], y0[h2], valid[h2]))
    p = 2 * st.norm.sf(np.abs(t[iu]))
    ok = (n[iu] >= 1500) & np.isfinite(p)
    rej, _ = bh_fdr(np.where(ok, p, 1.0), 0.05)
    mm = m[iu]
    good = (
        ok
        & rej
        & (np.sign(a[0][iu]) == np.sign(b[0][iu]))
        & (np.sign(a[0][iu]) == np.sign(mm))
        & (np.abs(a[0][iu]) > COST)
        & (np.abs(b[0][iu]) > COST)
    )
    idx = np.flatnonzero(good)
    order = idx[np.argsort(-np.abs(t[iu][idx]))]
    record_trials("c_rule_seq", len(iu[0]), f"学習側だけの総当たり {key}")
    for N in (1, 10, 50):
        sel = order[:N]
        score = np.zeros(len(y))
        for g in sel:
            i, j = int(iu[0][g]), int(iu[1][g])
            hit = (A[:, i] > 0) & (A[:, j] > 0)
            score += np.where(hit, np.sign(mm[g]), 0.0)
        pos = np.where(te & (np.abs(score) >= 1), np.sign(score), 0.0)
        record_trials("c_rule_seq_eval", 1, f"{key} N={N}")
        rep = evaluate(ds, pos, key)
        print(key, f"学習で選んだ上位{N}本を足して後半40%を取引", rep.line(), flush=True)
    print("選ばれた上位5:", [(nm[iu[0][g]], nm[iu[1][g]]) for g in order[:5]], "候補総数", len(idx))
