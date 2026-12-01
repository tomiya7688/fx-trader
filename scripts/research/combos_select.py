# 段2: 候補の日損益の流れから、個数の上限なしで組み合わせを選ぶ(前向き貪欲・後ろ向き削除・ビーム・遺伝的)、重みの最適化、場面ごとの選択、個数と日勝率の関係
# 使い方: python combos_select.py cr   (combos_scan.py の後)。選択は四半期ごとに過去の日だけで行い、その四半期の成績を並べる(未来を使わない)
import pickle, sys, time, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/src")
from fx_trader.predict import combos as C
from fx_trader.integration.streams import Stream, save_streams

warnings.filterwarnings("ignore")
KIND = sys.argv[1]
SD = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/"
P = pickle.load(open(SD + f"combo/scan_{KIND}.pkl", "rb"))
R, DAILY, CNT, day0, nd, dq = (
    P["R"],
    P["DAILY"].astype(float),
    P["CNT"].astype(float),
    P["day0"],
    P["nd"],
    P["dq"],
)
rng = np.random.default_rng(0)
ok = (R.ok & (R.ddays >= 100)).values
idx = np.where(ok)[0]
D = DAILY[idx]
Cn = CNT[idx]
labels = R.label.values[idx]
fams = R.fam.values[idx]
print("候補の流れ", len(idx), "日数", nd, flush=True)
Q = np.unique(dq)
WARM = 4
test_q = Q[WARM:]
Z90 = 1.645


def wilson_lo(w, n, z=Z90):
    n = np.asarray(n, dtype=float)
    w = np.asarray(w, dtype=float)
    nn = np.maximum(n, 1)
    p = w / nn
    d = 1 + z * z / nn
    r = (p + z * z / (2 * nn) - z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn))) / d
    return np.where(n < 1, 0.0, r) if r.ndim else (float(r) if n >= 1 else 0.0)


def summarize(pnl, act):
    x = pnl[act]
    if len(x) < 5:
        return dict(days=len(x))
    sd = x.std(ddof=1)
    lo = np.sort(x)[: max(1, int(len(x) * 0.05))].mean()
    return dict(
        days=len(x),
        win=(x > 0).mean(),
        lo=wilson_lo((x > 0).sum(), len(x)),
        sharpe=x.mean() / sd if sd > 0 else np.nan,
        worst=x.min(),
        mean=x.mean(),
        cvar5=lo,
    )


def crit_matrix(cur_p, cur_a, Pm, Am):
    # 現在の合計に各候補を足した時の、勝った日数と稼働日数(候補ごと)
    tot = cur_p[:, None] + Pm
    act = (cur_a[:, None] + Am) > 0
    n = act.sum(0)
    w = ((tot > 0) & act).sum(0)
    return wilson_lo(w.astype(float), n.astype(float)), n


def prep(pastmask, top=120, mindays=30):
    act = Cn[:, pastmask] > 0
    n = act.sum(1)
    x = np.where(act, D[:, pastmask], 0)
    m = x.sum(1) / np.maximum(n, 1)
    v = (np.where(act, (D[:, pastmask] - m[:, None]) ** 2, 0)).sum(1) / np.maximum(n - 1, 1)
    sh = np.where((n >= mindays) & (v > 0), m / np.sqrt(v + 1e-12), -np.inf)
    sd = np.sqrt(v + 1e-12)
    cand = np.argsort(-sh)[:top]
    cand = cand[np.isfinite(sh[cand])]
    return cand, sd


def pcrit(cur_p, cur_a):
    act = cur_a > 0
    n = act.sum()
    return wilson_lo(((cur_p > 0) & act).sum(), n)


def greedy(Pm, Am, kmax=40):
    cur_p = np.zeros(Pm.shape[0])
    cur_a = np.zeros(Pm.shape[0])
    chosen = []
    hist = []
    for _ in range(min(kmax, Pm.shape[1])):
        sc, n = crit_matrix(cur_p, cur_a, Pm, Am)
        sc[chosen] = -1
        j = int(np.argmax(sc))
        chosen.append(j)
        cur_p = cur_p + Pm[:, j]
        cur_a = cur_a + Am[:, j]
        hist.append(sc[j])
    return chosen, hist


def backward(Pm, Am, start):
    cur = list(start)

    def val(s):
        return pcrit(Pm[:, s].sum(1), Am[:, s].sum(1))

    best = val(cur)
    while len(cur) > 1:
        vals = [val([c for c in cur if c != r]) for r in cur]
        j = int(np.argmax(vals))
        if vals[j] <= best:
            break
        best = vals[j]
        cur.pop(j)
    return cur


def beam(Pm, Am, width=4, depth=25):
    beams = [([], 0.0)]
    best = ([], 0.0)
    for _ in range(depth):
        cand = {}
        for s, _v in beams:
            cur_p = Pm[:, s].sum(1) if s else np.zeros(Pm.shape[0])
            cur_a = Am[:, s].sum(1) if s else np.zeros(Pm.shape[0])
            sc, _ = crit_matrix(cur_p, cur_a, Pm, Am)
            for j in np.argsort(-sc)[: width + len(s)]:
                if j in s:
                    continue
                key = tuple(sorted(s + [int(j)]))
                cand[key] = sc[j]
        if not cand:
            break
        top = sorted(cand.items(), key=lambda kv: -kv[1])[:width]
        beams = [(list(k), v) for k, v in top]
        if beams[0][1] > best[1]:
            best = (beams[0][0], beams[0][1])
    return best[0]


def genetic(Pm, Am, pop=50, gens=30, size0=8):
    K = Pm.shape[1]
    popu = rng.random((pop, K)) < size0 / K

    def fit(m):
        if not m.any():
            return 0.0
        return pcrit(Pm[:, m].sum(1), Am[:, m].sum(1))

    f = np.array([fit(m) for m in popu])
    for _ in range(gens):
        new = [popu[np.argmax(f)].copy()]
        while len(new) < pop:
            i, j = rng.integers(0, pop, 2), rng.integers(0, pop, 2)
            a, b = popu[i[np.argmax(f[i])]], popu[j[np.argmax(f[j])]]
            cut = rng.random(K) < 0.5
            ch = np.where(cut, a, b)
            ch = ch ^ (rng.random(K) < 1.5 / K)
            new.append(ch)
        popu = np.array(new)
        f = np.array([fit(m) for m in popu])
    return list(np.where(popu[np.argmax(f)])[0])


# ---- 重みの最適化 ----
def w_eq(Pm, Am):
    return np.ones(Pm.shape[1]) / Pm.shape[1]


def w_invvol(Pm, Am):
    s = np.where(Am > 0, Pm, np.nan)
    sd = np.nanstd(s, 0) + 1e-9
    w = 1 / sd
    return w / w.sum()


def w_hrp(Pm, Am):
    from scipy.cluster.hierarchy import linkage, leaves_list

    cv = np.cov(Pm.T) + 1e-9 * np.eye(Pm.shape[1])
    sdv = np.sqrt(np.diag(cv))
    cr = cv / np.outer(sdv, sdv)
    dist = np.sqrt(np.clip((1 - cr) / 2, 0, 1))
    from scipy.spatial.distance import squareform

    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
    w = pd.Series(1.0, index=order)
    items = [order]
    while items:
        items = [
            i[j:k]
            for i in items
            for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))
            if len(i) > 1
        ]
        for i in range(0, len(items), 2):
            if i + 1 >= len(items):
                break
            a, b = items[i], items[i + 1]

            def cv_(g):
                sub = cv[np.ix_(g, g)]
                iv = 1 / np.diag(sub)
                iv /= iv.sum()
                return iv @ sub @ iv

            va, vb = cv_(a), cv_(b)
            al = 1 - va / (va + vb)
            w[a] *= al
            w[b] *= 1 - al
    out = np.zeros(Pm.shape[1])
    out[w.index.values] = w.values
    return out / out.sum()


def w_maxsharpe(Pm, Am):
    from scipy.optimize import minimize

    mu = Pm.mean(0)
    cv = np.cov(Pm.T)
    sh = 0.5 * cv + 0.5 * np.diag(np.diag(cv))
    k = len(mu)
    f = lambda w: -(w @ mu) / np.sqrt(w @ sh @ w + 1e-12)
    r = minimize(
        f,
        np.ones(k) / k,
        bounds=[(0, 1)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        method="SLSQP",
        options={"maxiter": 100},
    )
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def w_cvar(Pm, Am, alpha=0.05):
    from scipy.optimize import linprog

    T_, k = Pm.shape
    mu = Pm.mean(0)
    target = mu.mean()
    c = np.concatenate([np.zeros(k), [1.0], np.ones(T_) / (alpha * T_)])
    A = np.hstack([-Pm, -np.ones((T_, 1)), -np.eye(T_)])
    b = np.zeros(T_)
    A2 = np.concatenate([-mu, [0], np.zeros(T_)])[None, :]
    r = linprog(
        c,
        A_ub=np.vstack([A, A2]),
        b_ub=np.concatenate([b, [-target]]),
        A_eq=np.concatenate([np.ones(k), [0], np.zeros(T_)])[None, :],
        b_eq=[1.0],
        bounds=[(0, 1)] * k + [(None, None)] + [(0, None)] * T_,
        method="highs",
    )
    if r.status != 0:
        return w_eq(Pm, Am)
    w = np.clip(r.x[:k], 0, None)
    return w / w.sum()


WEIGHTS = {"eq": w_eq, "invvol": w_invvol, "hrp": w_hrp, "maxsharpe": w_maxsharpe, "cvar": w_cvar}
# ---- 歩進 ----
out = {
    k: np.zeros(nd)
    for k in ["fwd", "bwd", "beam", "ga", "top10eq", "top30eq", "best1", "pool_eq"]
    + ["w_" + k for k in WEIGHTS]
}
acts = {k: np.zeros(nd) for k in out}
curve = {n: (np.zeros(nd), np.zeros(nd)) for n in (1, 2, 3, 5, 8, 12, 20, 30, 40)}
sizes = {"fwd": [], "bwd": [], "beam": [], "ga": []}
t0 = time.time()
for q in test_q:
    past = dq < q
    cur = dq == q
    cand, sd = prep(past)
    if len(cand) < 10:
        continue
    Pm = (D[cand][:, past] / sd[cand, None]).T
    Am = (Cn[cand][:, past] > 0).astype(float).T
    Pt = (D[cand][:, cur] / sd[cand, None]).T
    At = (Cn[cand][:, cur] > 0).astype(float).T

    def put(name, sel, w=None):
        w = np.ones(len(sel)) / len(sel) if w is None else w
        if len(sel) == 0:
            return
        out[name][cur] = Pt[:, sel] @ w * len(sel) if w is None else Pt[:, sel] @ w * len(sel)
        acts[name][cur] = At[:, sel].sum(1)

    ch, hist = greedy(Pm, Am, 40)
    k = int(np.argmax(hist)) + 1
    put("fwd", ch[:k])
    sizes["fwd"].append(k)
    for n in curve:
        if n <= len(ch):
            curve[n][0][cur] = Pt[:, ch[:n]].sum(1)
            curve[n][1][cur] = At[:, ch[:n]].sum(1)
    b = backward(Pm, Am, list(range(min(40, len(cand)))))
    put("bwd", b)
    sizes["bwd"].append(len(b))
    bm = beam(Pm, Am)
    put("beam", bm)
    sizes["beam"].append(len(bm))
    g = genetic(Pm[:, :60], Am[:, :60])
    put("ga", g)
    sizes["ga"].append(len(g))
    put("top10eq", list(range(10)))
    put("top30eq", list(range(min(30, len(cand)))))
    put("best1", [0])
    put("pool_eq", list(range(len(cand))))
    # 重み(上位40の中で)
    pool = list(range(min(40, len(cand))))
    for wn, wf in WEIGHTS.items():
        try:
            w = wf(Pm[:, pool], Am[:, pool])
        except Exception as e:
            w = w_eq(Pm[:, pool], Am[:, pool])
        out["w_" + wn][cur] = Pt[:, pool] @ w * len(pool)
        acts["w_" + wn][cur] = At[:, pool].sum(1)
    print("四半期", q, "経過", round(time.time() - t0), "秒 cand", len(cand), "fwd", k, flush=True)
testmask = np.isin(dq, test_q)
rows = []
for name in out:
    s = summarize(out[name][testmask], acts[name][testmask] > 0)
    rows.append(dict(method=name, **s))
for n in curve:
    s = summarize(curve[n][0][testmask], curve[n][1][testmask] > 0)
    rows.append(dict(method=f"fwd_N{n}", **s))
T1 = pd.DataFrame(rows)
print(T1.to_string(float_format=lambda x: f"{x:.3f}"), flush=True)
print("選んだ個数の平均", {k: float(np.mean(v)) if v else None for k, v in sizes.items()})
# 全期間当てはめ(参考): 全日で貪欲
cand, sd = prep(np.ones(nd, bool), top=150)
Pm = (D[cand] / sd[cand, None]).T
Am = (Cn[cand] > 0).astype(float).T
ch, hist = greedy(Pm, Am, 40)
ins = []
for n in (1, 2, 3, 5, 8, 12, 20, 30, 40):
    s = summarize(Pm[:, ch[:n]].sum(1), Am[:, ch[:n]].sum(1) > 0)
    ins.append(dict(N=n, **s))
T2 = pd.DataFrame(ins)
print("全期間当てはめの貪欲(個数別)\n", T2.to_string(float_format=lambda x: f"{x:.3f}"), flush=True)
print("貪欲で選ばれた流れ(全期間):", [labels[cand[i]] for i in ch[:12]])
pickle.dump(
    dict(
        T1=T1,
        T2=T2,
        sizes=sizes,
        out=out,
        acts=acts,
        testmask=testmask,
        chosen=[labels[cand[i]] for i in ch],
        day0=day0,
    ),
    open(SD + f"combo/select_{KIND}.pkl", "wb"),
)
