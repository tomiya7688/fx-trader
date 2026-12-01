# 段3: 場面(レジーム)ごとに別の組み合わせを選ぶ適応。HMM(2状態)・ボラの3分位・直近成績で選ぶ方法を、四半期ごとの歩進で比べる
# 使い方: python combos_regime.py cr
import pickle, sys, warnings
import numpy as np, pandas as pd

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
Z = np.load(SD + f"combo/rows_{KIND}.npz")
names = list(Z["names"])
T = Z["T"]
X = Z["X"]
idx = np.where((R.ok & (R.ddays >= 100)).values)[0]
D = DAILY[idx]
Cn = CNT[idx]
rd = (T + 2 * 3600000) // 86400000 - day0
f_vol = np.log(np.nan_to_num(X[:, names.index("range12")]) + 1e-6)
f_ret = X[:, names.index("z72")]


def dayavg(f):
    s = np.bincount(rd.clip(0, nd - 1), f, nd)
    n = np.bincount(rd.clip(0, nd - 1), minlength=nd)
    a = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return pd.Series(a).ffill().bfill().values


Fd = np.column_stack([dayavg(f_vol), dayavg(f_ret)])
Fd = np.vstack([Fd[:1], Fd[:-1]])  # 前日の値(その日の判断に使える)
Q = np.unique(dq)
test_q = Q[4:]


def wilson_lo(w, n, z=1.645):
    if n < 1:
        return 0.0
    p = w / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def topk(daymask, k=5, mindays=15):
    act = Cn[:, daymask] > 0
    n = act.sum(1)
    x = np.where(act, D[:, daymask], 0)
    m = x.sum(1) / np.maximum(n, 1)
    v = np.where(act, (D[:, daymask] - m[:, None]) ** 2, 0).sum(1) / np.maximum(n - 1, 1)
    sh = np.where((n >= mindays) & (v > 0), m / np.sqrt(v + 1e-12), -np.inf)
    sd = np.sqrt(v + 1e-12)
    c = np.argsort(-sh)[:k]
    c = c[np.isfinite(sh[c])]
    return c, sd


def run(label_fn):
    pnl = np.zeros(nd)
    act = np.zeros(nd)
    for q in test_q:
        past = dq < q
        cur = np.where(dq == q)[0]
        lab_past, lab_cur = label_fn(q, past, cur)
        for r in np.unique(lab_cur):
            pm = past & (lab_past == r) if lab_past is not None else past
            if pm.sum() < 40:
                pm = past
            c, sd = topk(pm)
            if len(c) == 0:
                continue
            dd = cur[lab_cur == r]
            pnl[dd] = (D[c][:, dd] / sd[c, None]).sum(0)
            act[dd] = Cn[c][:, dd].sum(0)
    return pnl, act


def none_fn(q, past, cur):
    return np.zeros(nd, int), np.zeros(len(cur), int)


def tercile_fn(q, past, cur):
    v = Fd[:, 0]
    a, b = np.quantile(v[past], [1 / 3, 2 / 3])
    lab = np.digitize(v, [a, b])
    return lab, lab[cur]


def hmm_fn(q, past, cur):
    from hmmlearn.hmm import GaussianHMM

    pi = np.where(past)[0]
    mu = Fd[pi].mean(0)
    sd = Fd[pi].std(0) + 1e-9
    Fz = (Fd - mu) / sd
    m = GaussianHMM(2, covariance_type="diag", n_iter=50, random_state=0).fit(Fz[pi])
    order = np.argsort(m.means_[:, 0])
    mp = {int(o): i for i, o in enumerate(order)}
    lp = np.full(nd, 0)
    lp[pi] = [mp[int(s)] for s in m.predict(Fz[pi])]
    lc = []
    for d in cur:  # その日までの直近90日だけで状態を推定(未来を使わない)
        w = Fz[max(0, d - 89) : d + 1]
        lc.append(mp[int(m.predict(w)[-1])])
    return lp, np.array(lc)


def recent_pnl():
    pnl = np.zeros(nd)
    act = np.zeros(nd)
    for q in test_q:
        cur = np.where(dq == q)[0]
        for d in cur:  # 直近60日の成績で毎日選び直す
            pm = np.zeros(nd, bool)
            pm[max(0, d - 60) : d] = True
            c, sd = topk(pm, mindays=8)
            if len(c) == 0:
                continue
            pnl[d] = (D[c][:, d] / sd[c]).sum()
            act[d] = Cn[c][:, d].sum()
    return pnl, act


res = []
tm = np.isin(dq, test_q)
for name, fn in (
    ("通年で上位5本", none_fn),
    ("ボラ3分位ごと", tercile_fn),
    ("HMM2状態ごと", hmm_fn),
):
    p, a = run(fn)
    x = p[tm & (a > 0)]
    res.append(
        dict(
            method=name,
            days=len(x),
            win=(x > 0).mean(),
            lo=wilson_lo((x > 0).sum(), len(x)),
            sharpe=x.mean() / x.std(ddof=1),
            worst=x.min(),
            mean=x.mean(),
        )
    )
    print(res[-1], flush=True)
p, a = recent_pnl()
x = p[tm & (a > 0)]
res.append(
    dict(
        method="直近60日で毎日選ぶ",
        days=len(x),
        win=(x > 0).mean(),
        lo=wilson_lo((x > 0).sum(), len(x)),
        sharpe=x.mean() / x.std(ddof=1),
        worst=x.min(),
        mean=x.mean(),
    )
)
print(res[-1])
pd.DataFrame(res).to_pickle(SD + f"combo/regime_{KIND}.pkl")
