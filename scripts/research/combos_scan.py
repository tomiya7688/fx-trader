# 組み合わせの型(a)〜(g)と、学習による合成(スタッキング、メタラベル)を網羅して測る。段1: 候補ごとの日損益の表を作る
# 使い方: python combos_scan.py cr  → combo/scan_cr.pkl に、候補の指標と日損益の表を保存し、型ごとの要約を表示する
import itertools, pickle, sys, time, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/src")
from fx_trader.predict import combos as C

warnings.filterwarnings("ignore")
KIND = sys.argv[1]
SD = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/"
Z = np.load(SD + f"combo/rows_{KIND}.npz")
X, Y, T, S, names = Z["X"], Z["Y"], Z["T"], Z["S"], list(Z["names"])
H = int(Z["H"])
B = 300000
COST = 2.0 if KIND == "cr" else 1.0
F = {n: X[:, i] for i, n in enumerate(names)}
val = np.isfinite(Z["gbm"])
if KIND == "fx":  # 為替は行が多いので、8行おき(40分おき)に間引く。出来高の特徴は無い
    keep = np.arange(len(Y)) % 8 == 0
    X, Y, T, S = X[keep], Y[keep], T[keep], S[keep]
    Z = {k: (Z[k][keep] if k in ("logit", "gbm") else Z[k]) for k in Z.files}
    F = {n: X[:, i] for i, n in enumerate(names)}
    val = np.isfinite(Z["gbm"])
N = len(Y)
t_start = T[val].min()
pre = (T < t_start) & ~val
# 遅れ付きの先リターン(0,1,3本)。行の時刻から(遅れ)本あとに入り、H本後に出る
Yd = {0: Y}
syms = sorted(set(S))
for dl in (1, 3):
    y = np.full(N, np.nan)
    for s in syms:
        zz = np.load(SD + f"scan/{s}.npz")
        lc = np.log(zz["close"])
        m = S == s
        i = ((T[m] - int(zz["t0"])) // B).astype(int) + dl
        ok = i + H < len(lc)
        v = np.full(m.sum(), np.nan)
        v[ok] = lc[i[ok] + H] - lc[i[ok]]
        y[m] = v
    Yd[dl] = y
Y1 = np.where(np.isfinite(Yd[1]), Yd[1], 0.0)
tp = T + (1 + H) * B
day0 = int((tp[val].min() + 2 * 3600000) // 86400000)
nd = int((tp[val].max() + 2 * 3600000) // 86400000) - day0 + 1
dayidx = ((tp + 2 * 3600000) // 86400000 - day0).clip(0, nd - 1)
dq = (np.arange(nd) + day0) // 91  # 日ごとの期間(約四半期)
yr = pd.to_datetime((np.arange(nd) + day0) * 86400000, unit="ms").year.values
mid = np.median(T[val])
rowyear = pd.to_datetime(tp, unit="ms").year.values
YEARS = [y_ for y_ in np.unique(rowyear[val])]
YD = {dl: np.where(np.isfinite(Yd[dl]), Yd[dl], 0) for dl in (0, 1, 3)}
# ---- 信号 ----
sig = {}
for k in (1, 3, 6, 12, 36, 72, 288):
    sig[f"rev_z{k}"] = -F[f"z{k}"]
    sig[f"mom_z{k}"] = F[f"z{k}"]
sig["rev_dev"] = -F["dev288"]
sig["mom_dev"] = F["dev288"]
sig["rev_pos"] = -(F["pos288"] - 0.5)
sig["mom_pos"] = F["pos288"] - 0.5
sig["semi_up"] = F["semi"]
sig["semi_rev"] = -F["semi"]
if "sgn_vol" in F:
    sig["vol_up"] = F["sgn_vol"]
    sig["vol_rev"] = -F["sgn_vol"]
for k in (1, 3, 12, 72):
    sig[f"lead_m{k}"] = F[f"m_z{k}"]
    sig[f"fade_m{k}"] = -F[f"m_z{k}"]
nonml = list(sig)
sig["ml_logit"] = np.nan_to_num(Z["logit"] - 0.5)
sig["ml_gbm"] = np.nan_to_num(Z["gbm"] - 0.5)
SN = list(sig)
THR = {}
for n in SN:
    ref = np.abs(sig[n][pre if n in nonml else val])
    ref = ref[np.isfinite(ref)]
    THR[n] = np.quantile(ref, 0.7 if n in nonml else 0.8)
DIR = {n: C.direction_from_score(np.where(val, sig[n], 0), THR[n]) for n in SN}


# 条件(場面)
def q(x, p, m=pre):
    return np.quantile(x[m & np.isfinite(x)], p)


hr = ((T // 3600000) + 9) % 24
cond = {
    "vol_hi": F["rv12_288"] > q(F["rv12_288"], 0.67),
    "vol_lo": F["rv12_288"] < q(F["rv12_288"], 0.33),
    **(
        {
            "relvol_hi": F["relvol"] > q(F["relvol"], 0.67),
            "relvol_lo": F["relvol"] < q(F["relvol"], 0.33),
            "range_hi": F["range12"] > q(F["range12"], 0.67),
            "range_lo": F["range12"] < q(F["range12"], 0.33),
        }
        if "relvol" in F
        else {}
    ),
    "trend_hi": np.abs(F["z288"]) > q(np.abs(F["z288"]), 0.67),
    "trend_lo": np.abs(F["z288"]) < q(np.abs(F["z288"]), 0.33),
    "jump_hi": F["jump"] > q(F["jump"], 0.67),
    "up288": F["z288"] > 0,
    "dn288": F["z288"] < 0,
    "jst00_06": hr < 6,
    "jst06_12": (hr >= 6) & (hr < 12),
    "jst12_18": (hr >= 12) & (hr < 18),
    "jst18_24": hr >= 18,
    "wkend": F["wkend"] > 0.5,
    "wkday": F["wkend"] < 0.5,
}
# ---- 評価 ----
REC = []
DAILY = []
CNT = []
POS = {}
single_mean = {}


def ev(fam, label, pos, comps=(), extra=None, keep=False):
    pos = np.where(val, pos, 0).astype(np.int8)
    n = int((pos != 0).sum())
    r = dict(fam=fam, label=label, n=n, comps=tuple(comps))
    if extra:
        r.update(extra)
    pn = C.net_pnl(pos, Y1, COST)
    d, c = C.daily_sum(pn, tp, day0, nd)
    r["ok"] = n >= 150
    if n >= 150:
        g = pos * Y1 * 1e4
        r["cov"] = n / val.sum()
        r["hit"] = float((g[pos != 0] > 0).mean())
        r["net"] = float(pn[pos != 0].mean())
        st = C.day_stats(d, c)
        r.update(
            {
                "dwin": st["win"],
                "dsharpe": st["sharpe"],
                "dworst": st["worst"],
                "dt": st["t"],
                "ddays": st["days"],
            }
        )
        a = (pos != 0) & (T < mid)
        b = (pos != 0) & (T >= mid)
        r["h1"] = float(pn[a].mean()) if a.sum() > 30 else np.nan
        r["h2"] = float(pn[b].mean()) if b.sum() > 30 else np.nan
        ys = []
        for y_ in YEARS:
            m = (pos != 0) & (rowyear == y_)
            if m.sum() >= 30:
                ys.append(pn[m].mean() > 0)
        r["yrpos"] = float(np.mean(ys)) if ys else np.nan
        r["nyr"] = len(ys)
        for dl in (0, 3):
            yy = YD[dl]
            m = pos != 0
            r[f"net_d{dl}"] = float((pos[m] * yy[m] * 1e4 - COST).mean())
        r["comp_best"] = max([single_mean.get(x, -9) for x in comps], default=np.nan)
        r["uplift"] = r["net"] - r["comp_best"] if comps else np.nan
    REC.append(r)
    DAILY.append(d)
    CNT.append(c)
    if keep:
        POS[label] = pos
    return r


t0 = time.time()
# 単独
for n in SN:
    r = ev("single", n, DIR[n], keep=True)
    single_mean[n] = r.get("net", -9)
print("単独", len(SN), "本。有効", sum(1 for r in REC if r["ok"]), time.time() - t0, flush=True)
# (a) 合意: 2・3本
for k in (2, 3):
    for cmb in itertools.combinations(SN, k):
        ev(f"a_and{k}", "&".join(cmb), C.agree([DIR[x] for x in cmb]), cmb)
print("(a)", len(REC), time.time() - t0, flush=True)
# (b) 条件付き
for n in SN:
    for cn, cm in cond.items():
        ev("b_cond", f"{n}|{cn}", C.conditional(DIR[n], cm), (n,))
print("(b)", len(REC), time.time() - t0, flush=True)
# (c) 順位平均(2本) と 誤りの相関
ref = {n: sig[n][pre if n in nonml else val] for n in SN}
RK = {n: C.rank_normalize(sig[n], ref[n]) for n in SN}
D0 = {n: np.where(val, np.sign(np.nan_to_num(sig[n])), 0).astype(np.int8) for n in SN}
ec_pairs = {}
for a_, b_ in itertools.combinations(SN, 2):
    avg = np.nanmean([RK[a_], RK[b_]], axis=0)
    thr = np.quantile(np.abs(avg[val & np.isfinite(avg)]), 0.7)
    ec = C.error_correlation(D0[a_], D0[b_], np.where(val, Y1, np.nan))
    ec_pairs[(a_, b_)] = ec
    ev(
        "c_rankavg2",
        f"{a_}+{b_}",
        C.direction_from_score(np.nan_to_num(np.where(val, avg, 0)), thr),
        (a_, b_),
        {"ec": ec},
    )
print("(c)rank", len(REC), time.time() - t0, flush=True)
# (e) 直列: トレンドの向きの中での逆張り
trend_src = {
    "mom_z72": sig["mom_z72"],
    "mom_z288": sig["mom_z288"],
    "mom_dev": sig["mom_dev"],
    "lead_m72": sig["lead_m72"],
}
for tn, ts_ in trend_src.items():
    td = C.direction_from_score(
        np.where(val, ts_, 0), THR[tn] if tn in THR else np.quantile(np.abs(ts_[pre]), 0.7)
    )
    for k in (1, 3, 12):
        for pf in (1.0, 0.5):
            pd_ = C.direction_from_score(np.where(val, F[f"z{k}"], 0), THR[f"mom_z{k}"] * pf)
            ev(
                "e_serial",
                f"trend:{tn}>pull:z{k}x{pf}",
                C.serial_pullback(td, pd_),
                (tn, f"rev_z{k}"),
            )
# (g) 銘柄間: BTCが先に動いた→他銘柄。対象はBTC以外
nb = S != "BTC"
for k in (1, 3, 12, 72):
    for nm in (f"lead_m{k}", f"fade_m{k}"):
        ev("g_cross", nm + "|ex_BTC", np.where(nb, DIR[nm], 0), (nm,))
        for own in ("rev_z3", "rev_z12", "mom_z72", "rev_dev"):
            ev(
                "g_cross",
                f"{nm}&{own}|ex_BTC",
                np.where(nb, C.agree([DIR[nm], DIR[own]]), 0),
                (nm, own),
            )
print("(e,g)", len(REC), time.time() - t0, flush=True)
# ---- 学習による合成(歩進=四半期ごと、と全期間当てはめ) ----
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

Xs = np.column_stack([np.nan_to_num(sig[n]) for n in SN])
Xs_pre = Xs[~val]
mu = Xs_pre.mean(0)
sd = Xs_pre.std(0) + 1e-9
Xz = np.clip((Xs - mu) / sd, -6, 6)
Xraw = np.nan_to_num(X)
Xraw = (Xraw - Xraw[pre].mean(0)) / (Xraw[pre].std(0) + 1e-9)
yb = (Y > 0).astype(int)
qq = T // (86400000 * 91)
MODELS = {
    "stack_l2": lambda: LogisticRegression(C=0.05, max_iter=300),
    "stack_l1": lambda: LogisticRegression(C=0.05, penalty="l1", solver="liblinear"),
    "stack_enet": lambda: LogisticRegression(
        C=0.05, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=300
    ),
    "stack_gbm": lambda: HistGradientBoostingClassifier(
        max_depth=2,
        learning_rate=0.05,
        max_iter=100,
        min_samples_leaf=800,
        l2_regularization=10.0,
        random_state=0,
    ),
    "stack_nn": lambda: MLPClassifier(
        (16,), alpha=1e-1, max_iter=150, early_stopping=True, random_state=0
    ),
}
PROB = {}


def wf(mk, XX, y, rowmask=None):
    p = np.full(N, np.nan)
    for qv in np.unique(qq[val]):
        te = (qq == qv) & val
        tr = T < T[te].min() - 2 * H * B
        if rowmask is not None:
            te &= rowmask
            tr &= rowmask
        if tr.sum() < 3000 or te.sum() < 50:
            continue
        m = mk().fit(XX[tr], y[tr])
        p[te] = m.predict_proba(XX[te])[:, 1]
    return p


def full(mk, XX, y, rowmask=None):
    tr = np.ones(N, bool) if rowmask is None else rowmask
    m = mk().fit(XX[tr], y[tr])
    p = np.full(N, np.nan)
    p[tr] = m.predict_proba(XX[tr])[:, 1]
    return p


for mn, mk in MODELS.items():
    for mode, fn in (("wf", wf), ("full", full)):
        p = fn(mk, Xz, yb)
        PROB[(mn, mode)] = p
        ok = val & np.isfinite(p)
        for cv in (0.2, 0.1, 0.05):
            conf = np.abs(p - 0.5)
            thr = np.quantile(conf[ok], 1 - cv)
            pos = np.where(ok & (conf >= thr), np.sign(p - 0.5), 0).astype(np.int8)
            ev(
                f"c_{mn}_{mode}",
                f"{mn}_{mode}_top{int(cv * 100)}",
                pos,
                ("ml_gbm", "ml_logit"),
                {"cv": cv},
                keep=True,
            )
    print(mn, time.time() - t0, flush=True)
# (d) メタラベリング: Aの合図が当たるかを、全特徴(B)から予測
A_list = SN
for an in A_list:
    dA = DIR[an]
    hit = ((dA * Y1) > 0).astype(int)
    sel = dA != 0
    sel_all = sel | (
        ~val & (np.sign(np.nan_to_num(sig[an])) != 0) & (np.abs(np.nan_to_num(sig[an])) >= THR[an])
    )
    dA_all = np.where(sel_all, np.sign(np.nan_to_num(sig[an])), 0)
    hit_all = ((dA_all * np.where(np.isfinite(Y), Y, 0)) > 0).astype(int)
    for mode in ("wf", "full"):
        kinds = [("lr", lambda: LogisticRegression(C=0.05, max_iter=300))]
        if an in (
            "ml_gbm",
            "rev_z12",
            "rev_z3",
            "lead_m3",
            "mom_z288",
            "rev_dev",
            "rev_z36",
            "mom_z72",
        ):
            kinds.append(("gbm", MODELS["stack_gbm"]))
        for kn, mk in kinds:
            p = (wf if mode == "wf" else full)(mk, Xraw, hit_all, rowmask=sel_all)
            for pt in (0.52, 0.55):
                pos = np.where(val & np.isfinite(p) & (p >= pt), dA_all, 0).astype(np.int8)
                ev(f"d_meta_{kn}_{mode}", f"meta:{an}|{kn}|{mode}|p{pt}", pos, (an,), {"pt": pt})
print("(d)", len(REC), time.time() - t0, flush=True)
R = pd.DataFrame(REC)
pickle.dump(
    dict(
        R=R,
        DAILY=np.array(DAILY, dtype=np.float32),
        CNT=np.array(CNT, dtype=np.float32),
        day0=day0,
        nd=nd,
        dq=dq,
        yr=yr,
        PROB=PROB,
        SN=SN,
        THR=THR,
        ec=ec_pairs,
        POS=POS,
        val_n=int(val.sum()),
    ),
    open(SD + f"combo/scan_{KIND}.pkl", "wb"),
)
print("試した数", len(R), "有効", int(R.ok.sum()))
