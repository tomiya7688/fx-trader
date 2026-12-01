# 探索(d): 教師なしの場面分け(KMeans、GMM、HMM、UMAP+HDBSCAN)。場面ごとの方向・ボラ・当たりやすさ。
# 全期間で当てはめた表と、未来を使わない逐次(年ごとに過去だけで場面と向きを決める)を並べる
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from disc_load import load_ds
from fx_trader.discovery.stats import bh_fdr, record_trials, winsor
from fx_trader.discovery.validate import evaluate
from scipy import stats as st

ds = load_ds()
core = [
    n
    for n in ds.names
    if any(
        n.startswith(p)
        for p in (
            "own_rg_sum_",
            "own_rg_std_",
            "own_ab_mean_",
            "own_tk_mean_",
            "own_lvol_rel_",
            "own_pos_",
            "mkt_rg_sum_",
            "mkt_ab_mean_",
            "own_gap_mean_",
            "own_stale_mean_",
        )
    )
    and n.split("_")[-1] in ("3", "12", "48", "288")
]
print("場面の特徴", len(core), flush=True)
j = [ds.names.index(n) for n in core]
X = ds.X[:, j].astype(np.float64)
ok = np.isfinite(X).all(1)
print("有効行", ok.sum(), "/", len(ok))
yr = 1970 + (ds.ts_ms // 31_556_952_000)
y = winsor(ds.y[(12, 1)])
y48 = winsor(ds.y[(48, 1)])
COST = 2.0


def table(lab, name, key=(12, 1)):
    # 場面ごとの平均(bp)・t(日でまとめず行の独立で粗く)・当たり
    out = []
    yy = winsor(ds.y[key])
    for c in np.unique(lab[lab >= 0]):
        m = (lab == c) & np.isfinite(yy)
        if m.sum() < 500:
            continue
        mu, sd = yy[m].mean(), yy[m].std()
        out.append(
            (c, int(m.sum()), mu, mu / (sd / np.sqrt(m.sum())), float((yy[m] > 0).mean()), sd)
        )
    return out


def seq_eval(fit_predict, name, key=(12, 1)):
    # 年ごとに、それ以前の行だけで場面を作り、場面の向き(平均の符号)と使う場面(|t|が大きい)を決めて次の年を取引
    pos = np.zeros(len(y))
    yy = winsor(ds.y[key])
    for Y in range(2023, 2027):
        tr = ok & (yr < Y) & (ds.ts_ms < ds.ts_ms[yr == Y].min() - 8 * 3_600_000)
        te = ok & (yr == Y)
        lab_tr, lab_te = fit_predict(X[tr], X[te])
        sel = {}
        for c in np.unique(lab_tr):
            m = (lab_tr == c) & np.isfinite(yy[tr])
            if m.sum() < 500:
                continue
            mu = yy[tr][m].mean()
            t = mu / (yy[tr][m].std() / np.sqrt(m.sum()))
            if abs(t) > 3 and abs(mu) > 0.5:
                sel[c] = np.sign(mu)
        p = np.zeros(te.sum())
        for c, sg in sel.items():
            p[lab_te == c] = sg
        pos[te] = p
    return evaluate(ds, pos, key)


def fp_kmeans(k):
    def f(Xtr, Xte):
        sc = StandardScaler().fit(Xtr)
        km = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(sc.transform(Xtr))
        return km.predict(sc.transform(Xtr)), km.predict(sc.transform(Xte))

    return f


def fp_gmm(k):
    def f(Xtr, Xte):
        sc = StandardScaler().fit(Xtr)
        pca = PCA(10, random_state=0).fit(sc.transform(Xtr))
        g = GaussianMixture(k, covariance_type="full", random_state=0, max_iter=60).fit(
            pca.transform(sc.transform(Xtr))[::2]
        )
        return g.predict(pca.transform(sc.transform(Xtr))), g.predict(
            pca.transform(sc.transform(Xte))
        )

    return f


ntests = 0
rows = []
Xs = StandardScaler().fit_transform(X[ok])
idx_ok = np.flatnonzero(ok)
for name, mk in (
    ("kmeans8", lambda: KMeans(8, n_init=2, random_state=0)),
    ("kmeans20", lambda: KMeans(20, n_init=2, random_state=0)),
):
    lab = np.full(len(y), -1)
    lab[idx_ok] = mk().fit_predict(Xs)
    for key in ((12, 1), (48, 1)):
        for c, n, mu, t, hit, sd in table(lab, name, key):
            ntests += 1
            rows.append((name, key, c, n, mu, t, hit, sd))
pca = PCA(10, random_state=0).fit_transform(Xs)
for k in (6, 12):
    g = GaussianMixture(k, covariance_type="full", random_state=0, max_iter=80).fit(pca[::2])
    lab = np.full(len(y), -1)
    lab[idx_ok] = g.predict(pca)
    for key in ((12, 1), (48, 1)):
        for c, n, mu, t, hit, sd in table(lab, f"gmm{k}", key):
            ntests += 1
            rows.append((f"gmm{k}", key, c, n, mu, t, hit, sd))
# HMM(市場の1時間系列: BTCの1時間リターンと絶対値の2変量。時間順に並べた行のうちBTC)
from hmmlearn.hmm import GaussianHMM

btc = (ds.sym == 0) & ok
Xb = np.column_stack(
    [
        ds.X[btc][:, ds.names.index("own_rg_sum_12")],
        ds.X[btc][:, ds.names.index("own_ab_mean_12")],
        ds.X[btc][:, ds.names.index("own_ab_mean_288")],
    ]
)
Xb = (Xb - Xb.mean(0)) / Xb.std(0)
for k in (3, 5):
    h = GaussianHMM(k, covariance_type="full", n_iter=50, random_state=0).fit(Xb)
    lab = np.full(len(y), -1)
    lab[np.flatnonzero(btc)] = h.predict(Xb)
    for key in ((12, 1), (48, 1)):
        for c, n, mu, t, hit, sd in table(lab, f"hmm{k}", key):
            ntests += 1
            rows.append((f"hmm{k}(BTC)", key, c, n, mu, t, hit, sd))
# UMAP + HDBSCAN(30000行の標本)
import hdbscan, umap

rng = np.random.default_rng(0)
sub = rng.choice(len(Xs), 15000, replace=False)
emb = umap.UMAP(n_components=5, n_neighbors=30, min_dist=0.0, random_state=0).fit_transform(Xs[sub])
hl = hdbscan.HDBSCAN(min_cluster_size=200, min_samples=20).fit_predict(emb)
lab = np.full(len(y), -1)
lab[idx_ok[sub]] = hl
print("HDBSCAN 場面数", len(set(hl)) - (1 if -1 in hl else 0), "雑音割合", float((hl == -1).mean()))
for key in ((12, 1), (48, 1)):
    for c, n, mu, t, hit, sd in table(lab, "umap_hdbscan", key):
        ntests += 1
        rows.append(("umap_hdbscan", key, c, n, mu, t, hit, sd))
record_trials("d_regimes", ntests, "場面の数×目標2。KMeans 8/20、GMM 6/12、HMM 3/5、UMAP+HDBSCAN")
pv = np.array([2 * st.norm.sf(abs(r[5])) for r in rows])
rej, padj = bh_fdr(pv, 0.05)
print("場面×目標の検定", ntests, "FDR通過", int(rej.sum()))
sc = sorted(zip(rows, rej, padj), key=lambda x: -abs(x[0][5]))
for r, rj, pa in sc[:15]:
    print(
        r[0],
        r[1],
        "場面",
        r[2],
        "n",
        r[3],
        f"平均{r[4]:+.1f}bp t={r[5]:.1f} 上げ率{r[6]:.3f} sd={r[7]:.0f}",
        "FDR" if rj else "",
    )
print("--- 逐次(年ごとに過去だけで場面を作り、向きを決める。2023-2026)")
for nm, f in (("kmeans20", fp_kmeans(20)), ("gmm12", fp_gmm(12))):
    for key in ((12, 1), (48, 1)):
        rep = seq_eval(f, nm, key)
        record_trials("d_regimes_seq", 1, f"{nm}{key}")
        print(nm, key, rep.line(), flush=True)
