# {
#   "責務": {"interact": "非線形・相互作用と因果の探索。特徴の2つ組の積と『両方が上位3分位』の条件、浅い木のルール、GBMのFriedman H統計量(SHAP相互作用の代わりの標本法)、資産間のグレンジャー網とPC/LiNGAM近似の影響の向き"},
#   "補足": [
#     "2つ組は、片方ずつの効果を除いた後の増分(偏相関)で測ります。親の特徴だけで説明できる相互作用は拾いません",
#     "木のルールは前70%で作り、後30%で試した結果(平均の符号と大きさ)を併記します(未来を使わない)",
#     "PC/LiNGAMは近似です(条件づけは大きさ2まで、向きは非ガウス性の尤度比で補う)。向きの図は仮説で、介入の証拠ではありません"
#   ]
# }
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

from fx_trader.engine.screen import bh_q

CORE_RETURNS = (
    "fx:USD_JPY",
    "fx:EUR_JPY",
    "fx:GBP_JPY",
    "fx:AUD_JPY",
    "crypto:BTC",
    "crypto:ETH",
    "yahoo:^N225",
    "yahoo:^GSPC",
    "yahoo:^IXIC",
    "yahoo:^VIX",
    "yahoo:DX-Y.NYB",
    "yahoo:GC=F",
    "yahoo:CL=F",
    "yahoo:^TNX",
)


# {
#   "責務": {"_gauss": "列を順位経由で正規スコアにする(NaNは保つ)"}, "引数": {"v": "1次元"}, "戻り値": {"z": "標準正規に近い値"}
# }
def _gauss(v: np.ndarray) -> np.ndarray:
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    r = stats.rankdata(v[ok])
    out[ok] = stats.norm.ppf(r / (ok.sum() + 1))
    return out


# {
#   "責務": {"_partial_p": "zを、a・bで調整した後のyとの偏相関と、自己相関で縮めた有効標本数でのp値"},
#   "引数": {"z": "積の特徴", "y": "目的", "a": "親1", "b": "親2"}, "戻り値": {"r": "偏相関", "p": "p値"}
# }
def _partial_p(z, y, a, b):
    D = np.column_stack([np.ones(len(y)), a, b])
    ry = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]
    rz = z - D @ np.linalg.lstsq(D, z, rcond=None)[0]
    if ry.std() < 1e-12 or rz.std() < 1e-12:
        return np.nan, np.nan
    r = float(np.corrcoef(rz, ry)[0, 1])
    rho = np.clip(
        np.corrcoef(rz[1:], rz[:-1])[0, 1] * np.corrcoef(ry[1:], ry[:-1])[0, 1], -0.9, 0.99
    )
    neff = len(y) * (1 - rho) / (1 + rho)
    t = r * np.sqrt(max(neff - 3, 1) / max(1 - r * r, 1e-12))
    return r, float(2 * stats.t.sf(abs(t), max(neff - 3, 1)))


# {
#   "責務": {"interaction_scan": "目的変数ごとの上位候補(重複する系列は1つに)の2つ組について、積の偏相関と、両方が上位3分位の時の平均を測り、BHで補正する"},
#   "引数": {"X": "特徴行列", "Y": "目的変数行列", "cands": "目的変数ごとの特徴番号", "fnames": "特徴名", "tnames": "目的変数名", "n_top": "目的変数あたりの特徴数", "max_targets": "対象にする目的変数の数", "order": "目的変数の番号の優先順(Noneは候補の多い順)"},
#   "戻り値": {"rows": "辞書の一覧: target,a,b,kind,stat,p,q,detail(親の相関・前半後半の偏相関・上位3分位の平均)", "n_tests": "試した数"}
# }
def interaction_scan(X, Y, cands, fnames, tnames, n_top=20, max_targets=40, order=None):
    rows, tests = [], 0
    order = list(order if order is not None else np.argsort([-len(c) for c in cands]))[:max_targets]
    for j in order:
        series_seen, pick = set(), []
        for f in cands[j]:
            s = fnames[f].split("|")[0]
            if s not in series_seen:
                series_seen.add(s)
                pick.append(f)
            if len(pick) >= n_top:
                break
        ok_y = np.isfinite(Y[:, j])
        for a, b in itertools.combinations(pick, 2):
            m = ok_y & np.isfinite(X[:, a]) & np.isfinite(X[:, b])
            if m.sum() < 300:
                continue
            y = _gauss(Y[m, j])
            za, zb = _gauss(X[m, a].astype(float)), _gauss(X[m, b].astype(float))
            prod = za * zb
            r, p = _partial_p(prod, y, za, zb)
            hi = (za > 0.43) & (zb > 0.43)
            jt = np.nan
            if hi.sum() >= 40:
                d = y[hi].mean() - y[~hi].mean()
                se = np.sqrt(y[hi].var(ddof=1) / hi.sum() + y[~hi].var(ddof=1) / (~hi).sum())
                jt = float(d / se)
            h = len(y) // 2
            r1 = _partial_p(prod[:h], y[:h], za[:h], zb[:h])[0]
            r2 = _partial_p(prod[h:], y[h:], za[h:], zb[h:])[0]
            tests += 2
            rows.append(
                {
                    "target": tnames[j],
                    "a": fnames[a],
                    "b": fnames[b],
                    "kind": "product",
                    "stat": r,
                    "p": p,
                    "detail": {
                        "joint_top_t": jt,
                        "r_first": float(r1),
                        "r_second": float(r2),
                        "parent_a": float(np.corrcoef(za, y)[0, 1]),
                        "parent_b": float(np.corrcoef(zb, y)[0, 1]),
                        "n_joint": int(hi.sum()),
                    },
                }
            )
            if np.isfinite(jt):
                rows.append(
                    {
                        "target": tnames[j],
                        "a": fnames[a],
                        "b": fnames[b],
                        "kind": "joint_top",
                        "stat": jt,
                        "p": float(2 * stats.norm.sf(abs(jt))),
                        "detail": {"n_joint": int(hi.sum())},
                    }
                )
    for kind in ("product", "joint_top"):
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
        q = bh_q(np.array([rows[i]["p"] for i in idx])) if idx else []
        for i, qq in zip(idx, q):
            rows[i]["q"] = float(qq)
    return rows, tests


# {
#   "責務": {"tree_rules": "浅い木(深さ3)を前70%で作り、葉をルール(条件の並び)として取り出し、後30%での平均・件数・t値を併記する"},
#   "引数": {"X": "特徴行列", "Y": "目的変数行列", "cands": "候補", "fnames": "特徴名", "tnames": "目的変数名", "max_targets": "対象の数"},
#   "戻り値": {"rows": "辞書の一覧(kind=rule。stat=後30%の平均÷標準誤差、detail=条件・前の平均・後の平均・件数)"}
# }
def tree_rules(X, Y, cands, fnames, tnames, max_targets=40, order=None):
    rows = []
    order = list(order if order is not None else np.argsort([-len(c) for c in cands]))[:max_targets]
    for j in order:
        cand = cands[j]
        ok = np.isfinite(Y[:, j])
        idx = np.flatnonzero(ok)
        if len(cand) < 5 or len(idx) < 500:
            continue
        Xs = X[idx][:, cand].astype(float)
        med = np.nan_to_num(np.nanmedian(Xs, axis=0))
        Xs = np.where(np.isfinite(Xs), Xs, med)
        y = Y[idx, j].astype(float)
        cut = int(len(y) * 0.7)
        tr = DecisionTreeRegressor(
            max_depth=3, min_samples_leaf=max(60, len(y) // 30), random_state=0
        ).fit(Xs[:cut], y[:cut])
        leaf_tr, leaf_te = tr.apply(Xs[:cut]), tr.apply(Xs[cut:])
        t = tr.tree_
        paths: dict[int, list] = {}

        def walk(node, conds):
            if t.children_left[node] == -1:
                paths[node] = conds
                return
            f, thr = int(t.feature[node]), float(t.threshold[node])
            walk(t.children_left[node], conds + [(f, "<=", thr)])
            walk(t.children_right[node], conds + [(f, ">", thr)])

        walk(0, [])
        for leaf, conds in paths.items():
            a, b = y[:cut][leaf_tr == leaf], y[cut:][leaf_te == leaf]
            if len(a) < 40 or len(b) < 20:
                continue
            se = b.std(ddof=1) / np.sqrt(len(b)) + 1e-12
            rows.append(
                {
                    "target": tnames[j],
                    "a": " & ".join(f"{fnames[cand[f]]}{op}{thr:.4g}" for f, op, thr in conds),
                    "b": "",
                    "kind": "rule",
                    "stat": float(b.mean() / se),
                    "p": float(2 * stats.norm.sf(abs(b.mean() / se))),
                    "q": None,
                    "detail": {
                        "mean_train": float(a.mean()),
                        "mean_test": float(b.mean()),
                        "n_train": int(len(a)),
                        "n_test": int(len(b)),
                        "same_sign": bool(np.sign(a.mean()) == np.sign(b.mean())),
                    },
                }
            )
    return rows


# {
#   "責務": {"gbm_interactions": "GBMを前70%で学習し、上位10特徴の全ペアのFriedmanのH統計量を、部分依存の標本(200点×背景100行)で近似する"},
#   "引数": {"X": "特徴行列", "Y": "目的変数行列", "j": "目的変数の番号", "feats": "特徴番号(10個程度)", "fnames": "特徴名", "tname": "目的変数名", "rng": "乱数"},
#   "戻り値": {"rows": "辞書の一覧(kind=gbm_h, stat=H, 大きいほど相互作用が強い)"}
# }
def gbm_interactions(X, Y, j, feats, fnames, tname, rng):
    idx = np.flatnonzero(np.isfinite(Y[:, j]))
    Xs = X[idx][:, feats].astype(float)
    y = Y[idx, j].astype(float)
    cut = int(len(y) * 0.7)
    gb = HistGradientBoostingRegressor(
        max_iter=120,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=0,
    ).fit(Xs[:cut], y[:cut])
    pts = Xs[cut:][rng.choice(len(y) - cut, size=min(200, len(y) - cut), replace=False)]
    bg = Xs[:cut][rng.choice(cut, size=100, replace=False)]

    def pd_vals(cols):
        out = np.empty(len(pts))
        for i, p in enumerate(pts):
            b = bg.copy()
            b[:, cols] = p[cols]
            out[i] = gb.predict(b).mean()
        return out - out.mean()

    single = {c: pd_vals([c]) for c in range(len(feats))}
    rows = []
    for a, b in itertools.combinations(range(len(feats)), 2):
        pab = pd_vals([a, b])
        h = float(np.sqrt(((pab - single[a] - single[b]) ** 2).sum() / max((pab**2).sum(), 1e-12)))
        rows.append(
            {
                "target": tname,
                "a": fnames[feats[a]],
                "b": fnames[feats[b]],
                "kind": "gbm_h",
                "stat": h,
                "p": None,
                "q": None,
                "detail": {},
            }
        )
    return sorted(rows, key=lambda r: -r["stat"])


# {
#   "責務": {"_weekday_returns": "平日だけの日次対数収益の表(各系列の終値を平日へ直前値で延ばして差分)"},
#   "引数": {"daily": "{系列名: 日足}", "names": "系列名"}, "戻り値": {"df": "DataFrame(index=日の番号)"}
# }
def _weekday_returns(daily, names):
    cols = {}
    for n in names:
        if n in daily and len(daily[n]):
            c = daily[n].close.dropna()
            cols[n] = np.log(c[c > 0])
    lo, hi = (
        max(int(s.index.min()) for s in cols.values()),
        min(int(s.index.max()) for s in cols.values()),
    )
    days = np.arange(lo, hi + 1)
    days = days[((days + 3) % 7) < 5]
    df = pd.DataFrame(
        {
            n: s[~s.index.duplicated()].reindex(np.arange(lo, hi + 1)).ffill().reindex(days)
            for n, s in cols.items()
        }
    )
    return df.diff().dropna()


# {
#   "責務": {"causal_edges": "資産間の影響の向きを3通りで求める: (1)グレンジャー(lag1・2のF検定、BH)、(2)PCの近似(偏相関で骨格、v字構造で向き)、(3)LiNGAM近似(双方向の尤度比で残りの向き)"},
#   "処理": ["日次の対数収益を、全系列に共通の期間の平日だけで作る", "グレンジャーは a_{t-1},a_{t-2} が b_t を説明するか(bの自己の2遅れを含む)", "PCは条件づけの大きさ0〜2、有意水準1%。LiNGAMはHyvarinen-Smithの R=ρ(E[x tanh(y)]-E[tanh(x) y]) の符号で向きを決める"],
#   "引数": {"daily": "{系列名: 日足}", "recent_days": "直近の窓(平日の数。窓でも同じ辺が出るかを併記)"},
#   "戻り値": {"rows": "辞書の一覧(src,dst,kind,stat,p,detail)", "names": "使った系列名"}
# }
def causal_edges(daily, names=CORE_RETURNS, recent_days=500):
    R = _weekday_returns(daily, names)
    names = list(R.columns)
    Z = ((R - R.mean()) / R.std()).to_numpy()
    T, N = Z.shape
    rows = []

    def granger(a, b, lo=0):
        y = Z[lo + 2 :, b]
        base = np.column_stack([np.ones(len(y)), Z[lo + 1 : -1, b], Z[lo:-2, b]])
        full = np.column_stack([base, Z[lo + 1 : -1, a], Z[lo:-2, a]])
        r0 = ((y - base @ np.linalg.lstsq(base, y, rcond=None)[0]) ** 2).sum()
        r1 = ((y - full @ np.linalg.lstsq(full, y, rcond=None)[0]) ** 2).sum()
        f = ((r0 - r1) / 2) / (r1 / (len(y) - 5))
        return float(f), float(stats.f.sf(f, 2, len(y) - 5))

    pairs = [(a, b) for a in range(N) for b in range(N) if a != b]
    full = {(a, b): granger(a, b) for a, b in pairs}
    rec = {(a, b): granger(a, b, max(T - recent_days, 0)) for a, b in pairs}
    q = dict(zip(pairs, bh_q(np.array([full[k][1] for k in pairs]))))
    for a, b in pairs:
        if q[(a, b)] < 0.05:
            rows.append(
                {
                    "src": names[a],
                    "dst": names[b],
                    "kind": "granger",
                    "stat": full[(a, b)][0],
                    "p": full[(a, b)][1],
                    "detail": {
                        "q": float(q[(a, b)]),
                        "recent_p": rec[(a, b)][1],
                        "recent_same": bool(rec[(a, b)][1] < 0.1),
                        "T": T,
                    },
                }
            )
    C = np.corrcoef(Z.T)

    def pcorr(a, b, S):
        idx = [a, b] + list(S)
        P = np.linalg.pinv(C[np.ix_(idx, idx)])
        return float(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]))

    adj = {(a, b) for a in range(N) for b in range(N) if a != b}
    sep: dict = {}
    for depth in range(3):
        for a, b in sorted({(min(x, y), max(x, y)) for x, y in adj}):
            if (a, b) not in adj:
                continue
            nb = sorted(({y for x, y in adj if x == a} | {y for x, y in adj if x == b}) - {a, b})
            for S in itertools.combinations(nb, depth):
                pr = pcorr(a, b, S)
                z = 0.5 * np.log((1 + pr) / (1 - pr + 1e-12)) * np.sqrt(T - len(S) - 3)
                if 2 * stats.norm.sf(abs(z)) > 0.01:
                    adj.discard((a, b)), adj.discard((b, a))
                    sep[(a, b)] = sep[(b, a)] = set(S)
                    break
    oriented: dict = {}
    for c in range(N):
        nbs = sorted(y for x, y in adj if x == c)
        for a, b in itertools.combinations(nbs, 2):
            if (a, b) not in adj and c not in sep.get((a, b), {c}):
                oriented[(a, c)] = oriented[(b, c)] = "v-structure"
    for a, b in sorted({(min(x, y), max(x, y)) for x, y in adj}):
        if (a, b) in oriented or (b, a) in oriented:
            src, dst = (a, b) if (a, b) in oriented else (b, a)
            how = "pc_v"
        else:
            x, y = Z[:, a], Z[:, b]
            rr = np.corrcoef(x, y)[0, 1] * (np.mean(x * np.tanh(y)) - np.mean(np.tanh(x) * y))
            src, dst = (a, b) if rr > 0 else (b, a)
            how = "lingam"
        rows.append(
            {
                "src": names[src],
                "dst": names[dst],
                "kind": how,
                "stat": float(abs(C[a, b])),
                "p": None,
                "detail": {"corr": float(C[a, b]), "T": T},
            }
        )
    return rows, names
