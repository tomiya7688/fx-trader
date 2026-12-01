# {
#   "責務": {"screen": "関連の走査。目的変数×全特徴の対を、(1段目)ピアソン・スピアマン・分位ごとの条件付き平均で全部測り、(2段目)上位の候補に距離相関・KSG相互情報量・転送エントロピー・グレンジャー・木/GBMの重要度・順列重要度・SHAP・安定性選択を当てて、手法の一致・前半後半・直近・時間減衰で採点する"},
#   "補足": [
#     "多重検定は、試した対の総数(1段目の全対)で、Benjamini-Hochberg(偽発見率)とBonferroniの両方を出します。2段目は2段目の対の数で補正します",
#     "p値の有効標本数は、重み(Kish)と、特徴・目的変数の1次の自己相関(1-ρxρy)/(1+ρxρy)で縮めます。窓の重なる特徴の見かけの有意を抑えます",
#     "スピアマンの順位は全期間の周辺分布で付けた近似です。逐次の検証(validate)では、その時点までの過去だけで作り直します",
#     "全期間を同じ重みにしないため、時間減衰(半減期365日)の相関・前半/後半・直近365日を並べます(要件の項8・9)"
#   ]
# }
import json
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from fx_trader.engine import methods as M

METHODS = (
    "pearson",
    "spearman",
    "quantile",
    "dcor",
    "mi",
    "te",
    "granger",
    "rf",
    "gbm_perm",
    "shap",
    "stability",
)
HALF_LIFE = 365.0
RECENT_DAYS = 365
CHUNK = 700
MIN_TARGET_ROWS = 300
ALPHA = 0.05


# {
#   "責務": {"bh_q": "Benjamini-Hochbergのq値(偽発見率)。NaNは無視してそのままNaN"},
#   "引数": {"p": "p値の配列(任意の形)"}, "戻り値": {"q": "同じ形のq値"}
# }
def bh_q(p: np.ndarray) -> np.ndarray:
    flat = np.asarray(p, dtype=float).ravel()
    q = np.full(flat.shape, np.nan)
    ok = np.isfinite(flat)
    pv = flat[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q.reshape(np.shape(p))


# {
#   "責務": {"_wcorr": "重みつき・欠損対応の相関を、列の塊に対して重みの組(k個)ぶんまとめて求める"},
#   "引数": {"Mk": "有限なら1(n×c)", "V0": "値(欠損は0)(n×c)", "V2": "V0の2乗", "W": "重み(n×k)", "y": "目的(n)(無効は0)", "rho_x": "列の1次の自己相関(c)", "rho_y": "目的の自己相関"},
#   "戻り値": {"r": "相関(k×c)", "p": "p値(k×c)", "n": "重み付き件数(k×c)"}
# }
def _wcorr(Mk, V0, V2, W, y, rho_x, rho_y):
    sw = W.T @ Mk
    sw2 = (W**2).T @ Mk
    Sx = W.T @ V0
    Sxx = W.T @ V2
    Wy = W * y[:, None]
    Sy = Wy.T @ Mk
    Sxy = Wy.T @ V0
    Syy = (W * (y**2)[:, None]).T @ Mk
    with np.errstate(divide="ignore", invalid="ignore"):
        mx, my = Sx / sw, Sy / sw
        cov = Sxy / sw - mx * my
        vx = Sxx / sw - mx**2
        vy = Syy / sw - my**2
        r = cov / np.sqrt(vx * vy)
        neff = sw**2 / sw2
        rr = np.clip(rho_x[None, :] * rho_y, -0.9, 0.99)
        neff = neff * (1 - rr) / (1 + rr)
        t = r * np.sqrt(np.maximum(neff - 2, 1e-9) / np.maximum(1 - r**2, 1e-12))
    p = 2 * stats.t.sf(np.abs(t), np.maximum(neff - 2, 1))
    bad = ~np.isfinite(r) | (neff < 30)
    r[bad], p[bad] = np.nan, np.nan
    return r, p, sw


# {
#   "責務": {"_lag1_corr": "列ごとの1次の自己相関(連続する2行とも有限な行だけで)"},
#   "引数": {"Mk": "有限の印", "V0": "値(欠損0)"}, "戻り値": {"rho": "c個"}
# }
def _lag1_corr(Mk, V0):
    both = Mk[1:] * Mk[:-1]
    nb = both.sum(0)
    a, b = V0[1:], V0[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ma, mb = (both * a).sum(0) / nb, (both * b).sum(0) / nb
        cov = (both * a * b).sum(0) / nb - ma * mb
        va, vb = (both * a * a).sum(0) / nb - ma**2, (both * b * b).sum(0) / nb - mb**2
        rho = cov / np.sqrt(va * vb)
    return np.nan_to_num(rho)


# {
#   "責務": {"Stage1": "1段目の結果。目的変数(行)×特徴(列)の配列"},
#   "フィールド": {"arrays": "名前→(m×p)配列。pr/pp=ピアソン、sr/sp=スピアマン、sh1/sh2=前半/後半、srec=直近、sdec/sdecp=時間減衰、qs/qp=分位の差とp、n=件数", "valid": "目的変数ごとの有効な行数"}
# }
@dataclass
class Stage1:
    arrays: dict = field(default_factory=dict)
    valid: np.ndarray | None = None


# {
#   "責務": {"stage1": "全対をピアソン・スピアマン・分位ごとの条件付き平均で測る(特徴を塊に分け、目的変数ごとに重みを変えて行列計算)"},
#   "処理": ["目的変数ごとに、全期間・前半・後半・直近365日・時間減衰(半減期365日)の5つの重みを作る", "スピアマンは全期間の順位(百分位)に変換した値でのピアソン", "分位は上位20%と下位20%のyの平均の差(Welchのt)"],
#   "引数": {"cal": "日の配列", "X": "特徴行列(n×p float32)", "Y": "目的変数行列(n×m)", "log": "進捗関数"},
#   "戻り値": {"s1": "Stage1"}
# }
def stage1(cal: np.ndarray, X: np.ndarray, Y: np.ndarray, log=print) -> Stage1:
    n, p = X.shape
    m = Y.shape[1]
    keys = ("pr", "pp", "sr", "sp", "sh1", "sh2", "srec", "sdec", "sdecp", "qs", "qp", "n")
    A = {k: np.full((m, p), np.nan, dtype=np.float32) for k in keys}
    Yf = np.isfinite(Y)
    valid = Yf.sum(0)
    Wl, y0, rho_y = [], [], []
    for j in range(m):
        ok = Yf[:, j]
        idx = np.flatnonzero(ok)
        W = np.zeros((n, 5))
        if len(idx) >= MIN_TARGET_ROWS:
            W[ok, 0] = 1
            half = idx[len(idx) // 2]
            W[idx[idx < half], 1] = 1
            W[idx[idx >= half], 2] = 1
            last = cal[idx[-1]]
            W[ok & (cal > last - RECENT_DAYS), 3] = 1
            W[ok, 4] = np.exp(-np.log(2) * (last - cal[ok]) / HALF_LIFE)
        yy = np.where(ok, Y[:, j], 0.0).astype(float)
        yy[ok] = yy[ok] - 0  # 値はそのまま(平均は相関の式の中で引く)
        both = ok[1:] & ok[:-1]
        rho_y.append(
            float(np.corrcoef(Y[1:, j][both], Y[:-1, j][both])[0, 1]) if both.sum() > 30 else 0.0
        )
        Wl.append(W)
        y0.append(yy)
    t0 = time.time()
    for c0 in range(0, p, CHUNK):
        Xc = X[:, c0 : c0 + CHUNK].astype(np.float64)
        Mk = np.isfinite(Xc).astype(np.float64)
        V0 = np.where(Mk > 0, Xc, 0.0)
        V2 = V0**2
        rho_x = _lag1_corr(Mk, V0)
        import pandas as pd

        U = pd.DataFrame(Xc).rank(pct=True).to_numpy()
        Um = np.isfinite(U).astype(np.float64)
        U0 = np.where(Um > 0, U, 0.0)
        U2 = U0**2
        Top = ((U > 0.8) & (Um > 0)).astype(np.float64)
        Bot = ((U <= 0.2) & (Um > 0)).astype(np.float64)
        sl = slice(c0, c0 + Xc.shape[1])
        for j in range(m):
            if valid[j] < MIN_TARGET_ROWS:
                continue
            W, yy = Wl[j], y0[j]
            r, pv, sw = _wcorr(Mk, V0, V2, W[:, :1], yy, rho_x, rho_y[j])
            A["pr"][j, sl], A["pp"][j, sl] = r[0], pv[0]
            A["n"][j, sl] = sw[0]
            r, pv, _ = _wcorr(Um, U0, U2, W, yy, rho_x, rho_y[j])
            A["sr"][j, sl], A["sp"][j, sl] = r[0], pv[0]
            A["sh1"][j, sl], A["sh2"][j, sl], A["srec"][j, sl] = r[1], r[2], r[3]
            A["sdec"][j, sl], A["sdecp"][j, sl] = r[4], pv[4]
            w = W[:, 0]
            fac = np.clip((1 - rho_x * rho_y[j]) / (1 + rho_x * rho_y[j]), 0.02, 1.0)
            stt = {}
            for nm, ind in (("t", Top), ("b", Bot)):
                cnt = (w @ ind) * fac
                s1 = (w * yy) @ ind
                s2 = (w * yy**2) @ ind
                with np.errstate(divide="ignore", invalid="ignore"):
                    mean = s1 / (w @ ind)
                    var = (s2 / (w @ ind) - mean**2) * (w @ ind) / np.maximum(w @ ind - 1, 1)
                stt[nm] = (mean, var, cnt)
            with np.errstate(divide="ignore", invalid="ignore"):
                diff = stt["t"][0] - stt["b"][0]
                se = np.sqrt(stt["t"][1] / stt["t"][2] + stt["b"][1] / stt["b"][2])
                tt = diff / se
            okq = (stt["t"][2] >= 20) & (stt["b"][2] >= 20) & np.isfinite(tt)
            A["qs"][j, sl] = np.where(okq, diff, np.nan)
            A["qp"][j, sl] = np.where(okq, 2 * stats.norm.sf(np.abs(tt)), np.nan)
        log(f"[stage1] 特徴 {min(c0 + CHUNK, p)}/{p} {time.time() - t0:.0f}s")
    return Stage1(A, valid)


# {
#   "責務": {"pick_candidates": "目的変数ごとに、1段目のp値が小さい上位k個の特徴(スピアマン・ピアソン・分位の最小p順)を選ぶ"},
#   "引数": {"s1": "Stage1", "k": "個数"}, "戻り値": {"cands": "目的変数ごとの特徴番号の配列"}
# }
def pick_candidates(s1: Stage1, k: int) -> list[np.ndarray]:
    a = s1.arrays
    pmin = np.fmin(np.fmin(a["sp"], a["pp"]), a["qp"])
    out = []
    for j in range(pmin.shape[0]):
        row = np.where(np.isfinite(pmin[j]), pmin[j], 9)
        out.append(
            np.argsort(row)[:k] if s1.valid[j] >= MIN_TARGET_ROWS else np.array([], dtype=int)
        )
    return out


# {
#   "責務": {"stage2": "目的変数ごとに上位候補へ、距離相関・KSG相互情報量・転送エントロピー・グレンジャー・RF/GBM/SHAP・安定性選択を当てる"},
#   "引数": {"X": "特徴行列", "Y": "目的変数行列", "cands": "候補", "seed": "乱数の種", "log": "進捗", "fast": "True なら重い手法(MI・SHAP等)を軽くする(動作確認用)"},
#   "戻り値": {"res": "{(目的変数番号, 特徴番号): {手法: (統計量, p または None)}}"}
# }
def stage2(X, Y, cands, seed=0, log=print, fast=False):
    res: dict = {}
    t0 = time.time()
    for j, cand in enumerate(cands):
        if len(cand) < 8:
            continue
        rng = np.random.default_rng(seed + j)
        rows = np.flatnonzero(np.isfinite(Y[:, j]))
        Xs = X[rows][:, cand].astype(np.float64)
        y = Y[rows, j].astype(np.float64)
        keep = np.isfinite(Xs).mean(0) > 0.5
        if keep.sum() < 8 or len(y) < M.MIN_ROWS:
            continue
        cj = cand[keep]
        Xs = Xs[:, keep]
        Xf = M.fill_median(Xs)
        out = {}
        out["dcor"] = M.dcor_scan(
            Xf, y, rng, max_rows=600 if fast else 1500, nulls=3 if fast else 6
        )
        out["mi"] = M.ksg_mi_scan(
            Xf, y, rng, max_rows=800 if fast else 2000, nulls=2 if fast else 4
        )
        out["te"] = M.te_scan(Xf, y, rng, nulls=30 if fast else 100)
        out["granger"] = M.granger_scan(Xf, y)
        rf, perm, perm_z, shap = M.tree_importances(
            Xs, y, rng, shap_top=6 if fast else 15, n_est=20 if fast else 60
        )
        out["rf"], out["gbm_perm"], out["shap"] = (rf, None), (perm, perm_z), (shap, None)
        out["stability"] = (M.stability_selection(Xf, y, rng, boots=8 if fast else 30), None)
        for i, f in enumerate(cj):
            res[(j, int(f))] = {
                k: (float(v[0][i]), None if v[1] is None else float(v[1][i]))
                for k, v in out.items()
            }
        if j % 5 == 0:
            log(f"[stage2] 目的変数 {j + 1}/{len(cands)} {time.time() - t0:.0f}s")
    return res


# {
#   "責務": {"score_pairs": "1段目と2段目の結果から、(目的変数,特徴)ごとに、手法の一致数・前半後半・直近・時間減衰・FDR・Bonferroni で採点した表を作る"},
#   "処理": [
#     "1段目: ピアソン・スピアマン・分位は全対のBH(q<0.05)で合否", "2段目: dcor・MI・TE・グレンジャーは2段目の全対でBHし合否。RFは重要度が一様の3倍以上、GBM順列は z>2 かつ正、SHAPは上位5かつ合計の10%以上、安定性は頻度0.6以上",
#     "採点(0〜100): 一致数/11×40 + 前半後半の同符号(各1以上のt)15 + 直近365日の同符号で強さが半分以上15 + 時間減衰が同符号でp<0.05 15 + FDR 10 + Bonferroni 5"
#   ],
#   "引数": {"s1": "Stage1", "res": "stage2の結果", "n_pairs": "1段目の対の総数(Bonferroni用)"},
#   "戻り値": {"rows": "辞書の一覧(score降順)。キー: j,f,score,agreement,passes,flags,detail"}
# }
def score_pairs(s1: Stage1, res: dict, n_pairs: int) -> list[dict]:
    a = s1.arrays
    q = {"pearson": bh_q(a["pp"]), "spearman": bh_q(a["sp"]), "quantile": bh_q(a["qp"])}
    fam = {}
    for mname in ("dcor", "mi", "te", "granger"):
        keys = [k for k, v in res.items() if v[mname][1] is not None and np.isfinite(v[mname][1])]
        qs = bh_q(np.array([res[k][mname][1] for k in keys])) if keys else np.array([])
        fam[mname] = dict(zip(keys, qs))
    shap_rank, by_t = {}, {}
    for (j, f), v in res.items():
        by_t.setdefault(j, []).append((v["shap"][0], f))
    for j, lst in by_t.items():
        tot = sum(s for s, _ in lst) or 1.0
        for r, (s, f) in enumerate(sorted(lst, reverse=True)):
            shap_rank[(j, f)] = (r, s / tot)
    rf_share = {}
    for j, lst in by_t.items():
        tot = sum(res[(j, f)]["rf"][0] for _, f in lst) or 1.0
        for _, f in lst:
            rf_share[(j, f)] = res[(j, f)]["rf"][0] / tot * len(lst)
    rows = []
    for (j, f), v in res.items():
        pas = {
            "pearson": q["pearson"][j, f] < ALPHA,
            "spearman": q["spearman"][j, f] < ALPHA,
            "quantile": q["quantile"][j, f] < ALPHA,
            "dcor": fam["dcor"].get((j, f), 1) < ALPHA,
            "mi": fam["mi"].get((j, f), 1) < ALPHA,
            "te": fam["te"].get((j, f), 1) < ALPHA,
            "granger": fam["granger"].get((j, f), 1) < ALPHA,
            "rf": rf_share.get((j, f), 0) >= 3.0,
            "gbm_perm": v["gbm_perm"][0] > 0 and v["gbm_perm"][1] > 2,
            "shap": shap_rank.get((j, f), (99, 0))[0] < 5
            and shap_rank.get((j, f), (99, 0))[1] >= 0.1,
            "stability": v["stability"][0] >= 0.6,
        }
        pas = {k: bool(x) for k, x in pas.items()}
        r_all, r1, r2, rrec, rdec = (
            float(a[k][j, f]) for k in ("sr", "sh1", "sh2", "srec", "sdec")
        )
        sgn = np.sign(r_all)
        # 前半・後半: 同符号で、どちらも |r|*sqrt(n/2) が1以上(t≈1)
        n_half = float(a["n"][j, f]) / 2
        halves = bool(
            np.sign(r1) == sgn
            and np.sign(r2) == sgn
            and min(abs(r1), abs(r2)) * np.sqrt(max(n_half, 1)) >= 1.0
        )
        recent = bool(np.sign(rrec) == sgn and abs(rrec) >= 0.5 * abs(r_all))
        decay = bool(np.sign(rdec) == sgn and a["sdecp"][j, f] < ALPHA)
        fdr = bool(pas["pearson"] or pas["spearman"])
        pmin = float(np.nanmin([a["pp"][j, f], a["sp"][j, f]]))
        bonf = bool(pmin * n_pairs < ALPHA)
        agree = sum(pas.values())
        score = (
            agree / len(METHODS) * 40 + 15 * halves + 15 * recent + 15 * decay + 10 * fdr + 5 * bonf
        )
        rows.append(
            {
                "j": j,
                "f": f,
                "score": float(score),
                "agreement": agree,
                "passes": pas,
                "flags": {
                    "halves": halves,
                    "recent": recent,
                    "decay": decay,
                    "fdr": fdr,
                    "bonferroni": bonf,
                },
                "detail": {
                    "r_pearson": float(a["pr"][j, f]),
                    "r_spearman": r_all,
                    "r_first": r1,
                    "r_second": r2,
                    "r_recent": rrec,
                    "r_decay": rdec,
                    "q_spearman": float(q["spearman"][j, f]),
                    "p_min": pmin,
                    "quantile_spread": float(a["qs"][j, f]),
                    "n": float(a["n"][j, f]),
                    "dcor": v["dcor"][0],
                    "mi": v["mi"][0],
                    "te": v["te"][0],
                    "granger_F": v["granger"][0],
                    "perm_z": v["gbm_perm"][1],
                    "stability": v["stability"][0],
                },
            }
        )
    rows.sort(key=lambda r: (-r["score"], -r["agreement"]))
    return rows


# {
#   "責務": {"save_results": "1段目の有意な対と、採点表をsqliteに保存する(1段目は p<0.01 のものだけ。件数は state に残す)"},
#   "引数": {"store": "EngineStore", "s1": "Stage1", "fnames": "特徴名", "tnames": "目的変数名", "rows": "score_pairsの結果", "n_pairs": "対の総数"},
#   "副作用": {"pair_stats・scores・state": "置換"}
# }
def save_results(store, s1: Stage1, fnames, tnames, rows, n_pairs: int) -> None:
    a = s1.arrays
    qs = {"pearson": bh_q(a["pp"]), "spearman": bh_q(a["sp"]), "quantile": bh_q(a["qp"])}
    pr = []
    for meth, sk, pk in (
        ("pearson", "pr", "pp"),
        ("spearman", "sr", "sp"),
        ("quantile", "qs", "qp"),
    ):
        js, fs = np.nonzero(np.nan_to_num(a[pk], nan=1.0) < 0.01)
        for j, f in zip(js, fs):
            pr.append(
                (
                    tnames[j],
                    fnames[f],
                    meth,
                    float(a[sk][j, f]),
                    float(a[pk][j, f]),
                    float(qs[meth][j, f]),
                    int(qs[meth][j, f] < ALPHA),
                    int(a["n"][j, f]),
                )
            )
    store.replace_table("pair_stats", pr, 8)
    sc = []
    by_t: dict = {}
    for r in rows:
        by_t.setdefault(r["j"], []).append(r)
    for j, lst in by_t.items():
        for rk, r in enumerate(lst):
            sc.append(
                (
                    tnames[j],
                    fnames[r["f"]],
                    rk + 1,
                    r["score"],
                    r["agreement"],
                    json.dumps(
                        {"passes": r["passes"], "flags": r["flags"], **r["detail"]},
                        ensure_ascii=False,
                        default=float,
                    ),
                )
            )
    store.replace_table("scores", sc, 6)
    store.state_set("n_pairs_stage1", n_pairs)
    store.state_set("n_pairs_stage2", len(rows))
