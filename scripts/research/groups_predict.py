# ruff: noqa: E501
# {
#   "責務": {"groups_predict": "グループ特徴(静的・地理・動的・季節)を足した予測の before→after を、未来を使わない四半期ごとの歩進で測る(暗号資産4本・円クロス6本、1時間・4時間・1日先)"},
#   "補足": [
#     "基準の特徴は scan/evalm.py と同じ。群の特徴は group_features の自分を除く平均など。動的な群は時間足の窓(過去30日)で決め、5分足へ持ち越す",
#     "全変種で同じ行を使う(群の特徴の欠けは0で埋める)。成績は、正解率・AUC・較正(ECE)・自信上位20%の費用後・日勝率・日シャープ・最悪の日・直近365日・前半後半"
#   ]
# }
# 使い方: PYTHONPATH=src nice -n 10 python scripts/research/groups_predict.py cr|fx 出力json
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import groups_data as G  # noqa: E402

from fx_trader.groups import dynamic as D  # noqa: E402
from fx_trader.groups import features as GF  # noqa: E402
from fx_trader.groups import seasonality as SE  # noqa: E402
from fx_trader.groups.taxonomy import load_default  # noqa: E402

warnings.filterwarnings("ignore")
TAX = load_default()
B = 300_000
STEP = 24 if sys.argv[1] == "cr" else 96
RETRAIN_DAYS = 182
HS = [12, 48, 288]
KIND = sys.argv[1]
SYMS = G.CRYPTO5 if KIND == "cr" else G.FX6
COST = 2.0 if KIND == "cr" else 1.0
STATIC_AXES = (
    ["ecosystem", "consensus", "mcap_band", "supply", "purpose"]
    if KIND == "cr"
    else [
        "ccy_economy",
        "ccy_region",
        "ccy_rate_level",
        "ccy_rate_direction",
        "ccy_intervention",
        "risk_role",
    ]
)
GEO_AXES = [] if KIND == "cr" else ["geo_subregion", "geo_continent"]
VARIANTS = ["base", "static", "geo", "dynamic", "season", "all", "placebo"]
if KIND == "cr":
    VARIANTS.remove("geo")


# 基準の特徴(evalm.feats と同じ)。c は対数でない終値の配列(格子の全長、欠けはnan)
# {
#   "責務": {"base_feats": "基準の特徴(evalm.feats と同じ)を作る"}
# }
def base_feats(close, volume, high, low, ts, mkt=None):
    c = pd.Series(np.log(close))
    r1 = c.diff()
    sig = r1.rolling(288, min_periods=200).std().shift(1)
    F = {}
    for k in (1, 3, 6, 12, 36, 72, 288):
        F[f"z{k}"] = (c - c.shift(k)) / (sig * np.sqrt(k))
    rv = lambda w: (r1**2).rolling(w, min_periods=w // 2).sum()  # noqa: E731
    F["rv12_288"] = np.log(rv(12) / rv(288) * 24 + 1e-12)
    F["rv72_288"] = np.log(rv(72) / rv(288) * 4 + 1e-12)
    F["semi"] = (
        (r1.clip(lower=0) ** 2).rolling(72).sum() - (r1.clip(upper=0) ** 2).rolling(72).sum()
    ) / (rv(72) + 1e-18)
    F["jump"] = r1.abs().rolling(72).max() / np.sqrt(rv(72) + 1e-18)
    F["pos288"] = (c - c.rolling(288).min()) / (c.rolling(288).max() - c.rolling(288).min() + 1e-12)
    F["dev288"] = (c - c.rolling(288).mean()) / (sig * np.sqrt(288))
    if volume is not None and not np.isnan(volume).all():
        v = pd.Series(volume).fillna(0)
        v12 = v.rolling(12).sum()
        med = v12.rolling(288, min_periods=100).median().shift(1)
        F["relvol"] = np.log((v12 + 1) / (med + 1))
        F["relvol1"] = np.log((v + 1) / (v.rolling(288, min_periods=100).median().shift(1) + 1))
        hi = pd.Series(high).rolling(12, min_periods=6).max()
        lo = pd.Series(low).rolling(12, min_periods=6).min()
        F["range12"] = np.log(hi / lo + 1e-12) / (sig * np.sqrt(12))
        F["sgn_vol"] = F["z12"] * F["relvol"]
    h = ((ts // 3600000) % 24).astype(float)
    F["h_sin"] = pd.Series(np.sin(2 * np.pi * h / 24))
    F["h_cos"] = pd.Series(np.cos(2 * np.pi * h / 24))
    F["wkend"] = pd.Series((((ts // 86400000) + 4) % 7 >= 5).astype(float))
    if mkt is not None:
        for k in (1, 3, 12, 72):
            F[f"m_z{k}"] = mkt[f"z{k}"]
    return pd.DataFrame(F), c.values, sig.values


# {
#   "責務": {"load_grid": "5分足を、共通の時刻の格子へ並べ、取引の無い足を短く持ち越す"}
# }
def load_grid():
    zs = {s: np.load(G.SCAN + f"{s}.npz") for s in SYMS}
    t0 = min(int(z["t0"]) for z in zs.values())
    n = max(int(z["t0"]) + len(z["close"]) * B for z in zs.values())
    n = (n - t0) // B
    ts = t0 + np.arange(n) * B
    out = {}
    for s, z in zs.items():
        off = (int(z["t0"]) - t0) // B
        d = {}
        for k in ("close", "volume", "high", "low"):
            a = np.full(n, np.nan)
            if k in z.files:
                a[off : off + len(z[k])] = z[k]
            else:
                a = None
            d[k] = a
        # 取引の無い足(欠け)は、価格が動かなかった足として短く持ち越す(持ち越さないと、特徴の窓に欠けが入り、使える行が数%に減る)
        lim = 6 if KIND == "cr" else 2
        c = pd.Series(d["close"]).ffill(limit=lim).values
        for k in ("high", "low"):
            if d[k] is not None:
                d[k] = np.where(np.isnan(d[k]), c, d[k])
        if d["volume"] is not None:
            d["volume"] = np.where(np.isnan(d["volume"]), 0.0, d["volume"])
        d["close"] = c
        out[s] = d
    return ts, out


# {
#   "責務": {"build": "全銘柄の基準の特徴・終値・変動を作る"}
# }
def build():
    ts, data = load_grid()
    n = len(ts)
    lead = SYMS[0]
    Fm, _, _ = base_feats(
        data[lead]["close"], data[lead]["volume"], data[lead]["high"], data[lead]["low"], ts
    )
    feats, cl, sg = {}, {}, {}
    for s in SYMS:
        d = data[s]
        feats[s], cl[s], sg[s] = base_feats(
            d["close"], d["volume"], d["high"], d["low"], ts, mkt=None if s == lead else Fm
        )
        if s == lead:
            feats[s], cl[s], sg[s] = base_feats(
                d["close"], d["volume"], d["high"], d["low"], ts, mkt=Fm
            )
    return ts, data, feats, cl, sg


# 時間足の収益(行=時間, 列=銘柄)。動的な群を決める行
# {
#   "責務": {"hourly_returns": "5分足の終値から、時間足の収益(行=時間、列=銘柄)を作る"}
# }
def hourly_returns(ts, cl):
    hr = ts // 3_600_000
    uh, first = np.unique(hr, return_index=True)
    last = np.r_[first[1:] - 1, len(ts) - 1]
    P = np.column_stack([pd.Series(cl[s][last]).ffill(limit=12).values for s in SYMS])
    R = np.vstack([np.full((1, P.shape[1]), np.nan), np.diff(P, axis=0)])
    return uh, R


# {
#   "責務": {"group_blocks": "サンプル行での、軸ごとのグループ特徴の列(静的・地理・動的)を作る"}
# }
def group_blocks(ts, feats, cl, sg, idx):
    """サンプル行 idx での、変種ごとの群の特徴の列(辞書: 変種の部品名 → (行列, 列名))"""
    n = len(SYMS)
    Z = {k: np.column_stack([feats[s][f"z{k}"].values[idx] for s in SYMS]) for k in (3, 12, 72)}
    blocks = {}

    # {
    #   "責務": {"make": "群の一覧から、銘柄ごとのグループ特徴の列と名前を作る"}
    # }
    def make(masks_fn, tag, leader=None):
        cols = {i: [] for i in range(n)}
        names = []
        for k in (12, 72):
            f = GF.group_features(Z[k], masks_fn, leader=leader)
            use = ["grp_ret", "grp_resid"] + (["grp_disp", "grp_rank"] if k == 12 else [])
            if leader is not None and k == 12:
                use += ["grp_lead_ret", "grp_lag_gap"]
            for u in use:
                names.append(f"{tag}_{u}_{k}")
                for i in range(n):
                    cols[i].append(np.nan_to_num(f[u][:, i]))
        return {i: np.column_stack(cols[i]) for i in range(n)}, names

    for axis in STATIC_AXES + GEO_AXES:
        m, _ = TAX.membership(SYMS, axis)
        if m.sum() == 0:
            continue
        # 群が1つしかない/全員1人の軸は落とす
        if not ((m.sum(0) >= 2).any()):
            continue
        blocks[("static" if axis in STATIC_AXES else "geo", axis)] = make(
            GF.static_masks(m, len(idx)), axis[:10]
        )
    # 動的: 時間足の過去30日の窓、毎日再計算
    uh, Rh = hourly_returns(ts, cl)
    hmap = np.searchsorted(uh, ts[idx] // 3_600_000)
    mk = np.nanmean(Rh, axis=1)
    lab_c = D.dynamic_labels(
        "cluster", np.nan_to_num(Rh), window=24 * 30, every=24, n_bands=3 if n > 4 else 2
    )[hmap]
    lab_l = D.dynamic_labels("lead", np.nan_to_num(Rh), window=24 * 30, every=24, n_bands=3)[hmap]
    lab_b = D.dynamic_labels(
        "beta", np.nan_to_num(Rh), window=24 * 30, every=24, n_bands=3, side=np.nan_to_num(mk)
    )[hmap]
    lab_v = D.dynamic_labels("vol", np.nan_to_num(Rh), window=24 * 30, every=24, n_bands=3)[hmap]
    blocks[("dynamic", "cluster")] = make(GF.label_masks(lab_c), "dcl", leader=(lab_l == 3))
    blocks[("dynamic", "beta")] = make(GF.label_masks(lab_b), "dbeta")
    blocks[("dynamic", "vol")] = make(GF.label_masks(lab_v), "dvol")
    return blocks


# {
#   "責務": {"season_block": "季節性の特徴の列を銘柄ごとに作る"}
# }
def season_block(ts, cl, idx, h):
    cols = {}
    names = None
    for i, s in enumerate(SYMS):
        c = np.log(cl[s])
        r = np.r_[np.nan, np.diff(c)]
        if KIND == "cr":
            f = SE.season_features(
                ts, r, calendar="us", dst=None, seasons=["hydro_wet", "texas_summer"], lag=h
            )
        else:
            leg = TAX.normalize(s)
            cal = TAX.primary(s, "holiday_calendar") or "us"
            f = SE.season_features(
                ts, r, calendar=cal, dst=TAX.primary(s, "dst") or "none", seasons=[], lag=h
            )
            hj, tj, pj = SE.holiday_features(SE.day_of(ts), "jp")
            f.update(hol_jp=hj, hol_jp_next=tj)
        names = sorted(f)
        cols[i] = np.column_stack([np.nan_to_num(f[k][idx]) for k in names])
    return cols, names


# {
#   "責務": {"day_idx": "時刻から、日本時間7時境の取引日の番号を返す"}
# }
def day_idx(ts):
    return (ts + 2 * 3600000) // 86400000


# {
#   "責務": {"metrics": "予測確率から、正解率・AUC・ECE・自信別の費用後・日勝率・日シャープ・前半後半・直近を返す"}
# }
def metrics(p, y, t, cost):
    ok = np.isfinite(p)
    p, y, t = p[ok], y[ok], t[ok]
    yb = (y > 0).astype(int)
    out = {"n": int(len(p)), "acc": float(((p > 0.5) == (yb == 1)).mean()), "auc": float(roc_auc_score(yb, p)),
           "brier": float(((p - yb) ** 2).mean())}  # fmt: skip
    q = np.quantile(p, np.linspace(0, 1, 11))
    ece = 0.0
    for a, b in zip(q[:-1], q[1:], strict=True):
        m = (p >= a) & (p <= b)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - yb[m].mean())
    out["ece"] = float(ece)
    conf = np.abs(p - 0.5)
    mid, recent = np.median(t), t.max() - 365 * 86400000

    # {
    #   "責務": {"trade_stats": "取引の一部について、正解率・費用後・日勝率・日シャープ・最悪の日を返す"}
    # }
    def trade_stats(mask, tag):
        sg = np.where(p[mask] > 0.5, 1, -1)
        g = y[mask] * sg * 1e4
        net = g - cost
        d = day_idx(t[mask])
        ud, inv = np.unique(d, return_inverse=True)
        dp = np.bincount(inv, net)
        o = {f"{tag}_acc": float((g > 0).mean()), f"{tag}_net": float(net.mean()), f"{tag}_n": int(mask.sum()),
             f"{tag}_daywin": float((dp > 0).mean()), f"{tag}_daysharpe": float(dp.mean() / (dp.std() + 1e-9)), f"{tag}_worst": float(dp.min())}  # fmt: skip
        return o

    for cov in (1.0, 0.2, 0.05):
        m = conf >= np.quantile(conf, 1 - cov)
        out.update(trade_stats(m, f"c{int(cov * 100)}"))
        if cov == 0.2:
            for nm, mm in (("h1", t < mid), ("h2", t >= mid), ("r365", t >= recent)):
                if (m & mm).sum() > 30:
                    out.update(trade_stats(m & mm, f"c20_{nm}"))
    return out


# {
#   "責務": {"main": "時間幅ごとに、半年ごとの歩進で全変種を学習・評価して、jsonへ保存する"}
# }
def main():
    ts, data, feats, cl, sg = build()
    n = len(SYMS)
    T = len(ts)
    idx_all = np.arange(300, T - 1, STEP)
    # 基準の行列(銘柄ごと)
    base_names = list(feats[SYMS[0]].columns)
    blocks = group_blocks(ts, feats, cl, sg, idx_all)
    res = {}
    for h in HS:
        idx = idx_all[idx_all < T - h]
        sel = {}
        # 行ごとのラベルと、全変種で共通に使える行
        ys, rows = [], []
        for i, s in enumerate(SYMS):
            pos = np.searchsorted(idx_all, idx)  # idx_all 内の位置
            fw = np.full(T, np.nan)
            fw[:-h] = cl[s][h:] - cl[s][:-h]
            fw = np.log(cl[s][np.minimum(idx + h, T - 1)]) - np.log(cl[s][idx])
            Xb = feats[s].iloc[idx].values
            ok = np.isfinite(Xb).all(1) & np.isfinite(fw)
            rows.append((i, s, pos, idx, Xb, fw, ok))
        sb, sb_cols = season_block(ts, cl, idx_all, h)
        T_ = np.concatenate([ts[r[3]][r[6]] for r in rows])
        Y = np.concatenate([r[5][r[6]] for r in rows])
        S = np.concatenate([[r[1]] * int(r[6].sum()) for r in rows])
        parts = {"base": np.vstack([r[4][r[6]] for r in rows])}
        blk = {}
        for key, (colsd, names) in blocks.items():
            blk[key] = np.vstack([colsd[r[0]][r[2][r[6]]] for r in rows])
        parts["season"] = np.vstack([sb[r[0]][r[2][r[6]]] for r in rows])
        stat = [blk[k] for k in blk if k[0] == "static"]
        geo = [blk[k] for k in blk if k[0] == "geo"]
        dyn = [blk[k] for k in blk if k[0] == "dynamic"]
        mats = {"base": parts["base"]}
        mats["static"] = np.hstack([parts["base"]] + stat)
        if KIND == "fx":
            mats["geo"] = np.hstack([parts["base"]] + geo)
        mats["dynamic"] = np.hstack([parts["base"]] + dyn)
        mats["season"] = np.hstack([parts["base"], parts["season"]])
        mats["all"] = np.hstack([parts["base"]] + stat + geo + dyn + [parts["season"]])
        shift = np.roll(np.hstack(stat), 5000, axis=0)
        mats["placebo"] = np.hstack([parts["base"], shift])
        q = T_ // (86400000 * RETRAIN_DAYS)
        qs = np.unique(q)
        q0 = qs[0]
        P = {(v, m): np.full(len(Y), np.nan) for v in VARIANTS for m in ("logit", "gbm")}
        for qq in qs:
            if qq < q0 + 3:
                continue
            te = q == qq
            tr = T_ < T_[te].min() - h * B * 2
            tr[1::2] = False  # 学習は1行おき(速さのため)
            if tr.sum() < 2500 or te.sum() < 200:
                continue
            yb = (Y[tr] > 0).astype(int)
            for v in VARIANTS:
                X = mats[v]
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
                P[(v, "logit")][te] = (
                    LogisticRegression(C=0.05, max_iter=300)
                    .fit((X[tr] - mu) / sd, yb)
                    .predict_proba((X[te] - mu) / sd)[:, 1]
                )
                P[(v, "gbm")][te] = (
                    HistGradientBoostingClassifier(
                        max_depth=3,
                        learning_rate=0.08,
                        max_iter=50,
                        min_samples_leaf=400,
                        l2_regularization=10.0,
                        random_state=0,
                    )
                    .fit(X[tr], yb)
                    .predict_proba(X[te])[:, 1]
                )
            print(f"h={h} q={qq} done", flush=True)
        for (v, m), p in P.items():
            res[f"{v}|{m}|{h}"] = metrics(p, Y, T_, COST)
            res[f"{v}|{m}|{h}"]["ncols"] = int(mats[v].shape[1])
        np.savez(
            G.CACHE + f"pred_{KIND}_{h}.npz",
            Y=Y,
            T=T_,
            S=S,
            **{f"{v}__{m}": p for (v, m), p in P.items()},
        )
        json.dump(res, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
    print("done")


if __name__ == "__main__":
    main()
