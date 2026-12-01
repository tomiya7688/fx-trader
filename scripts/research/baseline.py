# 研究用の基準(ベースライン)の評価部品: 特徴、歩進、手法、評価の関数
# 使い方は baseline_review.py (比較の実行)と docs/features/research-structure-scan.md の「基準の見直し」を参照
import os, re, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
GRID_DIR = os.environ.get(
    "BASELINE_GRID_DIR",
    "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/",
)
BAR_MS = 300000
CRYPTO = ["BTC", "ETH", "XRP", "SOL"]
FX = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"]
COST_BP = {"cr": 2.0, "fx": 1.0}
STEP = 6
NJOBS = int(os.environ.get("OMP_NUM_THREADS", "1"))  # 木・RFの並列数(混んだ計算機では1が速い)
EXT_GROUPS = ["dist", "sgnvol", "accel", "xsec", "how"]
EXT_RE = r"^(dhi|dlo)\d+$|^sv(12|72)$|^acc\d+$|^ox\d+$|^rel(12|72)$|^(how|dow)_(sin|cos)$|^b_"


# {
#   "責務": {"load_grid": "5分格子の .npz を辞書で読む"},
#   "処理": ["GRID_DIR/銘柄.npz を読み、配列の辞書にする"],
#   "引数": {"sym": "銘柄名"},
#   "戻り値": {"d": "t0,close(,volume,high,low)の辞書"}
# }
def load_grid(sym):
    z = np.load(GRID_DIR + f"{sym}.npz")
    return {k: z[k] for k in z.files}


# {
#   "責務": {"base_feats": "参照実装(evalm.py)と同じ基本特徴を作る"},
#   "処理": ["複数時間幅の動き(変動で割る)", "変動の比・半変動・ジャンプ・レンジの位置", "出来高系(暗号のみ)", "時間帯と週末", "市場(先頭銘柄)の動き"],
#   "引数": {"d": "格子の辞書", "mkt": "先頭銘柄の特徴(時刻をそろえた表)か None"},
#   "戻り値": ["特徴の表", "時刻(ms)", "対数終値", "1本あたりの変動(直前までの288本の標準偏差)"],
#   "補足": ["行の条件(直前の1日に取引のない5分がない)は pos288 などの欠けで自然に効く", "予測時点までに確定した値だけを使う"]
# }
def base_feats(d, mkt=None):
    c = pd.Series(np.log(d["close"]))
    n = len(c)
    r1 = c.diff()
    sig = r1.rolling(288, min_periods=200).std().shift(1)
    F = {}
    for k in (1, 3, 6, 12, 36, 72, 288):
        F[f"z{k}"] = (c - c.shift(k)) / (sig * np.sqrt(k))
    rv = lambda w: (r1**2).rolling(w, min_periods=w // 2).sum()
    F["rv12_288"] = np.log(rv(12) / rv(288) * 24 + 1e-12)
    F["rv72_288"] = np.log(rv(72) / rv(288) * 4 + 1e-12)
    F["semi"] = (
        (r1.clip(lower=0) ** 2).rolling(72).sum() - (r1.clip(upper=0) ** 2).rolling(72).sum()
    ) / (rv(72) + 1e-18)
    F["jump"] = r1.abs().rolling(72).max() / np.sqrt(rv(72) + 1e-18)
    F["pos288"] = (c - c.rolling(288).min()) / (c.rolling(288).max() - c.rolling(288).min() + 1e-12)
    F["dev288"] = (c - c.rolling(288).mean()) / (sig * np.sqrt(288))
    if "volume" in d:
        v = pd.Series(d["volume"]).fillna(0)
        v12 = v.rolling(12).sum()
        med = v12.rolling(288, min_periods=100).median().shift(1)
        F["relvol"] = np.log((v12 + 1) / (med + 1))
        F["relvol1"] = np.log((v + 1) / (v.rolling(288, min_periods=100).median().shift(1) + 1))
        hi = pd.Series(d["high"]).rolling(12, min_periods=6).max()
        lo = pd.Series(d["low"]).rolling(12, min_periods=6).min()
        F["range12"] = np.log(hi / lo + 1e-12) / (sig * np.sqrt(12))
        F["sgn_vol"] = F["z12"] * F["relvol"]
    ts = int(d["t0"]) + np.arange(n) * BAR_MS
    h = ((ts // 3600000) % 24).astype(float)
    F["h_sin"] = pd.Series(np.sin(2 * np.pi * h / 24))
    F["h_cos"] = pd.Series(np.cos(2 * np.pi * h / 24))
    F["wkend"] = pd.Series((((ts // 86400000) + 4) % 7 >= 5).astype(float))
    if mkt is not None:
        for k in (1, 3, 12, 72):
            F[f"m_z{k}"] = mkt[f"z{k}"]
    return pd.DataFrame(F), ts, c.values, sig.values


# {
#   "責務": {"ext_feats": "追加の特徴の群(過去の高値安値からの距離、出来高の符号付き、動きの加速、他銘柄の平均、時間帯×曜日)を作る"},
#   "処理": ["群ごとに列を作る", "他銘柄の平均は、時刻をそろえた他銘柄のz12/z72の平均(自分を除く)"],
#   "引数": {"d": "格子の辞書", "F": "基本特徴の表", "c": "対数終値", "sig": "1本の変動", "ts": "時刻(ms)", "others": "他銘柄の {z12,z72} を時刻で引ける表(行=この銘柄の時刻)", "groups": "作る群の名前の一覧"},
#   "戻り値": {"E": "追加特徴の表(群ごとの列名は _GROUP_COLS 参照)"},
#   "補足": ["未来の値は使わない(rolling と shift のみ)", "sgnvol は出来高のある暗号資産のみ"]
# }
def ext_feats(d, F, c, sig, ts, others, groups):
    cs = pd.Series(c)
    E = {}
    r1 = cs.diff()
    if "dist" in groups:
        for w, nm in ((288, "288"), (2016, "2016")):
            mp = 288
            E[f"dhi{nm}"] = (cs - cs.rolling(w, min_periods=mp).max()) / (sig * np.sqrt(w))
            E[f"dlo{nm}"] = (cs - cs.rolling(w, min_periods=mp).min()) / (sig * np.sqrt(w))
    if "sgnvol" in groups and "volume" in d:
        v = pd.Series(d["volume"]).fillna(0)
        sv = np.sign(r1.fillna(0)) * v
        for w in (12, 72):
            E[f"sv{w}"] = sv.rolling(w).sum() / (v.rolling(w).sum() + 1e-12)
    if "accel" in groups:
        for k in (6, 12, 36):
            zk = F[f"z{k}"]
            E[f"acc{k}"] = zk - zk.shift(k)
    if "xsec" in groups and others is not None:
        for k in (12, 72):
            E[f"ox{k}"] = pd.Series(others[f"ox{k}"])
            E[f"rel{k}"] = F[f"z{k}"] - E[f"ox{k}"]
    if "how" in groups:
        how = (((ts // 3600000) + 96) % 168).astype(
            float
        )  # 週の中の時刻(1970-01-01は木曜0時 → 月曜0時に合わせる)
        E["how_sin"] = pd.Series(np.sin(2 * np.pi * how / 168))
        E["how_cos"] = pd.Series(np.cos(2 * np.pi * how / 168))
        E["dow_sin"] = pd.Series(np.sin(2 * np.pi * (how // 24) / 7))
        E["dow_cos"] = pd.Series(np.cos(2 * np.pi * (how // 24) / 7))
    return pd.DataFrame(E)


# {
#   "責務": {"build": "銘柄ごと・先の幅ごとに、特徴・時刻・先の対数リターン・1本の変動を作る"},
#   "処理": ["先頭銘柄を市場として基本特徴を作る", "追加の群があれば、他銘柄の平均を時刻で引いて追加", "先の対数リターン fw=c[i+h]-c[i] を作る"],
#   "引数": {"kind": "cr か fx", "hs": "先の幅(5分の本数)の一覧", "groups": "追加する特徴の群"},
#   "戻り値": {"out": "(銘柄, h, 特徴の表, 時刻, fw, 1本の変動)のリスト"}
# }
def build(kind, hs=(12, 48), groups=()):
    syms = CRYPTO if kind == "cr" else FX
    base = {s: load_grid(s) for s in syms if os.path.exists(GRID_DIR + f"{s}.npz")}
    lead = syms[0]
    Fl, tsl, cl, sl = base_feats(base[lead])
    mk = pd.DataFrame({k: Fl[k].values for k in ("z1", "z3", "z12", "z72")}, index=tsl)
    pre = {}
    for s, d in base.items():
        if s == lead:
            pre[s] = base_feats(d, mkt=Fl)
        else:
            ts0 = int(d["t0"]) + np.arange(len(d["close"])) * BAR_MS
            pre[s] = base_feats(d, mkt=mk.reindex(ts0).reset_index(drop=True))
    zs = {
        s: pd.DataFrame(
            {"z12": pre[s][0]["z12"].values, "z72": pre[s][0]["z72"].values}, index=pre[s][1]
        )
        for s in pre
    }
    out = []
    for s, d in base.items():
        Fs, ts, c, sig = pre[s]
        if groups:
            oth = None
            if "xsec" in groups:
                al = [zs[o].reindex(ts) for o in zs if o != s]
                oth = {
                    f"ox{k}": np.nanmean(np.stack([a[f"z{k}"].values for a in al]), axis=0)
                    for k in (12, 72)
                }
            E = ext_feats(d, Fs, c, sig, ts, oth, groups)
            Fs = pd.concat([Fs, E], axis=1)
        for h in hs:
            fw = np.full(len(c), np.nan)
            fw[:-h] = c[h:] - c[:-h]
            out.append((s, h, Fs, ts, fw, sig))
    return out


# {
#   "責務": {"stack": "銘柄の行を重ね、歩進に使う行(基本特徴が全てそろう行)を取り出す"},
#   "処理": ["5分格子を STEP 本おきに取る", "基本特徴(base_cols)が欠けず、先のリターンと変動が有限な行だけ残す", "追加特徴の欠けは0で埋める(標準化済みの特徴なので中立)", "標準化した目標 zt=fw/(sig*sqrt(h)) を ±5 に丸める"],
#   "引数": {"rows": "build の出力のうち同じ h のもの", "h": "先の幅", "base_cols": "行の条件に使う列の名前"},
#   "戻り値": ["X", "Y(先の対数リターン)", "T(時刻ms)", "S(銘柄)", "ZT(標準化した目標)", "列名"]
# }
def stack(rows, h, base_cols):
    X = []
    Y = []
    T = []
    S = []
    Z = []
    names = list(rows[0][2].columns)
    for s, hh, Fs, ts, fw, sig in rows:
        idx = np.arange(300, len(fw) - h, STEP)
        f = Fs.iloc[idx]
        ok = (
            f[base_cols].notna().all(axis=1).values
            & np.isfinite(fw[idx])
            & np.isfinite(sig[idx])
            & (sig[idx] > 0)
        )
        idx = idx[ok]
        X.append(Fs.iloc[idx].fillna(0.0).values)
        Y.append(fw[idx])
        T.append(ts[idx])
        S += [s] * len(idx)
        Z.append(np.clip(fw[idx] / (sig[idx] * np.sqrt(h)), -5, 5))
    return np.vstack(X), np.concatenate(Y), np.concatenate(T), np.array(S), np.concatenate(Z), names


# {
#   "責務": {"GBM_FIXED": "固定設定のGBM変種(深さ、最小葉、学習率、反復回数)。早期終了なし"},
#   "補足": ["l2 は全て10", "tuned の候補表(GRID)は内側の時間分割で選ぶ"]
# }
GBM_FIXED = {
    "gbm0": dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=800),
    "gbm_d3": dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=400),
    "gbm_d5": dict(max_depth=5, learning_rate=0.05, max_iter=150, min_samples_leaf=400),
    "gbm_d8": dict(max_depth=8, learning_rate=0.05, max_iter=150, min_samples_leaf=400),
    "gbm_l100": dict(max_depth=5, learning_rate=0.05, max_iter=150, min_samples_leaf=100),
    "gbm_l800": dict(max_depth=5, learning_rate=0.05, max_iter=150, min_samples_leaf=800),
    "gbm_lr03": dict(max_depth=5, learning_rate=0.03, max_iter=250, min_samples_leaf=400),
    "gbm_lr10": dict(max_depth=5, learning_rate=0.10, max_iter=75, min_samples_leaf=400),
}
GRID = [
    dict(max_depth=dp, min_samples_leaf=lf, learning_rate=lr, l2_regularization=10.0)
    for dp in (3, 5, 8)
    for lf in (100, 400, 800)
    for lr in (0.03, 0.1)
]
L2_EXTRA = (1.0, 100.0)
ES_MAX_ITER = {0.03: 400, 0.1: 150}


# {
#   "責務": {"_make": "目的(clf/reg_sq/reg_abs/tri)に応じた HistGradientBoosting を作る"},
#   "引数": {"kind": "目的", "p": "設定", "seed": "乱数", "bag": "True なら列の抽出(0.7)で多様化"},
#   "戻り値": {"model": "未学習のモデル"}
# }
def _make(kind, p, seed=0, bag=False):
    q = dict(
        max_depth=p["max_depth"],
        learning_rate=p["learning_rate"],
        max_iter=p["max_iter"],
        min_samples_leaf=p["min_samples_leaf"],
        l2_regularization=p.get("l2_regularization", 10.0),
        random_state=seed,
        early_stopping=False,
    )
    if bag:
        q["max_features"] = 0.7
    if kind in ("clf", "clf_w", "tri"):
        return HistGradientBoostingClassifier(**q)
    if kind == "reg_sq":
        return HistGradientBoostingRegressor(loss="squared_error", **q)
    return HistGradientBoostingRegressor(loss="absolute_error", **q)


# {
#   "責務": {"_score": "モデルの出力を、符号=向き、大きさ=自信のスコアにする"},
#   "引数": {"kind": "目的", "m": "学習済みモデル", "X": "特徴"},
#   "戻り値": {"s": "clf/clf_w: 上がる確率-0.5、tri: P(上)-P(下)、回帰: 予測値"}
# }
def _score(kind, m, X):
    if kind in ("clf", "clf_w"):
        return m.predict_proba(X)[:, 1] - 0.5
    if kind == "tri":
        pr = m.predict_proba(X)
        return pr[:, 2] - pr[:, 0]
    return m.predict(X)


# {
#   "責務": {"_staged_loss": "学習済みモデルの反復ごとの検証損失を返す(早期終了の反復回数を選ぶため)"},
#   "引数": {"kind": "目的", "m": "モデル", "X": "検証の特徴", "y": "検証の目標", "w": "検証の重み"},
#   "戻り値": {"loss": "反復ごとの損失の配列"}
# }
def _staged_loss(kind, m, X, y, w):
    out = []
    if kind in ("clf", "clf_w", "tri"):
        for pr in m.staged_predict_proba(X):
            pr = np.clip(pr, 1e-6, 1 - 1e-6)
            out.append(-np.average(np.log(pr[np.arange(len(y)), y]), weights=w))
    else:
        for pd_ in m.staged_predict(X):
            e = (pd_ - y) ** 2 if kind == "reg_sq" else np.abs(pd_ - y)
            out.append(np.average(e, weights=w))
    return np.array(out)


# {
#   "責務": {"_targets": "目的ごとの目標(y)と学習の重みを作る"},
#   "引数": {"kind": "目的", "Y": "先のリターン", "Z": "標準化した目標", "cost": "費用(対数リターンの単位)"},
#   "戻り値": ["y(分類は整数、回帰は実数)", "w(重み。無ければ1)"]
# }
def _targets(kind, Y, Z, cost):
    if kind == "clf":
        return (Y > 0).astype(int), np.ones(len(Y))
    if kind == "clf_w":
        return (Y > 0).astype(int), np.minimum(np.abs(Z), 3.0) + 1e-3
    if kind == "tri":
        return np.where(Y > cost, 2, np.where(Y < -cost, 0, 1)).astype(int), np.ones(len(Y))
    return Z.copy(), np.ones(len(Y))


# {
#   "責務": {"fit_es": "GBMを内側の時間分割(学習の最後の20%を検証)で早期終了して学習し、全学習データで再学習する"},
#   "処理": ["前80%で学習し、反復ごとの検証損失の最小の反復回数を選ぶ", "内側の検証でAUC(スコアと上がる/下がる)を測る", "選んだ反復回数で全学習データを再学習する"],
#   "引数": {"kind": "目的", "p": "設定", "X": "学習の特徴", "y": "目標", "w": "重み", "Y": "先のリターン(AUC用)", "n_in": "前80%の行数", "gap": "検証の前に空ける行数", "seeds": "再学習の乱数の一覧"},
#   "戻り値": ["再学習したモデルの一覧", "内側の検証AUC", "選んだ反復回数"],
#   "補足": ["時間順に並んだ学習データが前提", "再学習を省く時は seeds=[] にして内側のモデルだけ返す"]
# }
def fit_es(kind, p, X, y, w, Y, n_in, gap, seeds=(0,), bag=False, refit=True):
    a = max(n_in - gap, 100)
    m = _make(kind, dict(p, max_iter=ES_MAX_ITER.get(p["learning_rate"], 200)), 0, bag).fit(
        X[:a], y[:a], sample_weight=w[:a]
    )
    loss = _staged_loss(kind, m, X[n_in:], y[n_in:], w[n_in:])
    best = int(np.argmin(loss)) + 1
    sc = _score(kind, m, X[n_in:])
    auc = roc_auc_score((Y[n_in:] > 0).astype(int), sc)
    if not refit:
        return [m], auc, best
    ms = []
    for sd in seeds:
        mm = _make(kind, dict(p, max_iter=best), sd, bag)
        if bag:
            r = np.random.default_rng(sd)
            sel = np.sort(r.choice(len(X), int(len(X) * 0.8), replace=False))
            mm.fit(X[sel], y[sel], sample_weight=w[sel])
        else:
            mm.fit(X, y, sample_weight=w)
        ms.append(mm)
    return ms, auc, best


# {
#   "責務": {"tune_gbm": "内側の時間分割で、GBMの設定(深さ・最小葉・学習率、続いてL2)を選ぶ"},
#   "処理": ["GRID(18設定)を内側の検証AUCで比べる", "最良の設定でL2を変えて(1,100)比べる"],
#   "引数": {"X": "学習の特徴", "Y": "先のリターン", "n_in": "前80%の行数", "gap": "ギャップの行数"},
#   "戻り値": ["最良の設定", "試した設定の数"]
# }
def tune_gbm(X, Y, n_in, gap):
    y = (Y > 0).astype(int)
    w = np.ones(len(Y))
    best = None
    tried = 0
    for p in GRID:
        _, auc, _ = fit_es("clf", p, X, y, w, Y, n_in, gap, refit=False)
        tried += 1
        if best is None or auc > best[0]:
            best = (auc, p)
    for l2 in L2_EXTRA:
        p = dict(best[1], l2_regularization=l2)
        _, auc, _ = fit_es("clf", p, X, y, w, Y, n_in, gap, refit=False)
        tried += 1
        if auc > best[0]:
            best = (auc, p)
    return best[1], tried


# {
#   "責務": {"run_fold": "1つの検証期間について、指定した手法の予測スコアを作る"},
#   "処理": ["学習データを時間順に前80%/後20%に分ける", "調整(年1回)は内側だけで行い、検証期間は触らない", "手法ごとに学習し、検証期間のスコアを返す"],
#   "引数": {"Xtr/Ytr/Ztr": "学習データ(時間順)", "Xte": "検証の特徴", "cost": "費用(対数リターン)", "methods": "手法名の一覧", "cache": "調整結果の持ち越し辞書", "retune": "今回調整し直すか", "h": "先の幅", "stats": "試した数の集計辞書"},
#   "戻り値": {"out": "手法名→スコアの辞書"},
#   "副作用": {"cache": "調整結果を更新", "stats": "試した設定の数を加算"}
# }
def run_fold(Xtr, Ytr, Ztr, Xte, cost, methods, cache, retune, h, stats):
    n = len(Ytr)
    n_in = int(n * 0.8)
    # 先の幅の重なりを避ける隙間の行数(STEP本おきの行なので h/STEP の2倍)
    gap = int(2 * h / STEP) + 1
    out = {}
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-9
    Xs = (Xtr - mu) / sd
    Xts = (Xte - mu) / sd
    yb = (Ytr > 0).astype(int)
    need_cfg = any(
        m in methods for m in ("gbm_tuned", "gbm_avg5", "reg_sq", "reg_abs", "clf_w", "tri")
    )
    if need_cfg and (retune or "cfg" not in cache):
        cache["cfg"], t = tune_gbm(Xtr, Ytr, n_in, gap)
        stats["gbm_grid"] = stats.get("gbm_grid", 0) + t
    cfg = cache.get("cfg")
    if "logit" in methods:
        out["logit"] = (
            LogisticRegression(C=0.05, max_iter=300).fit(Xs, yb).predict_proba(Xts)[:, 1] - 0.5
        )
    for nm, p in GBM_FIXED.items():
        if nm in methods:
            m = HistGradientBoostingClassifier(**p, l2_regularization=10.0, random_state=0).fit(
                Xtr, yb
            )
            out[nm] = m.predict_proba(Xte)[:, 1] - 0.5
    if "gbm_tuned" in methods or "gbm_avg5" in methods:
        y, w = _targets("clf", Ytr, Ztr, cost)
        ms, auc, best = fit_es("clf", cfg, Xtr, y, w, Ytr, n_in, gap, seeds=[0])
        out["gbm_tuned"] = _score("clf", ms[0], Xte)
        if "gbm_avg5" in methods:
            msb, _, _ = fit_es(
                "clf", dict(cfg), Xtr, y, w, Ytr, n_in, gap, seeds=list(range(5)), bag=True
            )
            out["gbm_avg5"] = np.mean([_score("clf", m, Xte) for m in msb], axis=0)
    for kind in ("reg_sq", "reg_abs", "clf_w", "tri"):
        if kind in methods:
            y, w = _targets(kind, Ytr, Ztr, cost)
            ms, _, _ = fit_es(kind, cfg, Xtr, y, w, Ytr, n_in, gap, seeds=[0])
            out[kind] = _score(kind, ms[0], Xte)
    if "ridge" in methods:
        if retune or "ridge" not in cache:
            best = None
            for a in (1, 10, 100, 1e3, 1e4, 1e5):
                m = Ridge(alpha=a).fit(Xs[: n_in - gap], Ztr[: n_in - gap])
                auc = roc_auc_score((Ytr[n_in:] > 0).astype(int), m.predict(Xs[n_in:]))
                stats["ridge"] = stats.get("ridge", 0) + 1
                if best is None or auc > best[0]:
                    best = (auc, a)
            cache["ridge"] = best[1]
        out["ridge"] = Ridge(alpha=cache["ridge"]).fit(Xs, Ztr).predict(Xts)
    for nm, Cls in (("rf", RandomForestClassifier), ("et", ExtraTreesClassifier)):
        if nm in methods:
            if retune or nm not in cache:
                best = None
                for leaf in (100, 400, 1500):
                    m = Cls(
                        n_estimators=60,
                        min_samples_leaf=leaf,
                        max_features=0.33,
                        n_jobs=NJOBS,
                        random_state=0,
                    ).fit(Xtr[: n_in - gap], yb[: n_in - gap])
                    auc = roc_auc_score(yb[n_in:], m.predict_proba(Xtr[n_in:])[:, 1])
                    stats[nm] = stats.get(nm, 0) + 1
                    if best is None or auc > best[0]:
                        best = (auc, leaf)
                cache[nm] = best[1]
            m = Cls(
                n_estimators=150,
                min_samples_leaf=cache[nm],
                max_features=0.33,
                n_jobs=NJOBS,
                random_state=0,
            ).fit(Xtr, yb)
            out[nm] = m.predict_proba(Xte)[:, 1] - 0.5
    return out


# {
#   "責務": {"walk_forward": "四半期(または fold_q 四半期)ごとの歩進で、手法ごとの検証スコアを集める"},
#   "処理": ["最初の約1.5年は学習だけ", "学習=検証期間より前(先の幅の2倍の隙間を空ける)", "学習が cap 行を超えたら等間隔に間引く", "retune_every 回に1回、内側で調整し直す"],
#   "引数": {"X,Y,T,S,Z": "stack の出力", "h": "先の幅", "cost_bp": "費用(bp)", "methods": "手法名の一覧", "cap": "学習の最大行数(0で無制限)", "fold_q": "1回の検証が含む四半期数", "retune_every": "調整し直す間隔(検証の回数)", "shuffle": "True なら銘柄ごとにラベルを5000行ずらす対照", "q_skip": "学習だけの四半期数", "log": "進捗を出す関数"},
#   "戻り値": ["スコアの辞書(検証外はnan)", "Y(ずらした場合はずらした後)", "試した数の集計"],
#   "副作用": {"log": "進捗を出力"}
# }
def walk_forward(
    X,
    Y,
    T,
    S,
    Z,
    h,
    cost_bp,
    methods,
    cap=0,
    fold_q=1,
    retune_every=4,
    shuffle=False,
    q_skip=6,
    log=print,
):
    Y = Y.copy()
    Z = Z.copy()
    if shuffle:
        for ss in set(S):
            mm = S == ss
            Y[mm] = np.roll(Y[mm], 5000)
            Z[mm] = np.roll(Z[mm], 5000)
    q = T // (86400000 * 91)
    qs = np.unique(q)
    q0 = qs[0]
    P = {m: np.full(len(Y), np.nan) for m in methods}
    cache = {}
    stats = {}
    fi = 0
    cost = cost_bp * 1e-4
    folds = [qs[i : i + fold_q] for i in range(0, len(qs), fold_q)]
    for fq in folds:
        if fq[0] < q0 + q_skip:
            continue
        te = np.isin(q, fq)
        tr = T < T[te].min() - h * BAR_MS * 2
        if tr.sum() < 5000 or te.sum() < 200:
            continue
        itr = np.where(tr)[0]
        if cap and len(itr) > cap:
            itr = itr[np.linspace(0, len(itr) - 1, cap).astype(int)]
        sc = run_fold(
            X[itr], Y[itr], Z[itr], X[te], cost, methods, cache, fi % retune_every == 0, h, stats
        )
        for m, v in sc.items():
            P[m][te] = v
        fi += 1
        log(f"  fold {fi} q={fq[0]} train={len(itr)} test={te.sum()}")
    return P, Y, stats


# {
#   "責務": {"day_boot": "日ごとのブートストラップで、費用後の平均の標準誤差と95%区間を出す"},
#   "引数": {"net": "費用後のbp", "t": "時刻ms", "nb": "反復回数", "seed": "乱数"},
#   "戻り値": ["平均", "ブートストラップの標準誤差", "区間の下限(2.5%)", "区間の上限(97.5%)"]
# }
def day_boot(net, t, nb=1000, seed=0):
    rng = np.random.default_rng(seed)
    day = (t + 9 * 3600000) // 86400000
    ud, inv = np.unique(day, return_inverse=True)
    sums = np.bincount(inv, net)
    cnt = np.bincount(inv).astype(float)
    k = rng.integers(0, len(ud), (nb, len(ud)))
    bs = sums[k].sum(1) / cnt[k].sum(1)
    return net.mean(), bs.std(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


# {
#   "責務": {"evaluate_scores": "スコア(符号=向き、大きさ=自信)を、AUC・正解率・自信別の正解率・費用後の損益・補正した下限・年別・較正で評価する(研究用の基準の評価の関数)"},
#   "処理": ["検証行(スコアが有限)を取り出す", "AUC=スコアと上がる/下がる", "自信=|スコア|の上位 share の行で、向き=スコアの符号の損益を測る", "日ごとのブートストラップの標準誤差から、試した数 n_tried で補正した片側の下限(mean - z*se, z=norm.ppf(1-0.05/n_tried))を出す", "年別の費用後と、確率型なら較正の傾きを出す"],
#   "引数": {"score": "スコア(nanは検証外)", "Y": "先のリターン", "T": "時刻ms", "cost_bp": "費用(bp)", "n_tried": "試した数(補正に使う)", "shares": "自信の上位の割合", "prob": "True ならスコアは確率-0.5(較正の傾きを出す)"},
#   "戻り値": {"res": "auc, acc_all, n, 割合ごとの {n, acc, net, t, lo, hi, lo_corr}, years(上位10%の年別), cal_slope"},
#   "補足": ["費用は往復(銘柄に依らず一定のbp)", "日は日本時間", "t は費用後の平均/日ごとのブートストラップの標準誤差"]
# }
def evaluate_scores(score, Y, T, cost_bp, n_tried=1, shares=(0.05, 0.10), prob=False):
    ok = np.isfinite(score)
    p = score[ok]
    y = Y[ok]
    t = T[ok]
    yb = (y > 0).astype(int)
    res = {
        "n": int(ok.sum()),
        "auc": roc_auc_score(yb, p),
        "acc_all": float(((p > 0) == (yb == 1)).mean()),
    }
    conf = np.abs(p)
    z = norm.ppf(1 - 0.05 / max(n_tried, 1))
    for sh in shares:
        m = conf >= np.quantile(conf, 1 - sh)
        g = y[m] * np.sign(p[m]) * 1e4
        net = g - cost_bp
        mean, se, lo, hi = day_boot(net, t[m])
        # 日の勝率(取引のあった日のうち、その日の費用後の合計が正の日の割合。日の境界は日本時間0時)
        dd = (t[m] + 9 * 3600000) // 86400000
        _, di = np.unique(dd, return_inverse=True)
        dsum = np.bincount(di, net)
        res[sh] = dict(
            n=int(m.sum()),
            acc=float((g > 0).mean()),
            gross=float(g.mean()),
            net=float(mean),
            t=float(mean / se) if se > 0 else np.nan,
            lo=float(lo),
            hi=float(hi),
            lo_corr=float(mean - z * se),
            daywin=float((dsum > 0).mean()),
            ndays=int(len(dsum)),
        )
        if sh == 0.10:
            yr = (t[m] // (86400000 * 365.25) + 1970).astype(int)
            res["years"] = {
                int(a): (float(net[yr == a].mean()), int((yr == a).sum())) for a in sorted(set(yr))
            }
    if prob:
        lg = np.log((p + 0.5) / (0.5 - p + 1e-12) + 1e-12)
        lg = np.clip(lg, -5, 5)
        res["cal_slope"] = float(
            LogisticRegression(C=1e6, max_iter=200).fit(lg[:, None], yb).coef_[0, 0]
        )
    return res


ADOPTED = {
    "methods": ["logit", "gbm0"],
    "avg": "base_avg",
    "groups": (),
    "理由": "試した20手法のどれも、gbm0(深さ3・葉800・lr0.05・150反復・L2=10)を、補正後の下限で有意に上回らない。線形(logit)とGBMの2つの平均を並べ、新しい案は両方を超えることを求める",
}


# {
#   "責務": {"adopted_baseline": "採用した基準(logit + gbm0 + 2つの標準化スコアの平均)の歩進の予測と評価を返す。新しい手法・特徴の比較の対照に使う"},
#   "処理": ["特徴を作り(既定は基本特徴のみ)", "四半期(fold_q 四半期)ごとの歩進で logit と gbm0 のスコアを作る", "標準化スコアの平均 base_avg を足す", "evaluate_scores で評価する"],
#   "引数": {"kind": "cr か fx", "h": "先の幅(5分の本数)", "cap": "学習の最大行数(0で無制限。為替は30000以上を推奨)", "fold_q": "1回の検証の四半期数", "n_tried": "試した数(補正用。新しい案を比べる時は、その数を足す)", "shuffle": "ラベルずらしの対照", "log": "進捗を出す関数"},
#   "戻り値": {"out": "P(手法名→スコア), Y, T, S, res(手法名→evaluate_scores の結果)"},
#   "副作用": {"log": "進捗を出力(重い学習。同時に1件だけ実行する)"},
#   "補足": ["費用は暗号2bp、為替1bp(COST_BP)", "暗号の行は、直前の1日に取引のない5分がない行(基本特徴の欠けで自然に効く)"]
# }
def adopted_baseline(kind, h=12, cap=0, fold_q=1, n_tried=1, shuffle=False, log=print):
    data = build(kind, hs=(h,), groups=ADOPTED["groups"])
    rows = [r for r in data if r[1] == h]
    base_cols = [c for c in rows[0][2].columns if not re.match(EXT_RE, c)]
    X, Y, T, S, Z, names = stack(rows, h, base_cols)
    P, Yu, stats = walk_forward(
        X,
        Y,
        T,
        S,
        Z,
        h,
        COST_BP[kind],
        ADOPTED["methods"],
        cap=cap,
        fold_q=fold_q,
        shuffle=shuffle,
        log=log,
    )
    P[ADOPTED["avg"]] = ensemble_scores(P, ADOPTED["methods"])
    res = {
        m: evaluate_scores(v, Yu, T, COST_BP[kind], n_tried, prob=m in ("logit", "gbm0"))
        for m, v in P.items()
    }
    return {"P": P, "Y": Yu, "T": T, "S": S, "res": res}


# {
#   "責務": {"standardize_scores": "手法ごとのスコアを、検証行の標準偏差で割って平均しやすい尺度にそろえる(ラベルは使わない)"},
#   "引数": {"P": "手法名→スコア(nanは検証外)", "names": "平均する手法名"},
#   "戻り値": {"avg": "平均のスコア(検証外はnan)"}
# }
def ensemble_scores(P, names):
    cols = []
    for nm in names:
        s = P[nm]
        ok = np.isfinite(s)
        c = np.full(len(s), np.nan)
        c[ok] = s[ok] / (s[ok].std() + 1e-12)
        cols.append(c)
    return np.mean(cols, axis=0)
