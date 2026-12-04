# 勾配ブースティング以外の手法の見直し: 歩進(四半期ごとの再学習)で手法ごとのスコアを作り、正解率・自信別・較正・日の勝率を測る
# 例: OMP_NUM_THREADS=2 python scripts/research/method_review.py run cr --h 12 --fs base --methods reversal,logit,ridge
#     python scripts/research/method_review.py report cr --h 12 --tag base
# 取引の定義: 予測の次の5分足(1本遅れ)で入り、h本後に出る。往復の費用は暗号資産2bp、為替1bp
# 重い学習は同時に1件だけ動かすこと(CLAUDE.md)
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402

from fx_trader.predict import extra_features as XF  # noqa: E402

OUT = os.environ.get("MR_OUT", B.GRID_DIR)
BAR = B.BAR_MS
STEP = B.STEP
COST = B.COST_BP
EXT_GROUPS = ["dist", "sgnvol", "accel", "xsec", "how"]
NEW_COLS = ["fd", "rratio", "rskew", "vov", "xrank12", "xrank72"]


# {
#   "責務": {"add_new": "特徴の表に、extra_featuresの新しい特徴(分数階差分・値幅の比・歪度・揺れ・銘柄間の順位)を足す"},
#   "引数": {"rows": "B.buildの出力", "kind": "cr/fx"},
#   "戻り値": {"rows": "特徴の表を置き換えた出力"},
#   "補足": ["値幅の比は高値安値のある暗号資産のみ。為替は0で埋める(後でfillnaされる)"]
# }
def add_new(rows):
    by = {}
    for s, h, Fs, ts, fw, sig in rows:
        if s in by:
            continue
        d = B.load_grid(s)
        lc = np.log(d["close"])
        E = pd.DataFrame(
            {"fd": XF.fracdiff(lc), "rskew": XF.return_skew(lc), "vov": XF.vol_of_vol(lc)}
        )
        if "high" in d:
            E["rratio"] = XF.range_ratio(d["high"], d["low"])
        by[s] = (E, ts, Fs)
    z12 = pd.DataFrame({s: pd.Series(v[2]["z12"].values, index=v[1]) for s, v in by.items()})
    z72 = pd.DataFrame({s: pd.Series(v[2]["z72"].values, index=v[1]) for s, v in by.items()})
    r12, r72 = XF.cross_rank(z12), XF.cross_rank(z72)
    new = {}
    for s, (E, ts, Fs) in by.items():
        E = E.copy()
        E["xrank12"] = r12[s].reindex(ts).values
        E["xrank72"] = r72[s].reindex(ts).values
        new[s] = pd.concat([Fs.reset_index(drop=True), E.reset_index(drop=True)], axis=1)
    return [(s, h, new[s], ts, fw, sig) for s, h, Fs, ts, fw, sig in rows]


# {
#   "責務": {"stack1": "1本遅れの取引の結果(Y)と、変動で割った目標(Z)を持つ行を重ねる。複数の先の幅を同じ行で持つ"},
#   "引数": {"rows": "buildの出力(1つの先の幅の分)", "h": "先の幅", "base_cols": "行の条件に使う列"},
#   "戻り値": ["X", "Y(1本遅れのh本先の対数リターン)", "T", "S", "Z", "列名"]
# }
def stack1(rows, h, base_cols):
    X, Y, T, S, Z, Y0, SG = [], [], [], [], [], [], []
    names = list(rows[0][2].columns)
    for s, hh, Fs, ts, fw, sig in rows:
        idx = np.arange(300, len(fw) - h - 2, STEP)
        ok = (
            Fs.iloc[idx][base_cols].notna().all(axis=1).values
            & np.isfinite(fw[idx + 1])
            & np.isfinite(sig[idx])
            & (sig[idx] > 0)
        )
        idx = idx[ok]
        X.append(Fs.iloc[idx].fillna(0.0).values)
        y = fw[idx + 1]
        Y.append(y)
        Y0.append(fw[idx])
        SG.append(sig[idx])
        T.append(ts[idx])
        S += [s] * len(idx)
        Z.append(np.clip(y / (sig[idx] * np.sqrt(h)), -5, 5))
    return (
        np.vstack(X),
        np.concatenate(Y),
        np.concatenate(T),
        np.array(S),
        np.concatenate(Z),
        names,
        np.concatenate(Y0),
        np.concatenate(SG),
    )


# {
#   "責務": {"prepare": "特徴の組(base/ext/new/ext+new)を作り、先の幅hの行を返す"},
#   "引数": {"kind": "cr/fx", "h": "先の幅(5分の本数)", "fs": "特徴の組"},
#   "戻り値": ["X,Y,T,S,Z,names"]
# }
def prepare(kind, h, fs):
    groups = EXT_GROUPS if "ext" in fs else ()
    data = B.build(kind, hs=(h,), groups=groups)
    rows = [r for r in data if r[1] == h]
    if "new" in fs:
        rows = add_new(rows)
    base_cols = [
        c
        for c in rows[0][2].columns
        if not c.startswith(B.EXT_RE[:0])
        and not __import__("re").match(B.EXT_RE, c)
        and c not in NEW_COLS
    ]
    X, Y, T, S, Z, names, Y0, SG = stack1(rows, h, base_cols)
    LAST_SG[0] = SG
    if "vol" in fs:
        # 1本あたりの変動の水準(対数)。値幅の期待値(費用との比)に効く
        X = np.hstack([X, np.log(SG * 1e4)[:, None]])
        names = names + ["lsig"]
    if "mac" in fs:
        M, mn = mac_feats(T, S, kind)
        X = np.hstack([X, M])
        names = names + mn
    return X, Y, T, S, Z, names, Y0


DAY = 86_400_000
_MAC_SERIES = {
    "vix": "^VIX",
    "spx": "^GSPC",
    "ixic": "^IXIC",
    "n225": "^N225",
    "dxy": "DX-Y.NYB",
    "tnx": "^TNX",
    "gold": "GC=F",
    "oil": "CL=F",
}
_COT_BASE = {
    "EUR_JPY": "099741",
    "GBP_JPY": "096742",
    "AUD_JPY": "232741",
    "CAD_JPY": "090741",
    "NZD_JPY": "112741",
    "USD_JPY": "098662",
}
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# {
#   "責務": {"_daily_table": "日足の系列を(確定の時刻, 値の列)の表にする。確定は日の開始から2日後(保守的)"},
#   "引数": {"name": "特徴名の接頭", "t": "日の開始ms", "close": "終値", "kinds": "作る列の種類(1d,5d,z20,d1)"},
#   "戻り値": {"avail": "使える時刻ms", "cols": "列名→値"}
# }
def _daily_table(name, t, close, kinds):
    c = pd.Series(close, dtype=float)
    cols = {}
    for k in kinds:
        if k == "1d":
            cols[f"{name}_1d"] = np.log(c / c.shift(1))
        if k == "5d":
            cols[f"{name}_5d"] = np.log(c / c.shift(5))
        if k == "z20":
            cols[f"{name}_z20"] = (c - c.rolling(20).mean()) / (c.rolling(20).std() + 1e-12)
        if k == "d1":
            cols[f"{name}_d1"] = c.diff()
    return t + 2 * DAY, {a: b.values for a, b in cols.items()}


# {
#   "責務": {"mac_feats": "マクロ(株価指数・VIX・ドル・金利・金・原油)、COT(為替の建玉の偏り)、暗号資産の恐怖指数を、行の時刻で引いた特徴にする"},
#   "引数": {"T": "行の時刻ms", "S": "銘柄", "kind": "cr/fx"},
#   "戻り値": ["特徴の行列", "列名"],
#   "補足": ["確定の2日後から使う(COTは公表の遅れを見て日付+5日後)。行の時刻より後の値は引かない"]
# }
def mac_feats(T, S, kind):
    import sqlite3

    cx = sqlite3.connect(f"file:{ROOT}/data/yahoo_aux.sqlite3?mode=ro", uri=True)
    tables = []
    for nm, sym in _MAC_SERIES.items():
        r = cx.execute(
            "select start_ms, close from bars where source='yahoo_1d' and symbol=? order by start_ms",
            (sym,),
        ).fetchall()
        a = np.array([(x, float(y)) for x, y in r])
        kinds = ("1d", "z20") if nm == "vix" else ("d1", "z20") if nm == "tnx" else ("1d", "5d")
        tables.append(_daily_table(nm, a[:, 0].astype(np.int64), a[:, 1], kinds))
    ex = sqlite3.connect(f"file:{ROOT}/data/external.sqlite3?mode=ro", uri=True)
    cols, names = [], []

    def lookup(avail, vals, T_):
        i = np.searchsorted(avail, T_, side="right") - 1
        out = np.where(i >= 0, vals[np.maximum(i, 0)], np.nan)
        return out

    for avail, d in tables:
        for k, v in d.items():
            cols.append(lookup(avail, v, T))
            names.append(k)
    if kind == "cr":
        r = ex.execute(
            "select date, value from series where series_id='crypto_fng' order by date"
        ).fetchall()
        t = np.array([np.datetime64(d, "ms").astype(np.int64) for d, _ in r])
        v = np.array([x for _, x in r]) / 100.0
        cols.append(lookup(t + 2 * DAY, v, T))
        names.append("fng")
        cols.append(lookup(t + 2 * DAY, np.r_[np.full(7, np.nan), v[7:] - v[:-7]], T))
        names.append("fng_d7")
    else:

        def cot_net(code):
            r = ex.execute(
                "select date, lev_long, lev_short, oi from cot where code=? order by date", (code,)
            ).fetchall()
            t = np.array([np.datetime64(d, "ms").astype(np.int64) for d, *_ in r])
            net = pd.Series([(a - b) / o for _, a, b, o in r])
            z = ((net - net.rolling(52).mean()) / (net.rolling(52).std() + 1e-12)).values
            return t + 5 * DAY, z

        ja, jz = cot_net("097741")
        cols.append(lookup(ja, jz, T))
        names.append("cot_jpy")
        rel = np.full(len(T), np.nan)
        for sname in set(S):
            ba, bz = cot_net(_COT_BASE[sname])
            m = S == sname
            rel[m] = lookup(ba, bz, T[m]) - lookup(ja, jz, T[m])
        cols.append(rel)
        names.append("cot_rel")
    M = np.column_stack(cols)
    return np.nan_to_num(M, nan=0.0), names


# 実行中の銘柄種別の費用(bp)。mainが設定する
COST_NOW = [2.0]
# 直近のprepareの、行ごとの1本の変動(帯・高ボラ選別の分析用)
LAST_SG = [None]


# {
#   "責務": {"Ctx": "1つの検証期間で、各手法に渡す学習・検証のデータと標準化済みの特徴"},
#   "フィールド": {"Xs": "標準化(±6で切る)した学習の特徴", "Xts": "標準化した検証の特徴", "Ztr": "変動で割った目標", "yb": "上がったか", "n_in": "内側の前80%の行数", "gap": "内側の隙間"}
# }
class Ctx:
    # 1つの検証期間で、各手法に渡す学習・検証のデータ
    def __init__(self, Xtr, Ytr, Ztr, Xte, names, h, n_in, gap):
        self.Xtr, self.Ytr, self.Ztr, self.Xte, self.names = Xtr, Ytr, Ztr, Xte, names
        self.h, self.n_in, self.gap = h, n_in, gap
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        self.mu, self.sd = mu, sd
        self.Xs = np.clip((Xtr - mu) / sd, -6, 6)
        self.Xts = np.clip((Xte - mu) / sd, -6, 6)
        self.yb = (Ytr > 0).astype(int)
        self.cache = {}
        self.cost = None

    def col(self, X, name):
        return X[:, self.names.index(name)]


# {
#   "責務": {"_logit_fit": "ロジスティック回帰(強い縮め)で上がる確率を学ぶ"},
#   "引数": {"Xs": "標準化した特徴", "yb": "上がったか(1/0)", "C": "縮めの逆数"},
#   "戻り値": {"value": "学習済みの模型"}
# }
def _logit_fit(Xs, yb, C=0.05):
    return LogisticRegression(C=C, max_iter=300).fit(Xs, yb)


# 手法の関数: Ctx -> (検証のスコア, 確率型か)。確率型は 上がる確率-0.5
# {
#   "責務": {"m_reversal": "学習なしの反転の指標(z3・z12・dev288の平均に-1)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "スコア(符号が向き)"}
# }
def m_reversal(c):
    cols = [n for n in ("z3", "z12", "dev288") if n in c.names]
    v = np.mean([c.col(c.Xts, n) for n in cols], axis=0)
    return -v


# {
#   "責務": {"m_logit": "ロジット(基準)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "上がる確率-0.5"}
# }
def _full_logit(c):
    # 全学習データのロジット(同じ検証期間の中で使い回す)
    if "full" not in c.cache:
        c.cache["full"] = _logit_fit(c.Xs, c.yb).predict_proba(c.Xts)[:, 1] - 0.5
    return c.cache["full"]


def m_logit(c):
    return _full_logit(c)


# {
#   "責務": {"m_ridge": "Ridge(基準。縮めは行数に比例させた固定値=本番diagnoseのridgeと同じ式)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "予測(変動で割った先のリターン)"}
# }
def m_ridge(c):
    return Ridge(alpha=0.03 * len(c.Ztr)).fit(c.Xs, c.Ztr).predict(c.Xts)


# {
#   "責務": {"m_ridge_t": "Ridge(縮めの強さを内側の後ろ20%のAUCで選ぶ)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "予測"}
# }
def m_ridge_t(c):
    # 内側の後ろ20%のAUCで、縮めの強さを選ぶ(行数に比例させた固定値より弱い縮めが選ばれるかを見る)
    a = max(c.n_in - c.gap, 100)
    best = None
    for al in (10, 100, 1000, 10000, 100000):
        auc = roc_auc_score(
            c.yb[c.n_in :], Ridge(alpha=al).fit(c.Xs[:a], c.Ztr[:a]).predict(c.Xs[c.n_in :])
        )
        if best is None or auc > best[0]:
            best = (auc, al)
    return Ridge(alpha=best[1]).fit(c.Xs, c.Ztr).predict(c.Xts)


# {
#   "責務": {"m_ridge_y": "Ridge(目標を変動で割らず、生のリターンの標準偏差で割って切る。ラベルの比較)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "予測"}
# }
def m_ridge_y(c):
    y = c.Ytr / (c.Ytr.std() + 1e-12)
    return Ridge(alpha=0.03 * len(y)).fit(c.Xs, np.clip(y, -4, 4)).predict(c.Xts)


# {
#   "責務": {"m_enet": "ElasticNet(L1とL2の混合。特徴の選択)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "予測"}
# }
def m_enet(c):
    return ElasticNet(alpha=0.004, l1_ratio=0.3, max_iter=2000).fit(c.Xs, c.Ztr).predict(c.Xts)


# {
#   "責務": {"m_logit_qt": "分位変換(正規分布へ)した特徴のロジット(ランク特徴)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "上がる確率-0.5"}
# }
def m_logit_qt(c):
    qt = QuantileTransformer(
        n_quantiles=200, output_distribution="normal", subsample=60000, random_state=0
    ).fit(c.Xtr)
    a, b = np.clip(qt.transform(c.Xtr), -4, 4), np.clip(qt.transform(c.Xte), -4, 4)
    return _logit_fit(a, c.yb).predict_proba(b)[:, 1] - 0.5


# {
#   "責務": {"_inner": "内側の分割: 前80%でロジットを学び、後ろ20%の予測と結果を返す"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "模型・後ろの予測確率・後ろの結果"}
# }
def _inner(c):
    if "inner" not in c.cache:
        a = max(c.n_in - c.gap, 100)
        m = _logit_fit(c.Xs[:a], c.yb[:a])
        c.cache["inner"] = (m, m.predict_proba(c.Xs[c.n_in :])[:, 1], c.yb[c.n_in :])
    return c.cache["inner"]


# {
#   "責務": {"m_logit_platt": "ロジットをPlattで較正(後ろ20%で較正)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "較正した上がる確率-0.5"}
# }
def m_logit_platt(c):
    m, ph, yh = _inner(c)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    cal = LogisticRegression(C=1e6, max_iter=200).fit(lg(ph), yh)
    return cal.predict_proba(lg(m.predict_proba(c.Xts)[:, 1]))[:, 1] - 0.5


# {
#   "責務": {"m_logit_iso": "ロジットをisotonicで較正(後ろ20%で較正)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "較正した上がる確率-0.5"}
# }
def m_logit_iso(c):
    m, ph, yh = _inner(c)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(ph, yh)
    return iso.predict(m.predict_proba(c.Xts)[:, 1]) - 0.5


# {
#   "責務": {"m_et": "ExtraTrees(確率)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "上がる確率-0.5"}
# }
def m_et(c):
    m = ExtraTreesClassifier(
        n_estimators=100, min_samples_leaf=400, max_features=0.33, n_jobs=2, random_state=0
    )
    return m.fit(c.Xtr, c.yb).predict_proba(c.Xte)[:, 1] - 0.5


# {
#   "責務": {"m_knn": "類似場面のk近傍(複数時間幅の動きの形が近い300件の変動調整後リターンの平均)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "予測"}
# }
def m_knn(c):
    cols = [
        c.names.index(n) for n in ("z1", "z3", "z6", "z12", "z36", "z72", "z288") if n in c.names
    ]
    m = KNeighborsRegressor(n_neighbors=300, n_jobs=2).fit(c.Xs[:, cols], c.Ztr)
    return m.predict(c.Xts[:, cols])


# {
#   "責務": {"_aux": "メタラベルの二段目の補助入力"},
#   "引数": {"c": "Ctx", "X": "標準化した特徴", "s": "一段目のスコア"},
#   "戻り値": {"value": "二段目の入力"}
# }
def _aux(c, X, s):
    # メタラベルの二段目の入力: 一段目のスコアの大きさ、変動の水準・変化、時刻
    cols = [
        X[:, c.names.index(n)] for n in ("rv12_288", "rv72_288", "h_sin", "h_cos") if n in c.names
    ]
    return np.column_stack([np.abs(s), *cols])


# {
#   "責務": {"m_meta": "メタラベリング(一段目=ロジット、二段目=向きが当たる確率)"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "符号=一段目の向き、大きさ=当たる確率"}
# }
def m_meta(c):
    # 一段目=ロジット。後ろ20%で「一段目の向きが当たったか」を二段目で学ぶ。最終の自信=二段目の当たる確率
    _, ph, _ = _inner(c)
    sh = ph - 0.5
    right = ((sh > 0) == (c.yb[c.n_in :] == 1)).astype(int)
    A = _aux(c, c.Xs[c.n_in :], sh)
    mu, sd = A.mean(0), A.std(0) + 1e-9
    m2 = LogisticRegression(C=0.1, max_iter=300).fit((A - mu) / sd, right)
    st = _full_logit(c)
    pc = m2.predict_proba((_aux(c, c.Xts, st) - mu) / sd)[:, 1]
    return np.sign(st) * pc


# {
#   "責務": {"m_ens_lin": "線形3手法(ロジット・Ridge・ElasticNet)の標準化平均"},
#   "引数": {"c": "Ctx"},
#   "戻り値": {"value": "スコア"}
# }
def m_ens_lin(c):
    parts = [_full_logit(c), m_ridge(c), m_enet(c)]
    return np.mean([p / (p.std() + 1e-12) for p in parts], axis=0)


def m_ridge_sign(c):
    # 目標を向き(+1/-1)にしたRidge。裾の大きい動きに引かれない(線形確率モデル)
    return Ridge(alpha=1000.0).fit(c.Xs, np.where(c.Ytr > 0, 1.0, -1.0)).predict(c.Xts)


def m_ridge_rank(c):
    # 目標を順位の正規スコアにしたRidge(ランクのラベル)
    r = (pd.Series(c.Ztr).rank().values - 0.5) / len(c.Ztr)
    return Ridge(alpha=1000.0).fit(c.Xs, norm.ppf(r)).predict(c.Xts)


def m_ridge_w(c):
    # 目標を±1で切ったRidge(外れ値の抑え)
    return Ridge(alpha=1000.0).fit(c.Xs, np.clip(c.Ztr, -1, 1)).predict(c.Xts)


def _qt_data(c):
    if "qt" not in c.cache:
        qt = QuantileTransformer(
            n_quantiles=200, output_distribution="normal", subsample=60000, random_state=0
        ).fit(c.Xtr)
        c.cache["qt"] = (np.clip(qt.transform(c.Xtr), -4, 4), np.clip(qt.transform(c.Xte), -4, 4))
    return c.cache["qt"]


def m_ridge_sign_qt(c):
    a, b = _qt_data(c)
    return Ridge(alpha=1000.0).fit(a, np.where(c.Ytr > 0, 1.0, -1.0)).predict(b)


def m_logit_qt_c(c):
    a, b = _qt_data(c)
    return LogisticRegression(C=0.5, max_iter=300).fit(a, c.yb).predict_proba(b)[:, 1] - 0.5


def m_logit_qt_platt(c):
    a, b = _qt_data(c)
    n_in, gap = c.n_in, c.gap
    h = max(n_in - gap, 100)
    m = LogisticRegression(C=0.05, max_iter=300).fit(a[:h], c.yb[:h])
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    cal = LogisticRegression(C=1e6, max_iter=200).fit(
        lg(m.predict_proba(a[n_in:])[:, 1]), c.yb[n_in:]
    )
    full = LogisticRegression(C=0.05, max_iter=300).fit(a, c.yb)
    return cal.predict_proba(lg(full.predict_proba(b)[:, 1]))[:, 1] - 0.5


def m_ev(c):
    # 期待値で順位をつける: (2p-1) × 予想される値幅(bp)。値幅は log(|先のリターン|bp+1) のRidge
    a, b = _qt_data(c)
    p = LogisticRegression(C=0.05, max_iter=300).fit(a, c.yb).predict_proba(b)[:, 1]
    mag = Ridge(alpha=1000.0).fit(c.Xs, np.log(np.abs(c.Ytr) * 1e4 + 1.0)).predict(c.Xts)
    return (2 * p - 1) * np.exp(mag)


def m_ev_net(c):
    # 期待値から費用を引いた値の符号つきの大きさ。費用を超えない行は0(建てない)
    cost = COST_NOW[0]
    v = m_ev(c)
    return np.sign(v) * np.maximum(np.abs(v) - cost, 0.0)


def m_ev_et(c):
    # 期待値の順位: ExtraTreesの上がる確率 × 予想される値幅(Ridge)。向きの模型だけを木の組に替える
    m = ExtraTreesClassifier(
        n_estimators=100, min_samples_leaf=400, max_features=0.33, n_jobs=2, random_state=0
    )
    p = m.fit(c.Xtr, c.yb).predict_proba(c.Xte)[:, 1]
    mag = Ridge(alpha=0.03 * len(c.Ytr)).fit(c.Xs, np.log(np.abs(c.Ytr) * 1e4 + 1.0)).predict(c.Xts)
    return (2 * p - 1) * np.exp(mag)


METHODS = {
    "reversal": (m_reversal, False),
    "logit": (m_logit, True),
    "ridge": (m_ridge, False),
    "ridge_y": (m_ridge_y, False),
    "ridge_t": (m_ridge_t, False),
    "enet": (m_enet, False),
    "logit_qt": (m_logit_qt, True),
    "logit_platt": (m_logit_platt, True),
    "logit_iso": (m_logit_iso, True),
    "et": (m_et, True),
    "knn": (m_knn, False),
    "meta": (m_meta, False),
    "ens_lin": (m_ens_lin, False),
    "ridge_sign": (m_ridge_sign, False),
    "ridge_rank": (m_ridge_rank, False),
    "ridge_w": (m_ridge_w, False),
    "ridge_sign_qt": (m_ridge_sign_qt, False),
    "logit_qt_c": (m_logit_qt_c, True),
    "ev": (m_ev, False),
    "ev_et": (m_ev_et, False),
    "ev_net": (m_ev_net, False),
    "logit_qt_platt": (m_logit_qt_platt, True),
}


# {
#   "責務": {"walk": "四半期ごとの歩進で手法ごとのスコアを作る"},
#   "処理": ["四半期ごとに、検証より前(先の幅の2倍の隙間を空ける)だけで学習し、検証のスコアを作る"],
#   "引数": {"X,Y,Z,T": "行", "names": "列名", "h": "先の幅", "methods": "手法名", "cap": "学習の最大行数", "q_skip": "学習だけの四半期数"},
#   "戻り値": {"P": "手法名→スコア(検証外はnan)"}
# }
def walk(X, Y, Z, T, names, h, methods, cap=60000, q_skip=6, qstep=1):
    q = T // (86400000 * 91 * qstep)
    P = {m: np.full(len(Y), np.nan) for m in methods}
    for fq in np.unique(q):
        if fq < q.min() + q_skip // qstep:
            continue
        te = q == fq
        tr = T < T[te].min() - h * BAR * 2
        if tr.sum() < 5000 or te.sum() < 200:
            continue
        itr = np.where(tr)[0]
        if len(itr) > cap:
            itr = itr[np.linspace(0, len(itr) - 1, cap).astype(int)]
        n = len(itr)
        c = Ctx(X[itr], Y[itr], Z[itr], X[te], names, h, int(n * 0.8), int(2 * h / STEP) + 1)
        for m in methods:
            P[m][te] = METHODS[m][0](c)
        print(f"  q={fq} train={n} test={te.sum()}", flush=True)
    return P


# {
#   "責務": {"trailing_trades": "直前days日の自信の分布から閾値を決め(未来を使わない)、自信が上位shareの行を取引にする"},
#   "引数": {"conf": "自信(絶対値)", "T": "時刻ms", "share": "上位の割合", "days": "遡る日数"},
#   "戻り値": {"mask": "取引する行。履歴が足りない日はFalse"}
# }
def trailing_trades(conf, T, share, days=30):
    day = (T + 2 * 3600000) // 86400000
    order = np.argsort(day, kind="stable")
    ds = day[order]
    mask = np.zeros(len(T), dtype=bool)
    for d in np.unique(ds):
        lo = np.searchsorted(ds, d - days)
        hi = np.searchsorted(ds, d)
        if hi - lo < 200:
            continue
        thr = np.quantile(conf[order[lo:hi]], 1 - share)
        a, b = np.searchsorted(ds, d), np.searchsorted(ds, d + 1)
        mask[order[a:b]] = conf[order[a:b]] >= thr
    return mask


# {
#   "責務": {"daily_stats": "取引の損益から、日の勝率(取引のある日)・日シャープ・最悪の日を出す"},
#   "引数": {"pnl": "取引ごとの費用後bp", "T": "時刻ms"},
#   "戻り値": ["日数", "日の勝率", "日シャープ", "最悪の日", "日の損益の配列"]
# }
def daily_stats(pnl, T):
    day = (T + 2 * 3600000) // 86400000
    ud, inv = np.unique(day, return_inverse=True)
    d = np.bincount(inv, pnl)
    if len(d) < 5:
        return len(d), np.nan, np.nan, np.nan, d
    return len(d), float((d > 0).mean()), float(d.mean() / (d.std() + 1e-9)), float(d.min()), d


# {
#   "責務": {"evaluate": "1手法のスコアを、AUC・正解率・自信別の正解率と費用後・較正・日の勝率で評価する"},
#   "引数": {"s": "スコア", "Y": "1本遅れの先の対数リターン", "T": "時刻", "cost": "費用bp", "prob": "確率型か"},
#   "戻り値": {"r": "指標の辞書"}
# }
def evaluate(s, Y, T, cost, prob, Y0=None):
    ok = np.isfinite(s)
    p, y, t = s[ok], Y[ok], T[ok]
    yb = (y > 0).astype(int)
    r = {
        "n": int(ok.sum()),
        "auc": roc_auc_score(yb, p),
        "acc": float(((p > 0) == (yb == 1)).mean()),
    }
    conf = np.abs(p)
    gross_all = np.sign(p) * y * 1e4
    for sh in (0.5, 0.2, 0.1, 0.05, 0.02):
        m = conf >= np.quantile(conf, 1 - sh)
        g = gross_all[m]
        net = g - cost
        mean, se, lo, hi = B.day_boot(net, t[m], nb=300)
        r[sh] = dict(
            acc=float((g > 0).mean()), net=float(mean), t=float(mean / se) if se > 0 else np.nan
        )
    if prob:
        pp = np.clip(p + 0.5, 1e-4, 1 - 1e-4)
        lg = np.log(pp / (1 - pp))[:, None]
        r["slope"] = float(LogisticRegression(C=1e6, max_iter=200).fit(lg, yb).coef_[0, 0])
        bins = np.minimum((pp * 10).astype(int), 9)
        e = [
            abs(pp[bins == k].mean() - yb[bins == k].mean()) * (bins == k).mean()
            for k in range(10)
            if (bins == k).any()
        ]
        r["ece"] = float(np.sum(e))
        hi_c = conf >= np.quantile(conf, 0.9)
        r["pred_top10"] = float((np.abs(p[hi_c]) + 0.5).mean())
        r["act_top10"] = float((gross_all[hi_c] > 0).mean())
    dec = np.minimum((pd.Series(p).rank(pct=True).values * 10).astype(int), 9)
    if Y0 is not None:
        m = conf >= np.quantile(conf, 0.9)
        r["net0_10"] = float(np.nanmean(np.sign(p[m]) * Y0[ok][m] * 1e4 - cost))
    r["decile_rho"] = float(spearmanr(range(10), [yb[dec == k].mean() for k in range(10)])[0])
    for sh in (0.2, 0.1):
        m = trailing_trades(conf, t, sh)
        net = gross_all[m] - cost
        nd, wr, sharpe, worst, _ = (
            daily_stats(net, t[m]) if m.sum() else (0, np.nan, np.nan, np.nan, None)
        )
        r[f"d{sh}"] = dict(
            trades=int(m.sum()),
            net=float(net.mean()) if m.sum() else np.nan,
            days=nd,
            win=wr,
            sharpe=sharpe,
            worst=worst,
        )
    return r


# {
#   "責務": {"fmt": "評価の結果を1行の表示にする"},
#   "引数": {"r": "evaluateの結果"},
#   "戻り値": {"line": "1行の表示"}
# }
def fmt(name, r, prob):
    a = r
    s = f"{name:11s} AUC{a['auc']:.4f} 正解{a['acc']:.4f} |"
    for sh in (0.5, 0.2, 0.1, 0.05, 0.02):
        s += f" {int(sh * 100):2d}%:{a[sh]['acc']:.3f}/{a[sh]['net']:+5.1f}"
    s += f" | 遅れ0の10%:{a.get('net0_10', float('nan')):+5.1f} rho{a['decile_rho']:+.2f}"
    if prob:
        s += f" 傾き{a['slope']:.2f} ECE{a['ece']:.4f} 上10%予測{a['pred_top10']:.3f}実{a['act_top10']:.3f}"
    for sh in (0.2, 0.1):
        d = a[f"d{sh}"]
        s += f" | 日{int(sh * 100)}%:勝{d['win'] * 100:.0f}% Sh{d['sharpe']:+.2f} 平均{d['net']:+.1f}"
    return s


# {
#   "責務": {"main": "run/reportを実行する"},
#   "引数": {},
#   "戻り値": {"value": "なし"}
# }
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("kind", choices=["cr", "fx"])
    ap.add_argument("--h", type=int, default=12)
    ap.add_argument("--fs", default="base")
    ap.add_argument("--methods", default="reversal,logit,ridge")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cap", type=int, default=60000)
    ap.add_argument("--qstep", type=int, default=1, help="1回の検証に含む四半期数(為替は長いので2)")
    a = ap.parse_args()
    tag = a.tag or a.fs
    path = f"{OUT}mr_{a.kind}_{a.h}_{tag}.npz"
    cost = COST[a.kind]
    COST_NOW[0] = cost
    methods = a.methods.split(",")
    if a.mode == "run":
        t0 = time.time()
        X, Y, T, S, Z, names, Y0 = prepare(a.kind, a.h, a.fs)
        print(
            f"{a.kind} h={a.h} fs={a.fs} 行{len(Y)} 特徴{len(names)} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        P = walk(X, Y, Z, T, names, a.h, methods, cap=a.cap, qstep=a.qstep)
        old = dict(np.load(path)) if os.path.exists(path) else {}
        old.update({"Y": Y, "T": T, "S": S, "Y0": Y0})
        old.update({f"s_{m}": v for m, v in P.items()})
        np.savez(path, **old)
        print(f"保存 {path} ({time.time() - t0:.0f}s)")
    z = np.load(path)
    print(f"#### {a.kind} 先{a.h * 5}分 特徴={tag} (1本遅れ、費用{cost}bp、四半期の歩進)")
    for k in z.files:
        if k.startswith("s_") and (
            a.mode == "report"
            and (a.methods == "reversal,logit,ridge" or k[2:] in methods)
            or a.mode == "run"
            and k[2:] in methods
        ):
            m = k[2:]
            print(
                fmt(
                    m,
                    evaluate(
                        z[k],
                        z["Y"],
                        z["T"],
                        cost,
                        METHODS[m][1] if m in METHODS else False,
                        z["Y0"],
                    ),
                    METHODS[m][1] if m in METHODS else False,
                )
            )


if __name__ == "__main__":
    main()
