# ruff: noqa: E501
# {
#   "責務": {"survey_gbdt": "[S08]『Explainable Patterns in Cryptocurrency Microstructure』とKaggleの上位解法の型。取引所の買い手主導の偏り、プレミアム、資金調達率、建玉、時間帯、直近の動きを特徴にした勾配ブースティングを、四半期ごとに学び直す逐次で試す"},
#   "補足": [
#     "標的は、合図から1分の遅れで入って15分後に出る現物の費用前の騰落の向き",
#     "学習は直前の最大730日、5分おきの行。検証は次の四半期の行。未来を使わない",
#     "自信は予測確率の0.5からの距離。建てる基準は、直前の四半期の検証の自信の上位10%点"
#   ]
# }
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from fx_trader.strategies.survey_perp import MIN, Signal

QUARTER_MS = 91 * 86_400_000
STEP = 5


# {
#   "責務": {"build_features": "5分おきの行の特徴を作る"},
#   "引数": {"g": "Binance先物の1分の格子の表", "gmo": "GMOの終値(同じ格子へ揃える)", "hold": "標的の保有(足)"},
#   "戻り値": {"x": "特徴のDataFrame", "y": "標的(1=上がった、費用前の騰落bpが入る前の向き)", "fwd": "費用前の騰落(bp)"}
# }
def build_features(g: pd.DataFrame, gmo: pd.Series, hold=15):
    c = g["close"]
    f = pd.DataFrame(index=g.index)
    for w in (1, 5, 15, 60, 240):
        f[f"ret{w}"] = np.log(c).diff(w) * 1e4
    for w in (1, 5, 15, 60):
        tb = g["taker_buy"].rolling(w, min_periods=w).sum()
        vol = g["volume"].rolling(w, min_periods=w).sum().replace(0, np.nan)
        f[f"imb{w}"] = (2 * tb - vol) / vol
    f["vol60"] = np.log(c).diff().rolling(60, min_periods=30).std() * 1e4
    f["volratio"] = g["volume"].rolling(5, min_periods=3).mean() / g["volume"].rolling(
        1440, min_periods=720
    ).mean().replace(0, np.nan)
    if "prem" in g:
        f["prem"] = g["prem"] * 1e4
        f["dprem15"] = g["prem"].diff(15) * 1e4
    if "funding" in g:
        f["funding"] = g["funding"] * 1e4
    if "oi_value" in g:
        f["doi15"] = g["oi_value"].pct_change(15) * 1e4
        f["doi60"] = g["oi_value"].pct_change(60) * 1e4
    if "acc_ls" in g:
        f["acc_ls"] = np.log(g["acc_ls"].replace(0, np.nan))
        f["top_ls"] = np.log(g["top_ls"].replace(0, np.nan))
        f["taker_ls"] = np.log(g["taker_ls"].replace(0, np.nan))
    hour = (g.index.to_numpy() // (60 * MIN)) % 24
    f["hs"] = np.sin(2 * np.pi * hour / 24)
    f["hc"] = np.cos(2 * np.pi * hour / 24)
    gm = gmo.reindex(g.index)
    t_in = g.index.to_numpy() + 2 * MIN
    t_out = t_in + hold * MIN
    p_in = gmo.reindex(t_in).to_numpy()
    p_out = gmo.reindex(t_out).to_numpy()
    fwd = pd.Series((p_out / p_in - 1.0) * 1e4, index=g.index)
    # 現物の直近の動きと先物の差(先行遅行)
    f["gap5"] = f["ret5"] - np.log(gm).diff(5) * 1e4
    f["gap1"] = f["ret1"] - np.log(gm).diff(1) * 1e4
    keep = (g.index.to_numpy() // MIN) % STEP == 0
    f, fwd = f[keep], fwd[keep]
    ok = fwd.notna() & f.notna().sum(axis=1).ge(f.shape[1] - 4)
    return f[ok], fwd[ok]


# {
#   "責務": {"walk_forward": "四半期ごとに学び直して次の四半期を予測し、自信の上位の行を合図にする"},
#   "引数": {"x": "特徴", "fwd": "費用前の騰落(bp)", "hold": "保有", "top": "建てる割合(直前の四半期の自信の上位)", "seed": "乱数"},
#   "戻り値": {"signal": "Signal", "table": "予測の表(ts, p, fwd)"}
# }
def walk_forward(x: pd.DataFrame, fwd: pd.Series, hold=15, top=0.10, seed=0):
    ts = x.index.to_numpy()
    y = (fwd.to_numpy() > 0).astype(int)
    start = ts[0] + 270 * 86_400_000
    ends = np.arange(start, ts[-1] + QUARTER_MS, QUARTER_MS)
    out_ts, out_p = [], []
    prev_thr = None
    sig_ts, sig_sc = [], []
    for a in ends:
        b = a + QUARTER_MS
        tr = (ts < a - hold * MIN) & (ts >= a - 730 * 86_400_000)
        te = (ts >= a) & (ts < b)
        if tr.sum() < 20_000 or te.sum() == 0:
            continue
        m = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.05, max_depth=4, min_samples_leaf=200,
            l2_regularization=5.0, random_state=seed,
        )  # fmt: skip
        m.fit(x.to_numpy()[tr], y[tr])
        p = m.predict_proba(x.to_numpy()[te])[:, 1]
        conf = np.abs(p - 0.5)
        thr = prev_thr if prev_thr is not None else np.quantile(conf, 1 - top)
        pick = conf > thr
        sig_ts.append(ts[te][pick])
        sig_sc.append(np.where(p[pick] > 0.5, 1.0, -1.0) * conf[pick])
        out_ts.append(ts[te])
        out_p.append(p)
        prev_thr = np.quantile(conf, 1 - top)
    if not sig_ts:
        return Signal(np.array([], dtype=np.int64), np.array([]), hold, "データ不足"), None
    tbl = pd.DataFrame({"ts": np.concatenate(out_ts), "p": np.concatenate(out_p)})
    tbl["fwd"] = fwd.reindex(tbl["ts"]).to_numpy()
    return Signal(np.concatenate(sig_ts), np.concatenate(sig_sc), hold, "GBDT逐次の自信上位"), tbl
