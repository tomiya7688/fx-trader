# 先行遅行の改善2(P18/P19): 取引ごとの特徴から損益を予測し、上位だけ建てる・大きさを変える。日ごとに再学習(未来を使わない)
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from llref_lib import load_signals, simulate, windows, show, metrics

warnings.filterwarnings("ignore")
F, LAG, HOLD = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1, 30
WARM = 21
df, bn, gb, gs = load_signals(F)
base = simulate(df, bn, gb, gs, lag=LAG, hold=HOLD)
X = df.loc[base.i].reset_index(drop=True)
hour = ((X.ts.values + 9 * 3600) % 86400) / 3600
wd = pd.to_datetime(X.ts.values + 9 * 3600, unit="s").dayofweek
feat = pd.DataFrame(
    {
        "z": X.z,
        "lvs": np.log(X.vsurge + 0.1),
        "lcs": np.log(X.csurge + 0.1),
        "tb": (X.tbratio - 0.5) * 2 * X.dir,
        "lgap": np.log(X.g_gap + 0.1),
        "n10": X.g_n10,
        "n60": X.g_n60,
        "esp": X.g_esp,
        "rng": X.g_rng,
        "catch": X.dir * (X.pw_bp - X.g_move),
        "sd": X.sd_bp,
        "apw": X.pw_bp.abs(),
        "hs": np.sin(hour / 24 * 2 * np.pi),
        "hc": np.cos(hour / 24 * 2 * np.pi),
        "wkend": (wd >= 5).astype(float),
        "btc": (X.sym == "BTC") * 1.0,
        "eth": (X.sym == "ETH") * 1.0,
    }
)
y = base.pnl.values
day = base.day.values
days = np.sort(np.unique(day))
HL = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0  # 重みの半減期(日)


# {
#   "責務": {"fit": "訓練(過去の日だけ)で学習したモデルを返す"},
#   "引数": {"kind": "ridge/gbm/clf", "tr": "訓練の行", "age": "訓練の行の経過日数(重みの半減期で減衰)"},
#   "戻り値": "(予測関数)。ridgeは期待損益bp、gbmも期待損益bp、clfは勝つ確率"
# }
def fit(kind, tr, age):
    w = 0.5 ** (age / HL)
    A = feat.values[tr]
    if kind == "ridge":
        mu, sd = np.nanmean(A, 0), np.nanstd(A, 0) + 1e-9
        m = Ridge(alpha=300.0).fit(
            np.nan_to_num((A - mu) / sd), np.clip(y[tr], -40, 40), sample_weight=w
        )
        return lambda B: m.predict(np.nan_to_num((B - mu) / sd))
    kw = dict(
        max_depth=3,
        max_iter=40,
        learning_rate=0.05,
        min_samples_leaf=80,
        l2_regularization=5.0,
        random_state=0,
    )
    if kind == "gbm":
        m = HistGradientBoostingRegressor(**kw).fit(A, np.clip(y[tr], -40, 40), sample_weight=w)
        return m.predict
    m = HistGradientBoostingClassifier(**kw).fit(A, (y[tr] > 0).astype(int), sample_weight=w)
    return lambda B: m.predict_proba(B)[:, 1]


pred = {k: np.full(len(y), np.nan) for k in ("ridge", "gbm", "clf")}
# 再学習の間隔(日)。ridgeは毎日、木のモデルは計算機の負荷が高いので既定は3日ごと(引数4で変更)。再学習の日以外は、直前の再学習のモデルを使う
STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
models = {}
for k_, d in enumerate(days):
    if k_ < WARM:
        continue
    tr, te = np.where(day < d)[0], np.where(day == d)[0]
    for kind in pred:
        if kind == "ridge" or (k_ - WARM) % STEP == 0 or kind not in models:
            models[kind] = fit(kind, tr, d - day[tr])
        pred[kind][te] = models[kind](feat.values[te])
ev = day >= days[WARM]
b = base[ev].reset_index(drop=True)
print(f"評価: 暖機{WARM}日後 {b.day.nunique()}日 {len(b)}取引 半減期{HL}日 遅れ{LAG}")
rows = windows(b, label="基準(全部建てる)")
# 予測の質: 相関・順位相関と、予測の五分位ごとの平均損益
for kind in pred:
    p = pred[kind][ev]
    q = pd.qcut(p, 5, labels=False, duplicates="drop")
    print(
        kind,
        "相関",
        round(np.corrcoef(p, y[ev])[0, 1], 3),
        "五分位別の平均損益",
        pd.Series(y[ev]).groupby(q).mean().round(2).tolist(),
    )
# 閾値で絞る(予測値の絶対水準)と、上位の割合で絞る(直近7日の予測の分位)
for kind in ("ridge", "gbm"):
    p = pred[kind][ev]
    for c in (0.0, 1.0, 2.0):
        sel = p > c
        rows.append(metrics(b[sel], label=f"{kind} 予測>{c}bp ({sel.mean():.0%})"))
for kind in ("clf",):
    p = pred[kind][ev]
    for c in (0.5, 0.55, 0.6):
        sel = p > c
        rows.append(metrics(b[sel], label=f"{kind} 勝つ確率>{c} ({sel.mean():.0%})"))
# 上位の割合(分位は過去の当日以前の予測だけで決める)
for kind in ("ridge", "gbm", "clf"):
    p = pred[kind]
    for q in (0.5, 0.3, 0.15):
        sel = np.zeros(len(y), bool)
        for d in days[WARM + 5 :]:
            hist = p[(day < d) & (day >= d - 14) & ~np.isnan(p)]
            if len(hist) < 30:
                continue
            thr = np.quantile(hist, 1 - q)
            m = (day == d) & (p > thr)
            sel |= m
        bb = base[sel & ev]
        rows.append(metrics(bb, label=f"{kind} 上位{int(q * 100)}% ({sel[ev].mean():.0%})"))
# 合図の強さzだけで絞る(モデル無しの比較)
for zc in (4, 5, 6):
    sel = (feat.z.values >= zc) & ev
    rows.append(metrics(base[sel], label=f"zだけ z>={zc} ({sel[ev].mean():.0%})"))
# 大きさを変える(平均を1に正規化): z比例、予測比例(正の部分、上限3倍)
for name, raw in (
    ("z比例", feat.z.values),
    ("ridge比例", np.clip(pred["ridge"], 0, None)),
    ("gbm比例", np.clip(pred["gbm"], 0, None)),
    ("clf比例", np.clip(pred["clf"] - 0.45, 0, None)),
):
    s = np.clip(raw / np.nanmean(raw[ev]), 0, 3)
    s = np.where(np.isnan(s), 0, s)
    s = s / s[ev].mean()
    bb = base[ev]
    rows += windows(bb, size=s[ev], label=f"大きさ {name}")[:1]
show(rows)
np.save(F + "_pred.npy", np.vstack([pred["ridge"], pred["gbm"], pred["clf"], y, day]))
base.to_csv(F + "_base_trades.csv", index=False)
