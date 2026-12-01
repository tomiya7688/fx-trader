# 探索(a): 遺伝的プログラミング(gplearn)で、価格・出来高・テイカー・時間帯の特徴から、先60分の損益に効く式を探す
# 訓練は過去だけ、検証は次の年。式の数(=試した数)は 個体数×(世代数+1)×走らせた回数 を数える
import sys

import numpy as np
from gplearn.genetic import SymbolicRegressor

from disc_load import load_ds
from fx_trader.discovery.stats import record_trials, winsor
from fx_trader.discovery.validate import evaluate

POP, GEN = 800, 8
ds = load_ds()
base = [
    "own_rg_sum_3",
    "own_rg_sum_12",
    "own_rg_sum_48",
    "own_rg_sum_288",
    "own_rg_std_12",
    "own_rg_std_96",
    "own_ab_rel_12",
    "own_pos_12",
    "own_pos_96",
    "own_lvol_rel_12",
    "own_lq_rel_12",
    "own_tk_mean_12",
    "own_tk_mean_96",
    "own_gap_mean_12",
    "own_rb_sum_3",
    "own_stale_mean_288",
    "mkt_rg_sum_12",
    "mkt_rel_rg_12",
    "mkt_ab_mean_12",
    "xo1_rg_sum_12",
    "xo2_rg_sum_12",
    "xo3_rg_sum_12",
    "cal_hour_sin",
    "cal_hour_cos",
    "cal_dow",
]
J = [ds.names.index(n) for n in base]
X = np.nan_to_num(ds.X[:, J].astype(np.float64))
# 特徴は行ごとに頑健な尺度へ(順位は使わず、全体の中央値と四分位幅で割る。訓練側の値だけで決める)
yr = 1970 + (ds.ts_ms // 31_556_952_000)
key = (12, 1)
y = winsor(ds.y[key])
yn = np.nan_to_num(y)
pos_all = np.zeros(len(y))
nprog = 0
for Y in (2024, 2025, 2026):
    tr = (yr < Y) & np.isfinite(y)
    te = yr == Y
    med = np.median(X[tr], 0)
    iqr = np.subtract(*np.percentile(X[tr], [75, 25], axis=0)) + 1e-9
    Xtr = np.clip((X[tr] - med) / iqr, -10, 10)
    Xte = np.clip((X[te] - med) / iqr, -10, 10)
    rng = np.random.default_rng(Y)
    sub = rng.choice(len(Xtr), min(20000, len(Xtr)), replace=False)
    sr = SymbolicRegressor(
        population_size=POP,
        generations=GEN,
        tournament_size=15,
        function_set=("add", "sub", "mul", "div", "neg", "abs", "max", "min", "sqrt", "log", "sin"),
        metric="pearson",
        parsimony_coefficient=0.002,
        p_crossover=0.7,
        p_subtree_mutation=0.1,
        p_hoist_mutation=0.05,
        p_point_mutation=0.1,
        max_samples=0.8,
        n_jobs=1,
        random_state=Y,
        verbose=0,
        feature_names=base,
    )
    sr.fit(Xtr[sub], yn[tr][sub])
    nprog += POP * (GEN + 1)
    pred_tr = sr.predict(Xtr)
    pred_te = sr.predict(Xte)
    sgn = np.sign(
        np.corrcoef(pred_tr, yn[tr])[0, 1]
    )  # gplearnのpearsonは絶対値で適応度を測るので、向きは訓練側の符号で決める
    pred_tr, pred_te = pred_tr * sgn, pred_te * sgn
    thr = np.quantile(np.abs(pred_tr), 0.9)
    p = np.where(np.abs(pred_te) >= thr, np.sign(pred_te), 0.0)
    pos_all[te] = p
    ic_tr = np.corrcoef(pred_tr, yn[tr])[0, 1]
    ic_te = np.corrcoef(pred_te, yn[te])[0, 1]
    print(Y, "式:", str(sr._program)[:160], f"訓練IC={ic_tr:.4f} 検証IC={ic_te:.4f}", flush=True)
record_trials("a_gplearn", nprog, f"個体数{POP}×(世代{GEN}+1)×3回(年別の逐次: 2024,2025,2026)")
rep = evaluate(ds, pos_all, key)
print("逐次(前年までで式を学習、次の年を取引、予測絶対値の上位10%)", rep.line())
