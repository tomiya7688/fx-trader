# 探索(b2): catch22(22個)と tsfresh(EfficientFC)で、直近の窓のリターン列から数百の特徴を自動生成し、日でまとめたICのBH-FDRで選ぶ
# 窓: 直近72本の5分リターン(6時間)。判断は6時間ごと(重なりを避ける)の標本。tsfreshは標本を絞る(計算量)
import sys
import time

import numpy as np
import pandas as pd
import pycatch22
from scipy import stats as st
from scipy.stats import rankdata

from disc_load import ROOT, load_ds
from fx_trader.discovery.panel import SYMBOLS, load_panel
from fx_trader.discovery.stats import (
    bh_fdr,
    bonferroni_z,
    day_sums,
    record_trials,
    total_trials,
    winsor,
)

ds = load_ds()
pan = load_panel(ROOT)
W = 72
rows = np.flatnonzero((ds.idx % 72 == 0))  # 6時間ごと
print("標本行", len(rows), flush=True)
rets = []
for si in range(4):
    c = pd.Series(pan["gmo_close"][si]).ffill().to_numpy()
    rets.append(np.r_[0, np.diff(np.log(c))] * 1e4)
win = np.array([rets[ds.sym[r]][ds.idx[r] - W + 1 : ds.idx[r] + 1] for r in rows])
ok = np.isfinite(win).all(1) & (win.std(1) > 0)
rows, win = rows[ok], win[ok]
t0 = time.time()
C = np.array([pycatch22.catch22_all(w.tolist())["values"] for w in win])
cn = pycatch22.catch22_all(win[0].tolist())["names"]
print("catch22", C.shape, round(time.time() - t0), "s", flush=True)
feat, names = [C], [f"c22_{n}" for n in cn]
# tsfresh(標本を2000窓に絞る)
tsf_n = 0
try:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import EfficientFCParameters

    sub = np.random.default_rng(0).choice(len(rows), min(1200, len(rows)), replace=False)
    long = pd.DataFrame(
        {
            "id": np.repeat(np.arange(len(sub)), W),
            "t": np.tile(np.arange(W), len(sub)),
            "v": win[sub].ravel(),
        }
    )
    t0 = time.time()
    F = extract_features(
        long,
        column_id="id",
        column_sort="t",
        default_fc_parameters=EfficientFCParameters(),
        n_jobs=1,
        disable_progressbar=True,
    )
    F = F.replace([np.inf, -np.inf], np.nan)
    F = F.loc[:, F.nunique() > 3]
    print("tsfresh", F.shape, round(time.time() - t0), "s", flush=True)
    tsf_n = F.shape[1]
except Exception as e:
    print("tsfresh失敗", repr(e)[:200])
    F, sub = None, None


def scan(Fm, nm, r_idx, label):
    out = []
    n_tests = 0
    for key in ((12, 1), (48, 1)):
        y = winsor(ds.y[key])[r_idx]
        yy = np.nan_to_num(y / np.nanstd(y))
        okk = np.isfinite(y)
        ts = []
        for j in range(Fm.shape[1]):
            col = Fm[:, j]
            m = np.isfinite(col) & okk
            if m.sum() < 500:
                ts.append(0.0)
                continue
            z = np.zeros(len(col))
            z[m] = 2 * rankdata(col[m]) / m.sum() - 1
            s, ud = day_sums(z * yy, ds.day[r_idx])
            ts.append(s.mean() / (s.std(ddof=1) / np.sqrt(len(ud)) + 1e-12))
        ts = np.array(ts)
        p = 2 * st.norm.sf(np.abs(ts))
        rej, padj = bh_fdr(p, 0.05)
        n_tests += len(ts)
        out.append((key, ts, rej))
    return n_tests, out


n1, o1 = scan(C, names, rows, "catch22")
record_trials("b2_catch22", n1, f"catch22 22特徴×目標2、窓{W}本、6時間ごと")
for key, ts, rej in o1:
    top = np.argsort(-np.abs(ts))[:4]
    print(
        "catch22",
        key,
        "FDR通過",
        int(rej.sum()),
        "/",
        len(ts),
        "最大|t|",
        round(np.abs(ts).max(), 2),
        [(names[j], round(ts[j], 2)) for j in top],
    )
if F is not None:
    n2, o2 = scan(F.to_numpy(float), list(F.columns), rows[sub], "tsfresh")
    record_trials("b2_tsfresh", n2, f"tsfresh EfficientFC {F.shape[1]}特徴×目標2、標本{len(sub)}窓")
    for key, ts, rej in o2:
        top = np.argsort(-np.abs(ts))[:4]
        print(
            "tsfresh",
            key,
            "FDR通過",
            int(rej.sum()),
            "/",
            len(ts),
            "最大|t|",
            round(np.abs(ts).max(), 2),
            [(F.columns[j][:40], round(ts[j], 2)) for j in top],
        )
by, tot = total_trials()
print("試した数の合計", tot)
