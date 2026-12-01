# 探索(g): 銘柄×取引所×系列の全組合せで、グレンジャー(F検定)・相互情報量・転送エントロピーを総当たり
# 実体: BTC,ETH,XRP,SOL × {GMO, Binance} × 系列{リターン, 絶対リターン, テイカー偏り(Binanceのみ), 出来高の変化}
# 時間幅: 5分(遅れ1〜6本)、1時間(遅れ1〜6本)、1日(遅れ1〜5本)
import itertools
import sys
import numpy as np
import pandas as pd
from scipy import stats as st

from disc_load import ROOT
from fx_trader.discovery.panel import SYMBOLS, load_panel
from fx_trader.discovery.stats import bh_fdr, record_trials

pan = load_panel(ROOT)
nb = pan["gmo_close"].shape[1]


def series(tf):
    out = {}
    for si, s in enumerate(SYMBOLS):
        for v, ck, vk in (("gmo", "gmo_close", "gmo_vol"), ("bn", "bn_close", "bn_qvol")):
            c = pd.Series(pan[ck][si])
            if v == "gmo":
                c = c.ffill()
            vol = pd.Series(pan[vk][si])
            if tf > 1:
                c = c.iloc[tf - 1 :: tf].reset_index(drop=True)
                vol = vol.rolling(tf, min_periods=1).sum().iloc[tf - 1 :: tf].reset_index(drop=True)
            r = np.log(c).diff()
            out[f"{s}.{v}.ret"] = r.to_numpy()
            out[f"{s}.{v}.abs"] = r.abs().to_numpy()
            out[f"{s}.{v}.dvol"] = np.log(vol + 1).diff().to_numpy()
            if v == "bn":
                q = pd.Series(pan["bn_qvol"][si])
                tk = pd.Series(pan["bn_taker_q"][si])
                if tf > 1:
                    q = q.rolling(tf, min_periods=1).sum().iloc[tf - 1 :: tf].reset_index(drop=True)
                    tk = (
                        tk.rolling(tf, min_periods=1)
                        .sum()
                        .iloc[tf - 1 :: tf]
                        .reset_index(drop=True)
                    )
                out[f"{s}.bn.taker"] = ((2 * tk - q) / q).to_numpy()
    return pd.DataFrame(out)


def granger_F(x, y, p):
    # yをyの過去p本で回帰した残差と、さらにxの過去p本を足した残差のF検定
    n = len(y)
    cols_y = [y[p - k - 1 : n - k - 1] for k in range(p)]
    cols_x = [x[p - k - 1 : n - k - 1] for k in range(p)]
    Y = y[p:]
    A0 = np.column_stack([np.ones(n - p)] + cols_y)
    A1 = np.column_stack([A0] + cols_x)
    ok = np.isfinite(A1).all(1) & np.isfinite(Y)
    A0, A1, Y = A0[ok], A1[ok], Y[ok]
    if len(Y) < 500:
        return np.nan, np.nan, 0, np.nan
    sd = Y.std() + 1e-12
    Y, A0, A1 = Y / sd, A0, A1
    r0 = Y - A0 @ np.linalg.lstsq(A0, Y, rcond=None)[0]
    r1 = Y - A1 @ np.linalg.lstsq(A1, Y, rcond=None)[0]
    s0, s1 = (r0**2).sum(), (r1**2).sum()
    df2 = len(Y) - A1.shape[1]
    F = ((s0 - s1) / p) / (s1 / df2)
    return F, st.f.sf(F, p, df2), len(Y), 1 - s1 / s0


def mi_lag(x, y, lag, bins=8):
    a, b = x[:-lag], y[lag:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 500:
        return np.nan, 0
    a, b = a[ok], b[ok]
    qa = np.digitize(a, np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    qb = np.digitize(b, np.quantile(b, np.linspace(0, 1, bins + 1)[1:-1]))
    j = np.histogram2d(qa, qb, bins=bins)[0] / len(a)
    pa, pb = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    nz = j > 0
    mi = (j[nz] * np.log(j[nz] / (pa @ pb)[nz])).sum()
    # 並べ替えの対照: 1回
    perm = np.random.default_rng(0).permutation(len(b))
    qb2 = qb[perm]
    j2 = np.histogram2d(qa, qb2, bins=bins)[0] / len(a)
    nz2 = j2 > 0
    mi0 = (j2[nz2] * np.log(j2[nz2] / (pa @ pb)[nz2])).sum()
    return mi, mi0


def transfer_entropy(x, y, k=3):
    # 3値化(下位1/3, 中, 上位1/3)。TE(x->y) = I(y_t ; x_{t-1} | y_{t-1})
    ok = np.isfinite(x) & np.isfinite(y)
    xs = np.digitize(x[ok], np.quantile(x[ok], [1 / 3, 2 / 3]))
    ys = np.digitize(y[ok], np.quantile(y[ok], [1 / 3, 2 / 3]))
    yt, y1, x1 = ys[1:], ys[:-1], xs[:-1]
    idx = yt * 9 + y1 * 3 + x1
    p = np.bincount(idx, minlength=27).reshape(3, 3, 3) / len(idx)
    p_y1x1 = p.sum(0)
    p_yt_y1 = p.sum(2)
    p_y1 = p.sum((0, 2))
    te = 0.0
    for a in range(3):
        for b in range(3):
            for c in range(3):
                if p[a, b, c] > 0:
                    te += p[a, b, c] * np.log(p[a, b, c] * p_y1[b] / (p_y1x1[b, c] * p_yt_y1[a, b]))
    return te


results = {}
total = 0
TFS = {"5分": (1, 6), "1時間": (12, 6), "1日": (288, 5)}
for name in sys.argv[1:] or list(TFS):
    tf, lagmax = TFS[name]
    df = series(tf)
    cols = list(df.columns)
    X = {c: df[c].to_numpy() for c in cols}
    rows = []
    for a, b in itertools.permutations(cols, 2):
        if a.split(".")[0] == b.split(".")[0] and a.split(".")[1] == b.split(".")[1]:
            continue  # 同じ銘柄・同じ取引所の別系列は除く(同じ値の言い換えになるため)
        F, p, n, r2 = granger_F(X[a], X[b], lagmax)
        rows.append((a, b, F, p, n, r2))
    total += len(rows)
    ps = np.array([r[3] for r in rows], dtype=float)
    ok = np.isfinite(ps)
    rej = np.zeros(len(ps), bool)
    rej[ok], _ = bh_fdr(ps[ok], 0.05)
    # 効果量: 追加のR2。FDRを通っても効果量が小さいと取引に使えない
    big = sorted([(r[5], r) for r, j in zip(rows, rej, strict=True) if j], key=lambda x: -x[0])
    print(f"== {name} グレンジャー {len(rows)}組 FDR通過 {int(rej.sum())}")
    for r2, r in big[:12]:
        print(f"  {r[0]} -> {r[1]}  F={r[2]:.1f} 追加R2={r2:.5f} n={r[4]}")
    results[name] = (rows, rej)
    # 相互情報量(遅れ1〜3、異なる実体の組)。並べ替えの対照との差
    mi_rows = []
    for a, b in itertools.permutations(cols, 2):
        if a.split(".")[0] == b.split(".")[0] and a.split(".")[1] == b.split(".")[1]:
            continue
        for lag in (1, 2, 3):
            mi, mi0 = mi_lag(X[a], X[b], lag)
            if np.isfinite(mi):
                mi_rows.append((mi - mi0, a, b, lag))
    total += len(mi_rows)
    mi_rows.sort(reverse=True)
    print(f"== {name} 相互情報量(対照差) {len(mi_rows)}組 上位5")
    for d, a, b, lag in mi_rows[:5]:
        print(f"  {a} -> {b} 遅れ{lag} MI-対照={d:.5f}")
    # 転送エントロピー(リターン系列のみ)
    ret_cols = [c for c in cols if c.endswith(".ret") or c.endswith(".abs")]
    te_rows = []
    for a, b in itertools.permutations(ret_cols, 2):
        if a.split(".")[0] == b.split(".")[0] and a.split(".")[1] == b.split(".")[1]:
            continue
        te_rows.append((transfer_entropy(X[a], X[b]), a, b))
    total += len(te_rows)
    te_rows.sort(reverse=True)
    print(f"== {name} 転送エントロピー {len(te_rows)}組 上位5")
    for te, a, b in te_rows[:5]:
        print(f"  {a} -> {b} TE={te:.5f}")
record_trials(
    "g_dependence",
    total,
    "グレンジャー+相互情報量(遅れ1-3)+転送エントロピー、時間幅="
    + ",".join(sys.argv[1:] or list(TFS)),
)
print("試した数", total)
