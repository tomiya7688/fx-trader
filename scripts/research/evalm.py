# 正解率・自信の較正・自信を絞った時の正解率と損益・特徴の組み合わせを、歩進(ウォークフォワード)で評価する
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
B = 300000
KIND = sys.argv[1]  # cr か fx
SYMS = (
    ["BTC", "ETH", "XRP", "SOL"]
    if KIND == "cr"
    else ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"]
)
COST = 2.0 if KIND == "cr" else 1.0
STEP = 6
HS = [12, 48]


def load(s):
    z = np.load(D + f"{s}.npz")
    return {k: z[k] for k in z.files}


def feats(d, mkt=None):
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
    t0 = int(d["t0"])
    ts = t0 + np.arange(n) * B
    h = ((ts // 3600000) % 24).astype(float)
    F["h_sin"] = pd.Series(np.sin(2 * np.pi * h / 24))
    F["h_cos"] = pd.Series(np.cos(2 * np.pi * h / 24))
    F["wkend"] = pd.Series((((ts // 86400000) + 4) % 7 >= 5).astype(float))
    if mkt is not None:
        for k in (1, 3, 12, 72):
            F[f"m_z{k}"] = mkt[f"z{k}"]
    return pd.DataFrame(F), ts, c.values


def build(mode_syms):
    base = {s: load(s) for s in mode_syms if os.path.exists(D + f"{s}.npz")}
    out = []
    # 先頭の銘柄(BTC/USD_JPY)の動きを市場として他に付ける。時刻をそろえる
    lead = mode_syms[0]
    Fl, tsl, cl = feats(base[lead])
    for s, d in base.items():
        if s == lead:
            Fs, ts, c = feats(d, mkt=Fl)
        else:
            # 時刻をそろえた市場の特徴
            m = pd.DataFrame({k: Fl[k].values for k in ("z1", "z3", "z12", "z72")}, index=tsl)
            t0 = int(d["t0"])
            ts = t0 + np.arange(len(d["close"])) * B
            mm = m.reindex(ts).reset_index(drop=True)
            Fs, ts, c = feats(d, mkt=mm)
        for h in HS:
            fw = np.full(len(c), np.nan)
            fw[:-h] = c[h:] - c[:-h]
            out.append((s, h, Fs, ts, fw))
    return out


def day_t(x, ts):
    day = (ts + 9 * 3600000) // 86400000
    ud, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, x)
    k = np.bincount(inv)
    mu = x.mean()
    e = s - mu * k
    se = np.sqrt((e**2).sum()) / len(x)
    return mu / se if se > 0 else np.nan


def evaluate(h, rows):
    # rows: (sym, Fs, ts, fw) を重ねる。四半期ごとの歩進
    X = []
    Y = []
    T = []
    S = []
    for s, Fs, ts, fw in rows:
        idx = np.arange(300, len(fw) - h, STEP)
        f = Fs.iloc[idx]
        ok = f.notna().all(axis=1).values & np.isfinite(fw[idx])
        idx = idx[ok]
        X.append(Fs.iloc[idx].values)
        Y.append(fw[idx])
        T.append(ts[idx])
        S += [s] * len(idx)
    X = np.vstack(X)
    Y = np.concatenate(Y)
    T = np.concatenate(T)
    S = np.array(S)
    q = T // (86400000 * 91)  # 約四半期の番号
    qs = np.unique(q)
    q0 = qs[0]
    names = list(rows[0][1].columns)
    res = {"logit": [], "gbm": []}
    P = {"logit": np.full(len(Y), np.nan), "gbm": np.full(len(Y), np.nan)}
    for qq in qs:
        if qq < q0 + 6:
            continue  # 最初の約1.5年は学習だけ
        te = q == qq
        tr = T < T[te].min() - h * B * 2
        if tr.sum() < 5000 or te.sum() < 200:
            continue
        yb = (Y[tr] > 0).astype(int)
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-9
        m1 = LogisticRegression(C=0.05, max_iter=300).fit((X[tr] - mu) / sd, yb)
        P["logit"][te] = m1.predict_proba((X[te] - mu) / sd)[:, 1]
        m2 = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=800,
            l2_regularization=10.0,
            random_state=0,
        ).fit(X[tr], yb)
        P["gbm"][te] = m2.predict_proba(X[te])[:, 1]
    ok = np.isfinite(P["gbm"])
    print(
        f"\n######## 先{h * 5}分 検証{ok.sum()}件 期間{pd.to_datetime(T[ok].min(), unit='ms').date()}〜{pd.to_datetime(T[ok].max(), unit='ms').date()} 基準の上げ率{(Y[ok] > 0).mean():.3f}"
    )
    for name in ("logit", "gbm"):
        p = P[name][ok]
        y = Y[ok]
        t = T[ok]
        yb = (y > 0).astype(int)
        auc = roc_auc_score(yb, p)
        acc = ((p > 0.5) == (yb == 1)).mean()
        conf = np.abs(p - 0.5)
        print(f"-- {name}: AUC {auc:.4f} 全体の正解率 {acc:.4f}")
        # 較正: 予測確率の分位ごとに、実際の上げ率
        qb = np.quantile(p, np.linspace(0, 1, 11))
        cal = []
        for a, b in zip(qb[:-1], qb[1:]):
            m = (p >= a) & (p <= b)
            cal.append(f"{p[m].mean():.3f}→{yb[m].mean():.3f}")
        print("   較正(予測→実際の上げ率): " + " ".join(cal))
        # 自信で絞る: 範囲ごとに正解率と費用後の損益
        print(
            "   自信の上位  件数   正解率  費用前bp 費用後bp  t(費用後)  勝ち/負けの平均幅  損益分岐の正解率"
        )
        for cov in (0.5, 0.2, 0.1, 0.05, 0.02):
            m = conf >= np.quantile(conf, 1 - cov)
            sg = np.where(p[m] > 0.5, 1, -1)
            g = y[m] * sg * 1e4
            net = g - COST
            win = g[g > 0].mean() if (g > 0).any() else np.nan
            los = -g[g < 0].mean() if (g < 0).any() else np.nan
            be = (los + COST) / (win + los) if np.isfinite(win) and np.isfinite(los) else np.nan
            print(
                f"   {cov:>6.0%} {m.sum():7d}  {(g > 0).mean():.4f}  {g.mean():+6.2f}  {net.mean():+6.2f}  {day_t(net, t[m]):+6.2f}   {win:5.1f}/{los:5.1f}       {be:.3f}"
            )
        # 前半/後半と銘柄別(自信上位10%)
        m = conf >= np.quantile(conf, 0.9)
        sg = np.where(p[m] > 0.5, 1, -1)
        net = y[m] * sg * 1e4 - COST
        mid = np.median(t)
        a = net[t[m] < mid].mean()
        b = net[t[m] >= mid].mean()
        per = " ".join(f"{s}:{net[S[ok][m] == s].mean():+.1f}" for s in sorted(set(S[ok])))
        print(f"   上位10%の費用後: 前半{a:+.2f} 後半{b:+.2f} | {per}")
    return X, Y, T, S, names


def cells(X, Y, T, names, h):
    # 特徴2つの組み合わせの区画(5分位×5分位)。前半で選び、後半で確かめる(選んだ区画の符号が後半でも同じか)
    mid = np.median(T)
    a = T < mid
    b = ~a
    use = [
        i for i, nm in enumerate(names) if nm not in ("h_sin", "h_cos", "wkend", "m_z1", "m_z3")
    ][:14]
    qa = {i: np.quantile(X[a][:, i], [0.2, 0.4, 0.6, 0.8]) for i in use}
    binid = {i: np.digitize(X[:, i], qa[i]) for i in use}
    picks = []
    tested = 0
    for ii, i in enumerate(use):
        for j in use[ii + 1 :]:
            for u in range(5):
                for v in range(5):
                    m = (binid[i] == u) & (binid[j] == v)
                    ma = m & a
                    mb = m & b
                    if ma.sum() < 150 or mb.sum() < 150:
                        continue
                    tested += 1
                    ya = Y[ma] * 1e4
                    yb = Y[mb] * 1e4
                    ta = ya.mean() / (ya.std() / np.sqrt(len(ya)) + 1e-9)
                    picks.append(
                        (
                            abs(ta),
                            np.sign(ya.mean()),
                            ya.mean(),
                            yb.mean(),
                            i,
                            j,
                            u,
                            v,
                            ma.sum(),
                            mb.sum(),
                        )
                    )
    picks.sort(reverse=True)
    top = picks[:40]
    agree = np.mean([np.sign(p[3]) == p[1] for p in top])
    net = [p[3] * p[1] - COST for p in top]
    print(
        f"\n#### 組み合わせの区画(先{h * 5}分): 試した区画{tested}、前半のtが最大の40区画のうち、後半も同じ向きだった割合 {agree:.2f}(偶然なら0.5)、後半の費用後の平均 {np.mean(net):+.2f}bp"
    )
    for p in top[:8]:
        print(
            f"   {names[p[4]]}[{p[6]}] × {names[p[5]]}[{p[7]}]  前半{p[2]:+.1f}bp 後半{p[3]:+.1f}bp (n={p[8]}/{p[9]})"
        )


if __name__ == "__main__":
    data = build(SYMS)
    for h in HS:
        rows = [(s, Fs, ts, fw) for s, hh, Fs, ts, fw in data if hh == h]
        X, Y, T, S, names = evaluate(h, rows)
        cells(X, Y, T, names, h)
