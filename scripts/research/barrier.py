# 勝率を上げる出口の設計: 予測した方向に、利食い(TP)と損切り(SL)と時間切れ(12本=60分)で建てた時の、勝率と費用後の期待値
import numpy as np

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
B = 300000
H = 12
COST = 2.0
DELAY = 1
z = np.load(D + "pred_cr_12.npz", allow_pickle=True)
Y, T, S = z["Y"], z["T"], z["S"]
p = (z["logit"] + z["gbm"]) / 2
ok = np.isfinite(p)
Y, T, S, p = Y[ok], T[ok], S[ok], p[ok]
conf = np.abs(p - 0.5)
sg = np.where(p > 0.5, 1, -1)
G = {s: np.load(D + f"{s}.npz") for s in set(S)}
rng = np.random.default_rng(0)


def sig_of(lc):
    r = np.r_[np.nan, np.diff(lc)]
    c = np.nancumsum(np.nan_to_num(r**2))
    sd = np.sqrt((c[288:] - c[:-288]) / 288)
    sd = np.r_[np.full(288, np.nan), sd]
    return np.r_[np.nan, sd[:-1]] * np.sqrt(H)  # 60分の変動の見積もり(対数)


for cov in (0.10, 0.05):
    m = conf >= np.quantile(conf, 1 - cov)
    print(
        f"\n=== 自信の上位{cov:.0%}(件数{m.sum()}): 利食い幅×損切り幅(60分の変動σに対する倍率)。時間切れ60分。遅れ{DELAY * 5}分。費用{COST}bp"
    )
    print("  TP\\SL   " + "  ".join(f"SL{sl:>4}" for sl in (1.0, 1.5, 2.0, 3.0, 99)))
    for tp in (0.15, 0.25, 0.4, 0.6, 1.0):
        row = []
        for sl in (1.0, 1.5, 2.0, 3.0, 99):
            R = []
            day = []
            for s in sorted(set(S[m])):
                zz = G[s]
                lc = np.log(zz["close"])
                hi = np.log(zz["high"])
                lo = np.log(zz["low"])
                t0 = int(zz["t0"])
                sd = sig_of(lc)
                sel = np.where(m & (S == s))[0]
                for k in sel:
                    i = int((T[k] - t0) // B) + DELAY
                    if i + H >= len(lc) or not np.isfinite(lc[i]) or not np.isfinite(sd[i]):
                        continue
                    e = lc[i]
                    d = sg[k]
                    w = sd[i]
                    tpP = e + d * tp * w
                    slP = e - d * sl * w
                    res = None
                    for j in range(i + 1, i + H + 1):
                        h_, l_ = hi[j], lo[j]
                        if not (np.isfinite(h_) and np.isfinite(l_)):
                            continue
                        hitTP = (h_ >= tpP) if d > 0 else (l_ <= tpP)
                        hitSL = (l_ <= slP) if d > 0 else (h_ >= slP)
                        if hitSL:
                            res = -sl * w
                            break  # 同じ足で両方に触れたら損切りを先とみなす(不利側)
                        if hitTP:
                            res = tp * w
                            break
                    if res is None:
                        c_ = lc[i + H]
                        if not np.isfinite(c_):
                            continue
                        res = (c_ - e) * d
                    R.append(res * 1e4 - COST)
                    day.append((T[k] + 9 * 3600000) // 86400000)
            R = np.array(R)
            if len(R) < 50:
                row.append("  -  ")
                continue
            ud, inv = np.unique(day, return_inverse=True)
            sm = np.bincount(inv, R)
            kk = np.bincount(inv)
            mu = R.mean()
            se = np.sqrt(((sm - mu * kk) ** 2).sum()) / len(R)
            row.append(f"{(R > 0).mean() * 100:3.0f}%/{mu:+5.1f}")
        print(f"  TP{tp:<5} " + "  ".join(f"{x:>8}" for x in row))
print("\n(表の見方: 勝率(費用後に正)/費用後の平均bp)")
