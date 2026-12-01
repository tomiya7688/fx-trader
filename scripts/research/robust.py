# 歩進の予測の頑健性: 年別、銘柄別、荒れた日を除く、日ごとのブートストラップの信頼区間
import sys

import numpy as np

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
kind = sys.argv[1]
COST = 2.0 if kind == "cr" else 1.0
rng = np.random.default_rng(0)
for h in (12, 48):
    try:
        z = np.load(D + f"pred_{kind}_{h}.npz", allow_pickle=True)
    except Exception:
        continue
    Y, T, S = z["Y"], z["T"], z["S"]
    for name in ("logit", "gbm", "avg"):
        p = (z["logit"] + z["gbm"]) / 2 if name == "avg" else z[name]
        ok = np.isfinite(p)
        y = Y[ok] * 1e4
        t = T[ok]
        s = S[ok]
        p = p[ok]
        conf = np.abs(p - 0.5)
        sg = np.where(p > 0.5, 1, -1)
        yr = (t // (86400000 * 365.25) + 1970).astype(int)
        day = (t + 9 * 3600000) // 86400000
        print(f"\n===== {kind} 先{h * 5}分 {name} 検証{ok.sum()}件")
        for cov in (0.10, 0.05):
            thr = np.quantile(conf, 1 - cov)
            m = conf >= thr
            net = y[m] * sg[m] - COST
            # 年別
            ys = " ".join(
                f"{yy}:{net[yr[m] == yy].mean():+.1f}(n{(yr[m] == yy).sum()})"
                for yy in sorted(set(yr[m]))
            )
            ss = " ".join(f"{q}:{net[s[m] == q].mean():+.1f}" for q in sorted(set(s[m])))
            # 荒れた日(その日の絶対リターンの大きい上位2%の日)を除く
            ad = np.abs(y)
            dm = {}
            ud, inv = np.unique(day, return_inverse=True)
            dayabs = np.bincount(inv, ad) / np.bincount(inv)
            cut = np.quantile(dayabs, 0.98)
            calm = dayabs[inv] < cut
            net_calm = (y[m] * sg[m] - COST)[calm[m]]
            # 日ごとのブートストラップ
            ud2, inv2 = np.unique(day[m], return_inverse=True)
            sums = np.bincount(inv2, net)
            cnt = np.bincount(inv2)
            bs = []
            for _ in range(2000):
                k = rng.integers(0, len(ud2), len(ud2))
                bs.append(sums[k].sum() / cnt[k].sum())
            lo, hi = np.quantile(bs, [0.025, 0.975])
            acc = (y[m] * sg[m] > 0).mean()
            print(
                f" 上位{cov:.0%}: n={m.sum()} 正解率{acc:.3f} 費用後{net.mean():+.2f}bp 95%区間[{lo:+.2f},{hi:+.2f}] 荒れた日を除く{net_calm.mean():+.2f}bp(n{len(net_calm)})"
            )
            print(f"   年別 {ys}")
            print(f"   銘柄別 {ss}")
