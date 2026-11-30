# 日足の外部市場から、日本の取引時間(東京の寄りから引け)と為替の翌日を予想できるかの走査
import os
import sqlite3
from datetime import UTC, datetime

import numpy as np
from scipy.stats import spearmanr

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
c = sqlite3.connect("/home/user/fx-trader/data/yahoo_aux.sqlite3")


def daily(sym):
    rows = c.execute(
        "select start_ms,open,close from bars where source='yahoo_1d' and symbol=? order by start_ms",
        (sym,),
    ).fetchall()
    d = {}
    for ms, o, cl in rows:
        k = datetime.fromtimestamp(ms / 1000, UTC).date().toordinal()
        d[k] = (float(o), float(cl))
    return d


S = {
    s: daily(s)
    for s in [
        "^GSPC",
        "^IXIC",
        "^N225",
        "^VIX",
        "^TNX",
        "DX-Y.NYB",
        "GC=F",
        "CL=F",
        "1321.T",
        "1306.T",
        "7203.T",
        "8306.T",
    ]
}
days = sorted(set(S["^N225"]))


def ret_on(sym, day, lag_ok):  # 日dayまでに確定している直近のclose-to-close
    d = S[sym]
    ks = [k for k in range(day - lag_ok, day - lag_ok - 6, -1) if k in d]
    if len(ks) < 1:
        return np.nan
    k = ks[0]
    prev = [p for p in range(k - 1, k - 7, -1) if p in d]
    return np.log(d[k][1] / d[prev[0]][1]) if prev else np.nan


def level_chg(sym, day, lag):
    return ret_on(sym, day, lag)


rows = []
for day in days:
    if day not in S["1321.T"] and day not in S["^N225"]:
        continue
    f = {
        "gspc": ret_on("^GSPC", day, 1),
        "ixic": ret_on("^IXIC", day, 1),
        "vix": ret_on("^VIX", day, 1),
        "tnx": ret_on("^TNX", day, 1),
        "dxy": ret_on("DX-Y.NYB", day, 2),
        "gold": ret_on("GC=F", day, 2),
        "oil": ret_on("CL=F", day, 2),
        "n225_prev": ret_on("^N225", day, 1),
    }
    o, cl = S["^N225"][day]
    y_n225 = np.log(cl / o)
    y_etf = np.log(S["1321.T"][day][1] / S["1321.T"][day][0]) if day in S["1321.T"] else np.nan
    rows.append((day, f, y_n225, y_etf))
day = np.array([r[0] for r in rows])
yn = np.array([r[2] for r in rows])
ye = np.array([r[3] for r in rows])
names = list(rows[0][1])
X = np.array([[r[1][k] for k in names] for r in rows])
yr = np.array([datetime.fromordinal(int(d)).year for d in day])
print(
    "標本",
    len(day),
    "日 期間",
    datetime.fromordinal(int(day[0])).date(),
    datetime.fromordinal(int(day[-1])).date(),
)
print(
    "\n=== A. 前夜までの外部市場の動き → 東京の当日の寄りから引けまでの動き(日経平均、費用前) ==="
)
mid = np.median(day)


def report(x, y, label):
    out = []
    for sel in (day < mid, day >= mid):
        m = sel & np.isfinite(x) & np.isfinite(y)
        if m.sum() < 60:
            out.append("標本不足")
            continue
        ic = spearmanr(x[m], y[m])[0]
        q1, q2 = np.nanquantile(x[m], [1 / 3, 2 / 3])
        hi = y[m][x[m] >= q2].mean() * 1e4
        lo = y[m][x[m] <= q1].mean() * 1e4
        # 符号だけの戦略: 前夜が上がったら買い、下がったら売り
        s = np.sign(x[m]) * y[m] * 1e4
        t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
        out.append(
            f"IC{ic:+.3f} 上位{hi:+5.1f} 下位{lo:+5.1f}bp 符号戦略{s.mean():+5.1f}bp(t{t:+.1f},n{m.sum()})"
        )
    print(f"{label:12s} 前半 {out[0]} | 後半 {out[1]}")


for j, n in enumerate(names):
    report(X[:, j], yn, "N225 " + n)
print("\n=== B. 同じ特徴 → 1321.T(日経平均ETF、寄りから引け、2021-12〜) ===")
for j, n in enumerate(names):
    report(X[:, j], ye, "1321 " + n)
print("\n=== C. 年別: 米国株(S&P500)の前夜の符号 → 日経の寄りから引け(bp、符号戦略) ===")
j = names.index("gspc")
for y in sorted(set(yr)):
    m = (yr == y) & np.isfinite(X[:, j]) & np.isfinite(yn)
    s = np.sign(X[m, j]) * yn[m] * 1e4
    print(f"{y} {s.mean():+6.1f}bp (n={m.sum()})", end=" |")
print("\n\n=== D. 為替(USD_JPY、日本時間7時から翌7時)の翌日 ← 前夜までの外部市場 ===")
if os.path.exists(D + "USD_JPY.npz"):
    z = np.load(D + "USD_JPY.npz")
    t0 = int(z["t0"])
    lc = np.log(z["close"])

    def at(dayord, hour_jst):
        ms = (
            (datetime.fromordinal(int(dayord)).replace(tzinfo=UTC).timestamp() * 1000)
            - 9 * 3600000
            + hour_jst * 3600000
        )
        i = int((ms - t0) // 300000)
        return lc[i] if 0 <= i < len(lc) else np.nan

    fy = np.array([at(d + 1, 7) - at(d, 7) for d in day])
    for j, n in enumerate(names):
        report(X[:, j], fy, "USDJPY " + n)
print("=== 完了 ===")
