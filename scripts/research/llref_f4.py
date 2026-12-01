# 先行遅行の追試4: 1回の金額と影響。凍結した仕様の入り(同じ向きの最初の約定から約定の列を歩く)の不利な滑りを、金額ごとに測る
# integration/sizing.py の walk_fill_bp を使う。入りの片側のみ(出は同程度と仮定して2倍)
# 使い方: python llref_f4.py npzフォルダ 開始日 日数
import datetime as dt
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from fx_trader.integration.sizing import walk_fill_bp
from llref_lib import load_signals

F, START, NDAYS = sys.argv[1], dt.date.fromisoformat(sys.argv[2]), int(sys.argv[3])
SIZES = (20_000, 100_000, 300_000, 1_000_000)
res = {s: {sz: [] for sz in SIZES} for s in ("BTC", "ETH")}
first_notional = {s: [] for s in res}
df, bn, gb, gs = load_signals(F)
catch = df["dir"].values * (df.pw_bp.values - df.g_move.values)
os.makedirs("/tmp/llref_f4w", exist_ok=True)
for k in range(NDAYS):
    d = START + dt.timedelta(days=k)
    for sym in res:
        fn = f"/tmp/llref_f4w/g_{sym}_{d}.csv.gz"
        subprocess.run(
            [
                "curl",
                "-s",
                "-m",
                "300",
                "-A",
                "fx-trader-research",
                "-o",
                fn,
                f"https://api.coin.z.com/data/trades/{sym}_JPY/{d:%Y/%m}/{d:%Y%m%d}_{sym}_JPY.csv.gz",
            ],
            check=False,
        )
        g = pd.read_csv(fn)
        os.remove(fn)
        t = (pd.to_datetime(g["timestamp"]).astype("datetime64[ms]").astype("int64") / 1e3).values
        o = np.argsort(t, kind="stable")
        t, p, q, buy = (
            t[o],
            g.price.values[o].astype(float),
            g["size"].values[o].astype(float),
            (g.side.values[o] == "BUY"),
        )
        m = (df.date.values == str(d)) & (df.sym.values == sym) & (catch >= 2)
        last = -1e9
        for i in np.where(m)[0]:
            T = df.ts.values[i]
            if T - last < 36:
                continue
            want = df["dir"].values[i] > 0
            j = np.searchsorted(t, T + 1)
            while j < len(t) and buy[j] != want:
                j += 1
            if j >= len(t) or t[j] - (T + 1) > 5:
                continue
            last = T
            first_notional[sym].append(q[j] * p[j])
            for sz in SIZES:
                res[sym][sz].append(walk_fill_bp(t, p, q, buy, j, sz, walk_s=1.0))
for sym in res:
    n = len(first_notional[sym])
    fn_ = np.array(first_notional[sym])
    print(
        f"{sym}: 入りの最初の約定の金額の中央値 {np.median(fn_):,.0f}円、2万円以上の割合 {(fn_ >= 20000).mean():.1%}、取引{n}"
    )
    for sz in SIZES:
        a = np.array(res[sym][sz])
        print(
            f"   {sz:>9,}円: 入りの追加の滑り 平均{a.mean():+.2f}bp 中央値{np.median(a):+.2f}bp 90%点{np.quantile(a, 0.9):+.2f}bp(往復で約2倍)"
        )
