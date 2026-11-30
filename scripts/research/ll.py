# Binance(約定)→GMO(約定)の秒単位の先行遅行。実際に取引できるかを、遅れLの秒を入れて見る
import io
import zipfile

import numpy as np
import pandas as pd

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/tick/"


def sec_series(df_ts_s, price, t0, n):
    idx = (df_ts_s - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    idx = idx[ok]
    p = price[ok]
    s = np.full(n, np.nan)
    s[idx] = p  # 同じ秒は最後の値(順に並んでいる前提)
    return pd.Series(s).ffill().values


res = {}
for sym in ("BTC", "ETH", "SOL"):
    G = []
    Bn = []
    for d in range(1, 8):
        g = pd.read_csv(D + f"gmo_{sym}_0{d}.csv.gz")
        g["t"] = (
            pd.to_datetime(g["timestamp"]).dt.floor("ms").astype("datetime64[ms]").astype("int64")
            / 1e3
        )
        G.append(g[["t", "price"]])
        b = pd.read_csv(
            io.BytesIO(
                zipfile.ZipFile(D + f"bn_{sym}_0{d}.zip").read(
                    f"{sym}USDT-aggTrades-2025-06-0{d}.csv"
                )
            ),
            header=None,
        )
        b["t"] = b[5] / 1e6
        Bn.append(b[["t", 1]].rename(columns={1: "price"}))
    g = pd.concat(G)
    b = pd.concat(Bn)
    t0 = int(max(g.t.min(), b.t.min())) + 1
    t1 = int(min(g.t.max(), b.t.max())) - 1
    n = t1 - t0
    gp = np.log(sec_series(g.t.values, g.price.values, t0, n))
    bp = np.log(sec_series(b.t.values, b.price.values, t0, n))
    # 為替(円/ドル)の差は秒の動きでは無視できる。水準を引いて、動きだけ見る
    ok0 = np.isfinite(gp) & np.isfinite(bp)
    gtrade = np.zeros(n, bool)
    gtrade[(g.t.values[(g.t.values >= t0) & (g.t.values < t1)] - t0).astype(int)] = True
    r = lambda x, k: np.r_[np.full(k, np.nan), x[k:] - x[:-k]]
    print(
        f"\n=== {sym}: {n}秒 GMO約定数/日 {len(g) / 7:.0f} Binance約定数/日 {len(b) / 7:.0f} 取引のあった秒の割合(GMO){gtrade.mean():.3f}"
    )
    # 1秒の動きの相関(Binanceが先、GMOが遅れてk秒後)
    rb = r(bp, 1)
    rg = r(gp, 1)
    line = []
    for k in (0, 1, 2, 3, 5, 10, 20, 30):
        x = rb[: n - k] if k else rb
        y = rg[k:]
        m = np.isfinite(x) & np.isfinite(y)
        line.append(f"k={k}s:{np.corrcoef(x[m], y[m])[0, 1]:+.3f}")
    print("1秒の動きの相関 Binance(t)→GMO(t+k): " + " ".join(line))
    # 取引のシミュレーション
    for w in (3, 10):
        pw = r(bp, w)
        sd = np.nanstd(pw)
        for thr in (1.0, 2.0, 3.0):
            line = []
            for L in (1, 2, 3, 5):
                for hold in (10, 30):
                    sig = np.where(np.abs(pw) > thr * sd, np.sign(pw), 0)
                    idx = np.arange(w + 1, n - L - hold - 1)
                    # 重ならないよう、直前hold秒に建てていない場所だけ
                    take = []
                    last = -(10**9)
                    for i in idx[sig[idx] != 0]:
                        if i - last >= hold + L:
                            take.append(i)
                            last = i
                    take = np.array(take, int)
                    if len(take) < 30:
                        continue
                    e = take + L
                    x = e + hold
                    # 建てる時点で、GMOがまだ動いていない(Binanceの動きの半分以上が未反映)場合だけが「遅れ」。GMOの直近w秒の動きが小さい
                    g_ = (gp[x] - gp[e]) * sig[take] * 1e4
                    line.append(
                        f"L{L}s 保有{hold}s: n={len(g_)} {g_.mean():+.2f}bp 勝率{(g_ > 0).mean():.3f}"
                    )
            if line:
                print(f"  窓{w}s 閾値{thr}σ({sd * 1e4:.1f}bp): " + " | ".join(line))
