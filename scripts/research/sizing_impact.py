# 容量と市場の影響の測定: 先行遅行の取引(ll8)の約定時点で、GMOの約定の列を歩いて、建玉の大きさ別の滑りを測る
# 使い方: python sizing_impact.py ll8_trades.csv 出力CSV [作業フォルダ]
# 方式: 入る価格の約定から、同じ側の約定を時刻順に歩き、大きさが約定の数量を超えたら次の約定の価格で埋める。
#       約定の列が尽きた分は、尽きた分の倍数ごとに TAIL_BP の追加の滑りを足す(仮定)。1日分ずつ取って捨てる。
import io
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.sizing import GRID_JPY, walk_fill_bp

SRC, OUT = sys.argv[1], sys.argv[2]
WORK = sys.argv[3] if len(sys.argv) > 3 else "/tmp/szw"
WALKS = (1.0, 5.0)  # 歩く時間の幅(秒)。短い幅は厚みを少なく見積もる
os.makedirs(WORK, exist_ok=True)


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 500:
        return True
    subprocess.run(
        ["curl", "-s", "-m", "180", "-A", "fx-trader-research", "-o", path, url], check=False
    )
    return os.path.exists(path) and os.path.getsize(path) > 500


def load(sym, fd):
    p = f"{WORK}/g_{sym}_{fd:%Y%m%d}.csv.gz"
    u = f"https://api.coin.z.com/data/trades/{sym}_JPY/{fd:%Y/%m}/{fd:%Y%m%d}_{sym}_JPY.csv.gz"
    if not fetch(u, p):
        return None
    g = pd.read_csv(p)
    os.remove(p)
    t = pd.to_datetime(g["timestamp"]).dt.floor("ms").astype("datetime64[ms]").astype("int64") / 1e3
    return (
        pd.DataFrame(
            {
                "t": t,
                "buy": (g["side"] == "BUY").values,
                "q": g["size"].astype(float),
                "p": g["price"].astype(float),
            }
        )
        .sort_values("t", kind="stable")
        .reset_index(drop=True)
    )


def find(g, side_buy, price, lo, hi):
    """時刻[lo,hi]で、側と価格が一致する最初の約定の番号。なければ-1"""
    a = np.searchsorted(g.t.values, lo)
    b = np.searchsorted(g.t.values, hi)
    sub = g.iloc[a:b]
    hit = sub[(sub.buy.values == side_buy) & (np.abs(sub.p.values - price) < 1e-6)]
    return int(hit.index[0]) if len(hit) else -1


def prior_qty_jpy(g, k, sec=3.0):
    """入る約定の直前sec秒の、同じ側の約定量(円)"""
    t0 = g.t.values[k]
    a = np.searchsorted(g.t.values, t0 - sec)
    sub = g.iloc[a:k]
    sub = sub[sub.buy.values == g.buy.values[k]]
    return float((sub.q * sub.p).sum())


def main():
    d = pd.read_csv(SRC)
    d["fd"] = pd.to_datetime((d.ts_s + 3 * 3600) // 86400 * 86400, unit="s").dt.date
    rows, miss = [], 0
    for (sym, fd), part in d.groupby(["sym", "fd"]):
        g = load(sym, fd)
        if g is None:
            miss += len(part)
            continue
        for r in part.itertuples():
            ent = ext = -1
            for side_buy in (True, False):
                e = find(g, side_buy, r.entry_px, r.ts_s - 36, r.ts_s - 29)
                x = find(g, not side_buy, r.exit_px, r.ts_s - 0.6, r.ts_s + 0.6)
                if e < 0 or x < 0:
                    continue
                sgn = 1 if side_buy else -1
                if abs(np.log(r.exit_px / r.entry_px) * sgn * 1e4 - r.pnl_bp) < 0.02:
                    ent, ext, buy = e, x, side_buy
                    break
            if ent < 0:
                miss += 1
                continue
            row = {
                "sym": sym,
                "lag": r.lag,
                "ts_s": r.ts_s,
                "pnl_bp": r.pnl_bp,
                "z": r.z,
                "buy": int(buy),
                "entry_px": r.entry_px,
                "q_entry_jpy": g.q.values[ent] * g.p.values[ent],
                "prior3s_jpy": prior_qty_jpy(g, ent),
            }
            for w in WALKS:
                for n in GRID_JPY:
                    se = walk_fill_bp(g.t.values, g.p.values, g.q.values, g.buy.values, ent, n, w)
                    sx = walk_fill_bp(g.t.values, g.p.values, g.q.values, g.buy.values, ext, n, w)
                    row[f"slip_w{int(w)}_{int(n)}"] = se + sx
            rows.append(row)
        print(sym, fd, len(part), flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("一致", len(rows), "不一致", miss)


main()
