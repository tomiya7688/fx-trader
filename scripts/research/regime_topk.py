# 場面つきの上位k追従: 前日の変動の場面(未来を使わない)ごとに、同じ場面だった過去の日の成績で上位k本を選ぶ
# 使い方: python regime_topk.py 流れCSV [lookback] [k]
import glob
import sys
from pathlib import Path

import numpy as np

from fx_trader.integration.streams import build_book, load_streams


# {
#   "責務": {"prev_vol_regime": "BTCの1秒集計から、前日の変動の場面(0低/1中/2高)を、その日の分としてずらして返す。分位は過去だけで決める"},
#   "引数": {"days": "日の番号の配列"},
#   "戻り値": {"label": "日ごとの場面(未知は-1)"}
# }
def prev_vol_regime(days):
    vol = {}
    for f in sorted(glob.glob("data/ticks1s/gmo_BTC_JPY/2025-*.npz")):
        d = np.load(f)
        t = d["t"]
        p = np.where(d["buy_last"] > 0, d["buy_last"], d["sell_last"]).astype(float)
        day = (t // 86400).astype(int)
        for k in np.unique(day):
            pp = p[day == k]
            pp = pp[pp > 0]
            if len(pp) > 100:
                r = np.diff(np.log(pp))
                vol[k] = r.std() * np.sqrt(len(r))
    lab = np.full(len(days), -1)
    hist = []
    for i, dd in enumerate(days):
        if dd - 1 in vol:
            v = vol[dd - 1]
            if len(hist) >= 30:
                q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
                lab[i] = 0 if v < q1 else (1 if v < q2 else 2)
            hist.append(v)
    return lab


def run(book, lab, lb, k, warm=30, cond=True):
    T, n = book.pnl.shape
    out = np.zeros(T)
    ok = np.zeros(T, bool)
    for t in range(warm, T):
        lo = max(0, t - lb)
        idx = np.arange(lo, t)
        if cond and lab[t] >= 0:
            idx = idx[lab[idx] == lab[t]]
        if len(idx) < 12:
            idx = np.arange(lo, t)
        x, a = book.pnl[idx], book.active[idx]
        cnt = a.sum(0)
        mu = np.where(cnt > 0, (x * a).sum(0) / np.maximum(cnt, 1), 0)
        sd = (
            np.sqrt(np.where(cnt > 1, ((x - mu) ** 2 * a).sum(0) / np.maximum(cnt - 1, 1), 1e9))
            + 1e-9
        )
        s = np.where(cnt >= 8, mu / sd, -9)
        top = np.argsort(-s)[:k]
        top = [i for i in top if s[i] > 0 and book.active[t, i]]
        if top:
            out[t] = book.pnl[t, top].mean()
            ok[t] = True
    return out, ok


if __name__ == "__main__":
    book = build_book(load_streams(Path(sys.argv[1])))
    lb = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    lab = prev_vol_regime(book.days)
    for cond in (False, True):
        o, ok = run(book, lab, lb, k, cond=cond)
        print(
            "場面つき" if cond else "場面なし",
            "日勝率 %.1f%% 稼働%d日 平均%.1fbp"
            % ((o[ok] > 0).mean() * 100, ok.sum(), o[ok].mean()),
        )
