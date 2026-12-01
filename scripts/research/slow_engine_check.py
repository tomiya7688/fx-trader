# ruff: noqa: E501
# 判断部品(strategies/slow_leadlag_engine.py)が、実データの1日で研究の一括計算(slow_lib)と同じ取引を出すことの確認
# 使い方: python slow_engine_check.py npzのパス 先行元(mkt|bs_BTC|bs_ETH) 銘柄 種別(JPY|S) W A 遅れ 保有
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import slow_lib as sl  # noqa: E402
from fx_trader.strategies.slow_leadlag_engine import SlowLeadLagEngine, SlowSettings  # noqa: E402

if __name__ == "__main__":
    path, ld, sym, kind = sys.argv[1:5]
    w, a, dl, hd = int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8])
    day = sl.Day(path)
    srcs = ("bs_BTC", "bs_ETH") if ld == "mkt" else (ld,)
    st = SlowSettings(
        sources=srcs, window=w, abs_bp=a, z_mult=2.5, delay=dl, hold=hd, max_wait=30.0
    )
    eng = SlowLeadLagEngine(st)
    t, p, s, q = day.gmo[(sym, kind)]
    # 先行元は1秒の値を、その秒の中ほどの約定として流す(秒の最後の価格と同じ)
    ev = []
    for k in srcs:
        g = day.lead[k]
        for i in range(86400):
            ev.append((day.t0 + i + 0.5, 0, k, float(np.exp(g[i] / 1e4) * 100.0)))
    for i in range(len(t)):
        ev.append((float(t[i]), 1, "", (float(p[i]), int(s[i]))))
    ev.sort(key=lambda e: (e[0], e[1]))
    for ts, kind_, k, v in ev:
        if kind_ == 0:
            eng.on_lead(ts, v, k)
        else:
            eng.on_gmo(ts, v[0], v[1])
    gap = w + dl + hd + 5
    si, dr, _, _ = sl.make_signals(day.lead[ld], w, a, 2.5, gap)
    tin, pnl, _, _, _ = sl.simulate_follow(day.t0, si, dr, day.gmo[(sym, kind)], dl, hd, 30.0)
    et = np.array([x.entry.ts for x in eng.trades])
    ep = np.array([x.pnl_bp for x in eng.trades])
    print("engine", len(eng.trades), "batch", len(tin))
    n = min(len(et), len(tin))
    if n:
        print(
            "max |dt|",
            float(np.max(np.abs(et[:n] - tin[:n]))),
            "max |dpnl|",
            float(np.max(np.abs(ep[:n] - pnl[:n]))),
        )
    if n:
        for i in range(min(n, 40)):
            if abs(et[i] - tin[i]) > 1e-6:
                print(
                    "first mismatch at",
                    i,
                    et[max(i - 1, 0) : i + 2],
                    tin[max(i - 1, 0) : i + 2],
                    "sig times",
                    (day.t0 + si[:8]),
                )
                break
        print(
            "first signals (rel s)",
            si[:6],
            "engine entry rel",
            (et[:6] - day.t0).round(1),
            "batch entry rel",
            (tin[:6] - day.t0).round(1),
        )
