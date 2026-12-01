# 『今日勝つ確率』(P21)の評価: 統合の日損益に、Student-tの確率→較正(等温/Platt)→見送りを当てて測る
# 使い方: PYTHONPATH=src python dayprob_eval.py 出力JSON
# 指標(項9): Brier(基準との比)、ECE、較正の傾き、閾値別の日勝率・建てた日の割合・平均・最悪の日、前半後半
import json
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.day_prob import (
    calibration_metrics,
    raw_day_prob,
    skip_effect,
    walk_forward_calibrate,
)
from fx_trader.integration.market_context import align, rough_context
from fx_trader.integration.streams import (
    build_book,
    load_streams,
    regroup,
    streams_from_trades,
    with_context,
)

SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
bz = np.load(f"{SC}/scan/BTC.npz")
bd, blev, _ = rough_context(int(bz["t0"]), 300_000, bz["close"], bz["volume"])
out = {}
for tag, path, fee in (("ll6現物 手数料4", "tick/ll6_trades.csv", 4.0), ("ll6現物 手数料2", "tick/ll6_trades.csv", 2.0),
                       ("ll8レバ 手数料0", "tick/ll8_trades.csv", 0.0)):  # fmt: skip
    df = pd.read_csv(f"{SC}/{path}")
    df = df[df.lag == 1]
    ss = [
        streams_from_trades(f"ll:{s}", "leadlag", (g.ts_s * 1000).astype(np.int64), g.pnl_bp - fee)
        for s, g in df.groupby("sym")
    ]
    book = with_context(build_book(ss), bd, blev)  # 場面は btc3
    ctx = book.context
    for method in ("multi", "hier"):
        # 統合器の日損益は、見送り(評価モード)なしの『建てていたら』の損益を使う(日ごとの確率で見送りを別に測るため)
        pol = Policy(
            method=method,
            lookback_days=90,
            warmup_days=30,
            min_sharpe=0.05,
            max_weight=0.6,
            group_cap=0.8,
            abstain_lookback=10,
            abstain_floor_bp=-1e9,
        )
        r = run_combiner(book, pol)
        pnl = r.virtual
        act = book.active.any(1)
        y = np.where(act, (pnl > 0).astype(float), np.nan)
        for use_ctx in (False, True):
            p = raw_day_prob(pnl, act, ctx if use_ctx else None)
            for cal in ("none", "iso", "platt"):
                q = walk_forward_calibrate(p, y, cal)
                ev = slice(60, None)  # 較正の学習が始まった後だけを評価
                m = calibration_metrics(q[ev], y[ev])
                rows = skip_effect(pnl, act, q)
                key = f"{tag}|{method}|ctx={use_ctx}|{cal}"
                out[key] = {"cal": m, "skip": rows, "n_days": int(act.sum())}
                if m.get("n"):
                    s = {
                        f"{r['thr']}": (
                            r["days"],
                            round(r.get("win", 0) * 100),
                            round(r.get("mean_bp", 0), 1),
                        )
                        for r in rows
                        if r["days"] and r["thr"] in (0.0, 0.7, 0.8)
                    }
                    print(
                        f"{key}: n={m['n']} Brier{m['brier']:.3f}(基準{m['brier_base']:.3f}) ECE{m['ece']:.3f} 傾き{m['slope']:.2f} 閾値別(日数,勝率%,平均){s}",
                        flush=True,
                    )
                if cal == "iso" and not use_ctx:
                    # P29: 確率に比例した建玉(大きさ=max(0,2q-1))。見送り(0/1)と比べる
                    ok = act & np.isfinite(q)
                    size = np.where(ok, np.maximum(0.0, 2 * q - 1), 0.0)
                    sp = pnl * size
                    on = ok & (size > 0)
                    if on.sum() > 10:
                        out[key]["sized"] = {"days": int(on.sum()), "win": float((sp[on] > 0).mean()), "mean_bp": float(sp[on].mean()), "sharpe": float(sp[on].mean() / (sp[on].std() + 1e-9)), "worst_bp": float(sp[on].min()), "unit_sharpe": float(pnl[ok].mean() / (pnl[ok].std() + 1e-9)), "unit_win": float((pnl[ok] > 0).mean())}  # fmt: skip
                        print(
                            "  P29 比例建玉:",
                            {k: round(v, 3) for k, v in out[key]["sized"].items()},
                            flush=True,
                        )
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1, default=float)
