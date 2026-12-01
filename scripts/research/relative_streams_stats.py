# ruff: noqa: E501
# {
#   "責務": {"relative_streams_stats": "流れのCSVの各流れを、全期間・前半・後半・直近の窓で並べて表にする(日勝率・日シャープ・平均bp・補正後p)"},
#   "補足": ["使い方: relative_streams_stats.py CSV...", "日の番号は取引日。窓の判定は流れ自身の稼働日の並びで行う"]
# }
import sys
from pathlib import Path

import numpy as np

from fx_trader.integration.streams import load_streams
from fx_trader.relative.evaluate import stream_report

if __name__ == "__main__":
    ss = [s for f in sys.argv[1:] for s in load_streams(Path(f))]
    n = len(ss)
    print(
        "| 流れ | 稼働日 | 日勝率 | 日シャープ | 平均bp/日 | 前半/後半の日勝率 | 前半/後半の平均bp | 直近90/180/365日の日勝率 | 補正後p |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in ss:
        r = stream_report(s.days, s.pnl_bp, np.ones(len(s.days), dtype=bool), n)
        a, f, g = r["all"], r["first"], r["second"]
        rec = "/".join(
            f"{r[k]['win_rate'] * 100:.0f}%" if r[k] else "-" for k in ("r90", "r180", "r365")
        )
        print(
            f"| {s.name} | {a['days']} | {a['win_rate'] * 100:.1f}% | {a['sharpe']:+.3f} | {a['mean_bp']:+.2f} | {f['win_rate'] * 100:.0f}%/{g['win_rate'] * 100:.0f}% | {f['mean_bp']:+.1f}/{g['mean_bp']:+.1f} | {rec} | {r['p_bonf']:.2g} |"
        )
