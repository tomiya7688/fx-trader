# ruff: noqa: E501
# 遅れの幅の表(設計書用の短い版): 先行元ごとに、追随側の銘柄の同時β・遅れ別の純応答・5割/9割到達秒・HY半減を並べる
# 使い方: python slow_report_short.py xcorr.pickle 先行元 種別(JPY|S) [開始日 終了日]
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_lib as sl  # noqa: E402
from slow_report_xcorr import collect, lag_beta, reach_time  # noqa: E402

if __name__ == "__main__":
    cache = pickle.load(open(sys.argv[1], "rb"))
    ld, kind = sys.argv[2], sys.argv[3]
    days = sorted(cache)
    if len(sys.argv) > 5:
        days = [d for d in days if sys.argv[4] <= d <= sys.argv[5]]
    agg = collect(cache, days)
    rows = []
    for (lead, sym, k), a in agg.items():
        if k != kind or not (lead == ld or (ld == "own" and lead == f"bs_{sym}")):
            continue
        b, _ = lag_beta(a["reg"].sum(1))
        s = a["stat"].sum(1)
        hy = a["hy"] / len(a["byday"]) if a["hy"] is not None else None
        hh = "-"
        if hy is not None:
            below = [lg for lg, v in zip(sl.HY_LAGS, hy) if v < 0.5 * hy[0]]
            hh = str(below[0]) if below else ">300"
        i = {h: j for j, h in enumerate(sl.CUM_H)}
        rows.append(
            (
                a["n"] / len(a["byday"]),
                sym,
                s[0, 0] / s[0, 1],
                b[i[5]],
                b[i[30]],
                b[i[60]],
                b[i[300]],
                reach_time(b, 0.5),
                reach_time(b, 0.9),
                hh,
            )
        )
    rows.sort(key=lambda r: -r[0])
    print(f"先行元 {ld}・追随 {kind}、{len(days)}日 ({days[0]}〜{days[-1]})")
    print(
        "| 追随 | 約定/日 | 同時β | β5秒 | β30秒 | β60秒 | β300秒 | 5割到達(秒) | 9割到達(秒) | HY半減(秒) |\n|---|---|---|---|---|---|---|---|---|---|"
    )
    for r in rows:
        f = lambda x: "-" if not np.isfinite(x) else f"{x:.0f}"  # noqa: E731
        print(
            f"| {r[1]} | {r[0]:.0f} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | {f(r[7])} | {f(r[8])} | {r[9]} |"
        )
