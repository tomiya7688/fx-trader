# ruff: noqa: E501
# 開発期間で構成を選ぶ(複数指標の順位平均)。入りの遅れ5秒と10秒の両方で費用後の1回の損益が残り、稼働日の日勝率の下限・日シャープ・最悪の日・前半後半の一致・稼働日の割合を並べて順位を平均する
# 使い方: python slow_select.py scan.pickle 開始日 終了日 [最小の1回bp]
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_eval as ev  # noqa: E402

if __name__ == "__main__":
    cache = pickle.load(open(sys.argv[1], "rb"))
    d0, d1 = sys.argv[2], sys.argv[3]
    minper = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
    dates = [d for d in sorted(cache) if d0 <= d <= d1]
    days = ev.trading_days(cache, dates)
    cfgs = sorted({k[:5] for d in dates for k in cache[d]})
    by = {}
    for cfg in cfgs:
        for sn, fs in ev.SETS.items():
            by.setdefault((cfg[0], cfg[1], cfg[2], cfg[4], sn), {})[cfg[3]] = ev.metrics(
                ev.stream(cache, dates, cfg, fs), days
            )
    rows = []
    for k, dm in by.items():
        if not all(d in dm for d in (3, 5, 10)):
            continue
        m5, m10 = dm[5], dm[10]
        if m5["n"] < 40 or m10["n"] < 40:
            continue
        rows.append((k, dm))
    print(f"{len(dates)}日 {len(days)}取引日、構成×集合 {len(by)}、40取引以上 {len(rows)}")
    ok = [(k, dm) for k, dm in rows if dm[5]["per"] >= minper and dm[10]["per"] >= minper]
    print(f"遅れ5秒と10秒の両方で1回{minper}bp以上: {len(ok)}")
    if not ok:
        ok = sorted(rows, key=lambda x: -min(x[1][5]["per"], x[1][10]["per"]))[:15]
        print("該当なし。両方の最小が大きい上位15を表示")
    cols = [
        lambda dm: min(dm[5]["per"], dm[10]["per"]),
        lambda dm: dm[5]["lo_a"],
        lambda dm: dm[5]["sharpe"],
        lambda dm: dm[5]["worst"],
        lambda dm: min(dm[5]["h1"], dm[5]["h2"]),
        lambda dm: dm[5]["active"],
    ]
    rk = np.zeros(len(ok))
    for c in cols:
        v = np.array([c(dm) for _, dm in ok])
        rk += np.argsort(np.argsort(-v))
    order = np.argsort(rk)
    print(
        "| 先行元 | W | A | 保有 | 集合 | 遅れ3の1回 | 遅れ5の1回 | 遅れ10の1回 | 取引/日 | 稼働日率 | 稼働日勝率 | 下限 | 日シャープ | 最悪の日 | 前半 | 後半 | 順位平均 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i in order[:20]:
        k, dm = ok[i]
        m = dm[5]
        print(
            f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {dm[3]['per']:.1f} | {m['per']:.1f} | {dm[10]['per']:.1f} | {m['tpd']:.1f} | {m['active'] * 100:.0f}% | {m['daywin_a'] * 100:.0f}% | {m['lo_a'] * 100:.0f}% | {m['sharpe']:.2f} | {m['worst']:.0f} | {m['h1'] * 100:.0f}% | {m['h2'] * 100:.0f}% | {rk[i] / len(cols):.0f} |"
        )
