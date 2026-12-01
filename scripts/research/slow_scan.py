# ruff: noqa: E501
# 遅延に強い先行遅行の取引の走査: 先行元の合図(窓W・絶対量A)×入りの遅れ×保有の組を、全追随側で再現し、日ごと・組ごとに(取引数, 粗利の合計bp)を保存する
# 手数料・入りの不利は後から引く(日ごとの粗利合計 - 取引数×(2×手数料+不利))。粗利は約定価格(スプレッド込み)で、手数料を含まない
# 使い方: nice -n 10 python slow_scan.py npzフォルダ 出力pickle
import os
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_lib as sl  # noqa: E402

LEADS = ["bs_BTC", "bs_ETH", "mkt", "comp_BTC", "own"]
WS = [10, 30, 60]
AS = [5, 10, 20]
ZM = 2.5
DELAYS = [1, 3, 5, 10]
HOLDS = [30, 120, 300]


# {
#   "責務": {"scan_day": "1日分の全組の取引を再現し、組ごと・取引日ごとに(取引数, 粗利合計)を返す"},
#   "引数": {"path": "日のnpz"},
#   "戻り値": "{(先行元,W,A,遅れ,保有,銘柄,種別): {取引日: [取引数, 粗利合計]}}"
# }
def scan_day(path):
    day = sl.Day(path)
    out = {}
    for ld in LEADS:
        for w in WS:
            for a in AS:
                for dl in DELAYS:
                    for hd in HOLDS:
                        gap = w + dl + hd + 5
                        cache = {}
                        for (sym, kind), g in day.gmo.items():
                            name = f"bs_{sym}" if ld == "own" else ld
                            if name not in day.lead or len(g[0]) < 30:
                                continue
                            if name not in cache:
                                cache[name] = sl.make_signals(day.lead[name], w, a, ZM, gap)
                            si, dr, _, _ = cache[name]
                            tin, pnl, _, _, _ = sl.simulate_follow(day.t0, si, dr, g, dl, hd)
                            if len(tin) == 0:
                                continue
                            di = sl.day_index(tin)
                            rec = {}
                            for d, v in zip(di, pnl):
                                r = rec.setdefault(int(d), [0, 0.0])
                                r[0] += 1
                                r[1] += float(v)
                            out[(ld, w, a, dl, hd, sym, kind)] = rec
    return out


if __name__ == "__main__":
    folder, outp = sys.argv[1], sys.argv[2]
    cache = pickle.load(open(outp, "rb")) if os.path.exists(outp) else {}
    for d in sl.list_days(folder):
        if d in cache:
            continue
        cache[d] = scan_day(f"{folder}/{d}.npz")
        pickle.dump(cache, open(outp + ".tmp", "wb"))
        os.replace(outp + ".tmp", outp)
        print("ok", d, flush=True)
