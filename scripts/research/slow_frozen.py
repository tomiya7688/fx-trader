# ruff: noqa: E501
# 凍結した仕様の測定: 別の期間の日ごとのnpzに、同じ仕様を適用し、追加の遅延・入りの不利・金額・手数料の感度を測る。日損益の流れをCSV(integration/streams.py の save_streams)にも出す
# 使い方: nice -n 10 python slow_frozen.py spec.json npzフォルダ 開始日 終了日 出力のtrades.pkl
# spec.json: {"name":..., "lead":"mkt|bs_BTC|bs_ETH|comp_BTC|own", "w":30, "a":10, "zm":2.5, "delay":5, "hold":120, "set":[["XRP","JPY"],...], "catch": 追随残量の下限bp(省略可)}
import json
import os
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import slow_lib as sl  # noqa: E402
from fx_trader.integration.sizing import walk_fill_bp  # noqa: E402

EXTRA = [0.0, 0.5, 1.0, 2.0, 5.0]  # 追加の遅延(秒)
NOTIONALS = [20_000, 50_000, 100_000]  # 金額(円)


# {
#   "責務": {"run_day": "1日分の凍結した仕様の取引を、追加の遅延ごとに再現し、取引ごとの粗利と、金額ごとの滑り(入り+出、bp)を返す"},
#   "引数": {"day": "Day", "spec": "仕様の辞書"},
#   "戻り値": "行(辞書)の一覧: extra, sym, kind, ts, gross, slip{金額: bp}"
# }
def run_day(day, spec):
    rows = []
    w, a, zm, hold = spec["w"], spec["a"], spec.get("zm", 2.5), spec["hold"]
    base = spec["delay"]
    cache = {}
    for sym, kind in spec["set"]:
        g = day.gmo.get((sym, kind))
        name = f"bs_{sym}" if spec["lead"] == "own" else spec["lead"]
        if g is None or len(g[0]) < 30 or name not in day.lead:
            continue
        for ex in EXTRA:
            gap = w + base + 5 + hold  # 重なりの間隔は追加の遅延によらず固定(同じ合図の列で比べる)
            if (name, gap) not in cache:
                cache[(name, gap)] = sl.make_signals(day.lead[name], w, a, zm, gap)
            si, dr, mv, _ = cache[(name, gap)]
            if spec.get("catch") is not None and len(
                si
            ):  # 追随残量: 先行元の窓の動きから、追随側が同じ窓で既に動いた量を引く(有利な向き)
                lpf = np.log(g[1]) * 1e4
                x0 = day.t0 + si + 1.0
                f_now = sl.last_price_at(g[0], lpf, x0)
                f_prev = sl.last_price_at(g[0], lpf, x0 - w)
                keep = dr * (mv - (f_now - f_prev)) >= spec["catch"]
                si, dr = si[keep], dr[keep]
            tin, pnl, ii, ei, xi = sl.simulate_follow(day.t0, si, dr, g, base + ex, hold)
            t, p, s, q = g
            buy = s > 0
            for n in range(len(tin)):
                sl_in = {}
                if ex == 0.0:  # 金額の滑りは追加の遅延0でだけ測る(重いので)
                    for nt in NOTIONALS:
                        sl_in[nt] = walk_fill_bp(t, p, q, buy, int(ei[n]), nt) + walk_fill_bp(
                            t, p, q, buy, int(xi[n]), nt
                        )
                rows.append(
                    dict(
                        extra=ex,
                        sym=sym,
                        kind=kind,
                        ts=float(tin[n]),
                        gross=float(pnl[n]),
                        slip=sl_in,
                        z=float(abs(0)),
                    )
                )
    return rows


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    folder, d0, d1, outp = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    cache = pickle.load(open(outp, "rb")) if os.path.exists(outp) else {}
    for d in sl.list_days(folder):
        if not (d0 <= d <= d1) or d in cache:
            continue
        cache[d] = run_day(sl.Day(f"{folder}/{d}.npz"), spec)
        pickle.dump(cache, open(outp + ".tmp", "wb"))
        os.replace(outp + ".tmp", outp)
        print("ok", d, len(cache[d]), flush=True)
