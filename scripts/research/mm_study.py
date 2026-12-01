# 板貼りの測定: 探索(期間A)・凍結の測り直し(期間B)・感度・逐次・流れの出力。設計と結果は docs/features/market-making.md
# 使い方: python scripts/research/mm_study.py explore BTC ETH   (期間A 2025-01-01〜05-31 で設定の格子を測る)
#         python scripts/research/mm_study.py frozen BTC ETH XRP  (凍結した仕様で期間B 2025-06-01〜11-30 を測り直す)
import itertools
import sys
from dataclasses import asdict, replace

import pandas as pd

sys.path.insert(0, "scripts/research")
from mm_lib import SYMS, evaluate, rank_score, summarize  # noqa: E402

from fx_trader.strategies.mm_sim import MMParams  # noqa: E402

A = ("2025-01-01", "2025-05-31")
B = ("2025-06-01", "2025-11-30")


# {
#   "責務": {"base_params": "銘柄の手数料を入れた基準の設定を返す"},
#   "引数": {"sym": "銘柄", "kw": "上書きする項目"},
#   "戻り値": "MMParams"
# }
def base_params(sym, **kw):
    s = SYMS[sym]
    return MMParams(maker_fee=s["maker"], taker_fee=s["taker"], **kw)


# {
#   "責務": {"grid": "探索の格子(仕様v1。期間Aだけで測る)"},
#   "戻り値": "設定のdictの一覧"
# }
def grid():
    out = []
    for dl, sk in itertools.product((2, 4, 8, 16), (0, 2)):
        out.append(dict(delta_bp=dl, skew_bp=sk))
        for thr, pull in itertools.product((1.0, 1.5, 2.5), (5.0, 20.0)):
            out.append(dict(delta_bp=dl, skew_bp=sk, tox_thr=thr, tox_pull_s=pull))
    return out


def explore(syms, period=A, tag="A"):
    rows = []
    for sym in syms:
        for kw in grid():
            r = evaluate(sym, *period, base_params(sym, **kw), use_bn=True)
            s = summarize(r["daily"])
            s.update(sym=sym, **kw, mo1=r["markout"][1], mo10=r["markout"][10], mo60=r["markout"][60], **{f"n_{k}": v for k, v in r["counts"].items()})
            rows.append(s)
            print(sym, kw, f"win={s['win']} mean={s['mean_bp']:.1f} fills={s['fills_day']:.0f}", flush=True)
    df = pd.DataFrame(rows)
    df["rank"] = df.groupby("sym", group_keys=False).apply(lambda g: rank_score(g))
    df.to_csv(f"results/mm/explore_{tag}_{'_'.join(syms)}.csv", index=False)


if __name__ == "__main__":
    cmd, syms = sys.argv[1], sys.argv[2:]
    if cmd == "explore":
        explore(syms)
