# 国別の大型株・米国の前日の引けで、通貨の翌日の向きを歩進で予測し、日損益の流れにして、既存20本へ足した時の統合の前後を測る(P36・P37)
# 使い方: PYTHONPATH=src nice -n 10 python macro_dirstream.py 作業DB 出力JSON 遅れ(1か2) 往復費用bp
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.streams import Stream, build_book, load_streams, regroup
from fx_trader.macro_context.country import ret_by_date
from fx_trader.macro_context.panel import load_panel
from fx_trader.macro_context.timing import asof_value
from fx_trader.macro_context.universe import COUNTRY
from fx_trader.macro_context.walkforward import walk_forward_logit

warnings.filterwarnings("ignore")
SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
panel = load_panel(Path(sys.argv[1]))
LAG, COST = int(sys.argv[3]), float(sys.argv[4])
ret = {s: ret_by_date(*panel[s]) for s in panel}
streams, rows = [], {}
for ccy, sp in COUNTRY.items():
    f = sp["fx"]
    if f not in ret or ccy == "SAR":  # SARはドルペッグで動かない
        continue
    d, r = ret[f]
    k = np.isfinite(r)
    d, r = d[k], r[k]
    cols = [
        asof_value(ret[s][0], ret[s][1], d, lag=LAG)[0]
        for s in sp["stocks"] + [sp["index"]] + ["^GSPC", "^IXIC", "NVDA"]
        if s in panel
    ]
    X = np.column_stack([np.r_[np.nan, r[:-1]], ((d + 3) % 7 == 0).astype(float), *cols])
    p = walk_forward_logit(X, (r > 0).astype(float), d, half_life=180, min_train=500, C=0.05)
    ok = np.isfinite(p) & (d >= 19000)
    pnl = np.where(p > 0.5, 1.0, -1.0) * r * 1e4 - COST
    m = daily_metrics(pnl[ok], np.ones(ok.sum(), bool))
    h = ok.sum() // 2
    rows[ccy] = {
        "mean_bp": m["mean_bp"],
        "win": m["win_rate"],
        "sharpe": m["sharpe"],
        "h1": float(np.mean(pnl[ok][:h])),
        "h2": float(np.mean(pnl[ok][h:])),
        "r365": float(np.mean(pnl[ok][-365:])),
        "n": int(ok.sum()),
    }
    print(
        f"{ccy}: n={ok.sum()} 平均{m['mean_bp']:+.2f}bp 勝率{m['win_rate'] * 100:.1f}% シャープ{m['sharpe']:+.3f} 前半{rows[ccy]['h1']:+.2f} 後半{rows[ccy]['h2']:+.2f} 直近365 {rows[ccy]['r365']:+.2f}",
        flush=True,
    )
    streams.append(
        Stream(f"idx_dir:{ccy}", "fxdir", d[ok], pnl[ok], np.ones(ok.sum(), dtype=np.int64))
    )


# {
#   "責務": {"asset_of": "流れ名から商品の種類を決める"}, "引数": {"name": "流れ名"}, "戻り値": {"g": "種類"}
# }
def asset_of(name):
    if name.startswith("idx_dir"):
        return "fxdir"
    up = name.upper()
    if any(k in up for k in ("BTC", "ETH", "XRP", "SOL", "DOGE")):
        return "crypto"
    return "fx"


base = regroup(load_streams(f"{SC}/streams_cr_fx.csv"), asset_of)
t0 = min(int(s.days[0]) for s in base)
res = {"per_ccy": rows}
allpnl = np.zeros(0)
for lab, ss in (
    ("既存20本", base),
    ("方向の流れ10本だけ", [s for s in streams if s.days[-1] >= t0]),
    ("既存20本+方向10本", base + streams),
):
    book = build_book([s for s in ss if s.days[-1] >= t0])
    keep = book.days >= max(t0, 19000)
    for method in ("hier", "multi"):
        r = run_combiner(
            book,
            Policy(
                method=method,
                lookback_days=90,
                warmup_days=30,
                min_sharpe=0.05,
                max_weight=0.6,
                group_cap=0.8,
                abstain_lookback=10,
            ),
        )
        pnl, act = r.pnl[keep], r.active[keep]
        n = len(pnl)
        row = {
            "all": daily_metrics(pnl, act),
            "h1": daily_metrics(pnl[: n // 2], act[: n // 2]),
            "h2": daily_metrics(pnl[n // 2 :], act[n // 2 :]),
            "r90": daily_metrics(pnl[-90:], act[-90:]),
            "r180": daily_metrics(pnl[-180:], act[-180:]),
        }
        res[f"{lab}|{method}"] = row
        m = row["all"]
        f = lambda k: (row[k]["win_rate"] or 0) * 100  # noqa: E731
        print(
            f"{lab}|{method}: 稼働{m['days']}/{n} 勝率{m['win_rate'] * 100:.1f}%(下限{m['win_low'] * 100:.0f}) 平均{m['mean_bp']:+.1f} シャープ{m['sharpe']:+.2f} 最悪{m['worst_bp']:+.0f} 前半{f('h1'):.0f}% 後半{f('h2'):.0f}% 90日{f('r90'):.0f}% 180日{f('r180'):.0f}%",
            flush=True,
        )
json.dump(res, open(sys.argv[2], "w"), ensure_ascii=False, default=float)
print("done")
