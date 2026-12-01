# 指数の前日の引けから予測した『荒い日の確率』を、統合器(hier/ctx/multi)の場面に渡し、前後を比べる
# 使い方: PYTHONPATH=src nice -n 10 python macro_integrate.py 分析JSON(macro_analyze.pyの出力) 出力JSON
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.market_context import align, combine_context, rough_context
from fx_trader.integration.metrics import daily_metrics, extended_metrics
from fx_trader.integration.streams import (
    build_book,
    load_streams,
    regroup,
    streams_from_trades,
    with_context,
)
from fx_trader.macro_context.scene import predicted_level

SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
A = json.load(open(sys.argv[1]))["A"]
OUT = sys.argv[2]


# {
#   "責務": {"ll_streams": "先行遅行の取引CSVから、銘柄ごとの流れを作る"},
#   "引数": {"path": "CSV", "tag": "名前", "lag": "遅れ", "fee": "往復手数料bp"}, "戻り値": {"streams": "Streamの一覧"}
# }
def ll_streams(path, tag, lag, fee):
    df = pd.read_csv(path)
    df = df[df.lag == lag]
    return [
        streams_from_trades(
            f"ll:{tag}:{s}", "leadlag", (g.ts_s * 1000).astype(np.int64), g.pnl_bp - fee
        )
        for s, g in df.groupby("sym")
    ]


# {
#   "責務": {"asset_of": "流れ名から商品の種類を決める"}, "引数": {"name": "流れ名"}, "戻り値": {"g": "種類"}
# }
def asset_of(name):
    if name.startswith("ll:"):
        return "leadlag"
    up = name.upper()
    if any(k in up for k in ("BTC", "ETH", "XRP", "SOL", "DOGE")):
        return "crypto"
    if any(k in up for k in ("JPY", "USD", "EUR", "GBP", "AUD", "CAD", "NZD")):
        return "fx"
    return "equity_other"


# {
#   "責務": {"pred_scene": "分析JSONの荒い日の確率を、日の番号つきの3段階の場面にする"},
#   "引数": {"name": "対象(BTC, USD_JPYなど)"}, "戻り値": {"days": "日", "level": "0〜3"}
# }
def pred_scene(name):
    d = np.array(A[name]["p_full_180"]["days"])
    p = np.array([np.nan if v is None else v for v in A[name]["p_full_180"]["p"]])
    return d, predicted_level(p)


others, seen = [], set()
for c in ("streams_cr_fx.csv", "lit_streams.csv", "out/streams_all.csv", "ml_streams.csv"):
    for st in load_streams(f"{SC}/{c}"):
        if st.name not in seen:
            seen.add(st.name)
            others.append(st)
others = regroup(others, asset_of)
ll0 = ll_streams(f"{SC}/tick/ll8_trades.csv", "lev0", 1, 0.0)
sets = {
    "暗号・為替20本": regroup(load_streams(f"{SC}/streams_cr_fx.csv"), asset_of),
    "ll8レバレッジ(手数料2,遅れ1)": ll_streams(f"{SC}/tick/ll8_trades.csv", "lev2", 1, 2.0),
    "全部(60%級+ll8レバ手数料0)": None,
}
bz, uz = np.load(f"{SC}/scan/BTC.npz"), np.load(f"{SC}/scan/USD_JPY.npz")
bd, blev, _ = rough_context(int(bz["t0"]), 300_000, bz["close"], bz["volume"])
ud, ulev, _ = rough_context(int(uz["t0"]), 300_000, uz["close"])
pbd, pb = pred_scene("BTC")
pud, pu = pred_scene("USD_JPY")
results = {}
for sname in sets:
    ss = sets[sname] if sets[sname] is not None else others + ll0
    t0 = min(int(s.days[0]) for s in ll0) if "全部" in sname else min(int(s.days[0]) for s in ss)
    ss = [s for s in ss if s.days[-1] >= t0]
    book0 = build_book(ss)
    days = book0.days
    keep = (days >= t0) & ((days <= max(int(s.days[-1]) for s in ll0)) if "全部" in sname else True)
    L = lambda a, b: align(a, b, days)  # noqa: E731
    ctxs = {
        "なし": np.zeros(len(days), int),
        "btc3(前日の実績の荒さ)": L(bd, blev),
        "予測btc3(指数から)": L(pbd, pb),
        "予測ドル円3(指数から)": L(pud, pu),
        "予測btc3×予測ドル円3": combine_context([L(pbd, pb), L(pud, pu)], [3, 3]),
        "btc3×予測btc3": combine_context([L(bd, blev), L(pbd, pb)], [3, 3]),
    }
    for cname, lab in ctxs.items():
        book = with_context(book0, days, lab)
        for method in ("hier", "ctx", "multi"):
            if method == "multi" and cname != "なし":
                continue
            pol = Policy(
                method=method,
                lookback_days=90,
                warmup_days=30,
                min_sharpe=0.05,
                max_weight=0.6,
                group_cap=0.8,
                abstain_lookback=10,
            )
            r = run_combiner(book, pol)
            pnl, act = r.pnl[keep], r.active[keep]
            n = len(pnl)
            row = {"all": daily_metrics(pnl, act), "h1": daily_metrics(pnl[: n // 2], act[: n // 2]), "h2": daily_metrics(pnl[n // 2 :], act[n // 2 :]),
                   "r90": daily_metrics(pnl[-90:], act[-90:]), "r180": daily_metrics(pnl[-180:], act[-180:]), "ext": extended_metrics(pnl[act]), "streams": len(ss), "span": n}  # fmt: skip
            results[f"{sname}|{cname}|{method}"] = row
            m = row["all"]
            f = lambda k: (row[k]["win_rate"] or 0) * 100  # noqa: E731
            if m["days"]:
                print(
                    f"{sname}|{cname}|{method}: 稼働{m['days']}/{n} 勝率{m['win_rate'] * 100:.1f}%(下限{m['win_low'] * 100:.0f}) 平均{m['mean_bp']:+.1f} シャープ{m['sharpe']:+.2f} 最悪{m['worst_bp']:+.0f} 前半{f('h1'):.0f}% 後半{f('h2'):.0f}% 90日{f('r90'):.0f}% 180日{f('r180'):.0f}%",
                    flush=True,
                )
    json.dump(results, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)
