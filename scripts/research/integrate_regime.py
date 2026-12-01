# 統合器(hier/ctx/multi)に、市場の場面(複数)を渡して比べる(P14/P20/P23)
# 使い方: PYTHONPATH=src python integrate_regime.py 出力JSON
# 場面: なし / btc3(BTCの荒さ3段階) / btc6(regimeの6場面) / btc3×指標3 / btc3×ドル円3×指標3
# 指標: 全期間・前半・後半・直近90日の、日勝率(下限)・平均・日シャープ・最悪の日・CVaR5%・ソルティノ(項8・9)
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.market_context import (
    align,
    combine_context,
    event_context,
    rough_context,
)
from fx_trader.integration.metrics import daily_metrics, extended_metrics
from fx_trader.integration.streams import (
    build_book,
    load_streams,
    regroup,
    streams_from_trades,
    with_context,
)

SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
OUT = sys.argv[1]
ONLY = sys.argv[2] if len(sys.argv) > 2 else ""  # 指定した文字列を含む集合だけを走らせる


# {
#   "責務": {"ll_streams": "先行遅行の取引CSVから、銘柄ごとの流れを作る"},
#   "引数": {"path": "取引CSV", "tag": "名前", "lag": "遅れ", "fee": "往復手数料bp"}, "戻り値": {"streams": "Streamの一覧"}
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
#   "責務": {"asset_of": "流れの名前から商品の種類を決める"}, "引数": {"name": "流れ名"}, "戻り値": {"g": "種類"}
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


others, seen = [], set()
for c in ("streams_cr_fx.csv", "lit_streams.csv", "out/streams_all.csv", "ml_streams.csv"):
    for st in load_streams(f"{SC}/{c}"):
        if st.name not in seen:
            seen.add(st.name)
            others.append(st)
others = regroup(others, asset_of)
sets = {
    "ll8レバレッジ(手数料0,遅れ1)": ll_streams(f"{SC}/tick/ll8_trades.csv", "lev0", 1, 0.0),
    "ll8レバレッジ(手数料2,遅れ1)": ll_streams(f"{SC}/tick/ll8_trades.csv", "lev2", 1, 2.0),
    "ll6現物(手数料4,遅れ1)": ll_streams(f"{SC}/tick/ll6_trades.csv", "spot4", 1, 4.0),
}
sets["全部(60%級+ll8レバ手数料0)"] = None  # 後で作る
sets["暗号・為替20本"] = regroup(load_streams(f"{SC}/streams_cr_fx.csv"), asset_of)

bz, uz = np.load(f"{SC}/scan/BTC.npz"), np.load(f"{SC}/scan/USD_JPY.npz")
bd, blev, b6 = rough_context(int(bz["t0"]), 300_000, bz["close"], bz["volume"])
ud, ulev, _ = rough_context(int(uz["t0"]), 300_000, uz["close"])
ev = pd.read_sql(
    "select ts_ms from events", sqlite3.connect("/home/user/fx-trader/data/external.sqlite3")
)

results = {}
for sname in list(sets):
    if ONLY not in sname:
        continue
    ss = sets[sname] if sets[sname] is not None else others + sets["ll8レバレッジ(手数料0,遅れ1)"]
    t0 = (
        min(int(s.days[0]) for s in sets["ll8レバレッジ(手数料0,遅れ1)"])
        if "全部" in sname
        else min(int(s.days[0]) for s in ss)
    )
    ss = [s for s in ss if s.days[-1] >= t0]
    book0 = build_book(ss)
    days = book0.days
    ctxs = {
        "なし": np.zeros(len(days), int),
        "btc3": align(bd, blev, days),
        "ドル円3": align(ud, ulev, days),
        "btc6": align(bd, b6, days),
        "btc3×指標3": combine_context([align(bd, blev, days), event_context(ev.ts_ms.values, days)], [3, 2]),
        "btc3×ドル円3×指標3": combine_context([align(bd, blev, days), align(ud, ulev, days), event_context(ev.ts_ms.values, days)], [3, 3, 2]),
    }  # fmt: skip
    keep = days >= t0
    if "全部" in sname:
        keep &= days <= max(
            int(s.days[-1]) for s in sets["ll8レバレッジ(手数料0,遅れ1)"]
        )  # 先行遅行のある期間だけで評価する
    for cname, lab in ctxs.items():
        book = with_context(book0, days, lab)
        for method in ("hier", "ctx", "multi"):
            if method == "multi" and cname != "なし":
                continue  # multiは場面を使わない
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
            row = {"all": daily_metrics(pnl, act), "h1": daily_metrics(pnl[: n // 2], act[: n // 2]),
                   "h2": daily_metrics(pnl[n // 2 :], act[n // 2 :]), "r90": daily_metrics(pnl[-90:], act[-90:]),
                   "ext": extended_metrics(pnl[act]), "streams": len(ss), "span": n}  # fmt: skip
            results[f"{sname}|{cname}|{method}"] = row
            m = row["all"]
            if m["days"]:
                print(
                    f"{sname}|{cname}|{method}: 稼働{m['days']}/{n} 勝率{m['win_rate'] * 100:.1f}%(下限{m['win_low'] * 100:.0f}) 平均{m['mean_bp']:+.1f} シャープ{m['sharpe']:+.2f} 最悪{m['worst_bp']:+.0f} 前半{(row['h1']['win_rate'] or 0) * 100:.0f}% 後半{(row['h2']['win_rate'] or 0) * 100:.0f}% 直近90 {(row['r90']['win_rate'] or 0) * 100:.0f}%",
                    flush=True,
                )
            else:
                print(f"{sname}|{cname}|{method}: 稼働なし", flush=True)
    json.dump(results, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)
