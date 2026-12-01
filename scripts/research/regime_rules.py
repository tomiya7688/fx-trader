# 場面で見送る規則(P26・P27)の測定: 60%級の流れの合算(稼働流れの平均)に、場面で見送る規則を当てる
# 固定の規則(全期間で見つけたもの。成績は過大になりうる)と、逐次の規則(第t日の判断は過去の同じ場面の平均だけ)を並べる
# 使い方: PYTHONPATH=src python regime_rules.py 出力JSON
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.day_prob import raw_day_prob  # noqa: F401
from fx_trader.integration.market_context import align, event_flags, rough_context, weekday_of
from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.streams import build_book, load_streams

SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
bz, uz = np.load(f"{SC}/scan/BTC.npz"), np.load(f"{SC}/scan/USD_JPY.npz")
bd, blev, _ = rough_context(int(bz["t0"]), 300_000, bz["close"], bz["volume"])
ud, ulev, _ = rough_context(int(uz["t0"]), 300_000, uz["close"])
ev = pd.read_sql(
    "select ts_ms from events", sqlite3.connect("/home/user/fx-trader/data/external.sqlite3")
)


# {
#   "責務": {"causal_skip": "逐次の見送り: 第t日の場面と同じ場面だった過去の日(減衰つき)の平均が負で、件数が十分なら見送る"},
#   "引数": {"x": "合算の日損益", "lab": "日の場面(整数)", "min_n": "最低の件数", "halflife": "半減期(日)"},
#   "戻り値": {"trade": "建てる日の真偽"}
# }
def causal_skip(x, lab, min_n=30, halflife=180.0):
    n = len(x)
    trade = np.ones(n, dtype=bool)
    for t in range(n):
        same = lab[:t] == lab[t]
        if same.sum() < min_n:
            continue
        idx = np.where(same)[0]
        w = 0.5 ** ((t - 1 - idx) / halflife)
        if (w * x[idx]).sum() / w.sum() < 0:
            trade[t] = False
    return trade


# {
#   "責務": {"row": "見送り後の成績を、全期間・前半・後半・直近90日・建てた日の割合で返す(日勝率は建てた日の中。割合も必ず併記する)"},
#   "引数": {"x": "日損益", "m": "建てる日", "has": "合算が定義できる日"}, "戻り値": {"r": "辞書"}
# }
def row(x, m, has):
    xs, ms, h = x[has], m[has], np.ones(has.sum(), bool)
    n = len(xs)
    out = {"all": daily_metrics(xs, ms), "h1": daily_metrics(xs[: n // 2], ms[: n // 2]), "h2": daily_metrics(xs[n // 2 :], ms[n // 2 :]), "r365": daily_metrics(xs[-365:], ms[-365:]), "r90": daily_metrics(xs[-90:], ms[-90:])}  # fmt: skip
    out["kept"] = float(ms.mean())
    out["total_bp"] = float(xs[ms].sum())
    return out


res = {}
for tag, files in (
    ("暗号・為替20本", ["streams_cr_fx.csv"]),
    ("文献78本", ["lit_streams.csv"]),
    ("ml2本", ["ml_streams.csv"]),
):
    ss = []
    for c in files:
        ss += load_streams(f"{SC}/{c}")
    book = build_book(ss)
    days = book.days
    x = book.pnl.sum(1) / np.maximum(book.active.sum(1), 1)
    has = book.active.any(1)
    btc, fx = align(bd, blev, days), align(ud, ulev, days)
    on, bef, aft = event_flags(ev.ts_ms.values, days)
    wd = weekday_of(days)
    dims = {
        "曜日": wd,
        "BTC荒さ": btc,
        "ドル円荒さ": fx,
        "指標": np.where(on, 1, np.where(bef | aft, 2, 0)),
        "BTC×ドル円": btc * 4 + fx,
    }
    rules = {
        "規則なし": np.ones(len(x), bool),
        "固定:週末を見送り": wd < 5,
        "固定:ドル円静かを見送り": fx != 1,
        "固定:指標日を見送り": ~on,
    }
    for dn, lab in dims.items():
        rules[f"逐次:{dn}で見送り"] = causal_skip(x, lab)
    rules["逐次:全部の場面で見送り(どれかが負)"] = np.logical_and.reduce(
        [causal_skip(x, l) for l in dims.values()]
    )
    res[tag] = {k: row(x, m, has) for k, m in rules.items()}
    for k, r in res[tag].items():
        a = r["all"]
        if a["days"]:
            print(
                f"{tag}|{k}: 建てた日{a['days']}({r['kept'] * 100:.0f}%) 勝率{a['win_rate'] * 100:.1f}%(下限{a['win_low'] * 100:.0f}) 平均{a['mean_bp']:+.1f} 合計{r['total_bp']:+.0f} 最悪{a['worst_bp']:+.0f} 前半{(r['h1']['win_rate'] or 0) * 100:.0f} 後半{(r['h2']['win_rate'] or 0) * 100:.0f} 直近365 {(r['r365']['win_rate'] or 0) * 100:.0f} 直近90 {(r['r90']['win_rate'] or 0) * 100:.0f}",
                flush=True,
            )
json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1, default=float)
