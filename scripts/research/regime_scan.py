# 場面(市場の荒さ・指標日・曜日・時間帯)が、流れの成績を分けるかの測定(P14/P20/P23)
# 使い方: PYTHONPATH=src python regime_scan.py 出力JSON 流れCSV... --ll 先行遅行の取引CSV:名前:遅れ:手数料bp ...
# 出力: 場面ごとの日勝率・平均、場面あり/なしの差のWelch t、全流れの合算の循環シフト検定、BH補正後の件数
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.market_context import align, event_flags, rough_context, weekday_of
from fx_trader.integration.streams import build_book, load_streams, streams_from_trades, trading_day

SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
out_path = sys.argv[1]
args = sys.argv[2:]
csvs = [a for a in args[: args.index("--ll")]] if "--ll" in args else args
lls = args[args.index("--ll") + 1 :] if "--ll" in args else []


# {
#   "責務": {"welch_p": "2群の平均の差のWelch検定のp値(正規近似)"},
#   "引数": {"a": "群1", "b": "群2"}, "戻り値": {"t,p": "t値と両側p値"}
# }
def welch_p(a, b):
    if len(a) < 5 or len(b) < 5:
        return 0.0, 1.0
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se <= 0:
        return 0.0, 1.0
    t = (a.mean() - b.mean()) / se
    from math import erf, sqrt

    return float(t), float(1 - erf(abs(t) / sqrt(2)))


# {
#   "責務": {"bh": "Benjamini-Hochbergの補正で、採択する検定の数を返す"},
#   "引数": {"p": "p値の配列", "q": "偽発見率"}, "戻り値": {"k": "採択数"}
# }
def bh(p, q=0.05):
    p = np.sort(np.asarray(p))
    m = len(p)
    ok = np.where(p <= q * (np.arange(1, m + 1) / m))[0]
    return int(ok.max() + 1) if len(ok) else 0


# {
#   "責務": {"shift_test": "合算の日損益を、場面の印を循環シフトして並べ替えた検定(日の自己相関に強い)。平均の差の両側p値"},
#   "引数": {"x": "日損益", "flag": "場面の印(真偽)", "runs": "回数"}, "戻り値": {"diff,p": "平均の差と、p値"}
# }
def shift_test(x, flag, runs=2000, seed=0):
    rng = np.random.default_rng(seed)
    f = np.asarray(flag, dtype=bool)
    if f.sum() < 5 or (~f).sum() < 5:
        return 0.0, 1.0
    d0 = x[f].mean() - x[~f].mean()
    cnt = 0
    for _ in range(runs):
        g = np.roll(f, int(rng.integers(5, len(f) - 5)))
        d = x[g].mean() - x[~g].mean()
        cnt += abs(d) >= abs(d0)
    return float(d0), float((cnt + 1) / (runs + 1))


streams = []
for c in csvs:
    for st in load_streams(c):
        streams.append((c.split("/")[-1].replace(".csv", ""), st))
for spec in lls:
    path, name, lag, fee = spec.split(":")
    df = pd.read_csv(path)
    df = df[df.lag == int(lag)]
    for sym, g in df.groupby("sym"):
        streams.append(
            (
                name,
                streams_from_trades(
                    f"ll:{name}:{sym}",
                    "leadlag",
                    (g.ts_s * 1000).astype(np.int64),
                    g.pnl_bp - float(fee),
                ),
            )
        )

alld = np.arange(
    min(int(s.days[0]) for _, s in streams), max(int(s.days[-1]) for _, s in streams) + 1
)
bz, uz = np.load(f"{SC}/scan/BTC.npz"), np.load(f"{SC}/scan/USD_JPY.npz")
bd, blev, _ = rough_context(int(bz["t0"]), 300_000, bz["close"], bz["volume"])
ud, ulev, _ = rough_context(int(uz["t0"]), 300_000, uz["close"])
btc = align(bd, blev, alld)
fx = align(ud, ulev, alld)
con = sqlite3.connect("/home/user/fx-trader/data/external.sqlite3")
ev = pd.read_sql("select kind, ts_ms from events", con)
on, before, after = event_flags(ev.ts_ms.values, alld)
wd = weekday_of(alld)
dims = {
    "BTC荒い日(前日まで)": btc == 3, "BTC静か(前日まで)": btc == 1,
    "ドル円荒い日": fx == 3, "ドル円静か": fx == 1,
    "指標日": on, "指標の前日": before, "指標の翌日": after, "指標の前後": on | before | after,
    "週末(土日)": wd >= 5, "月曜": wd == 0, "金曜": wd == 4,
}  # fmt: skip
known = {
    "BTC荒い日(前日まで)": btc > 0,
    "BTC静か(前日まで)": btc > 0,
    "ドル円荒い日": fx > 0,
    "ドル円静か": fx > 0,
}
res = {}
sets = sorted({s for s, _ in streams})
for sname in sets:
    ss = [st for n, st in streams if n == sname]
    book = build_book(ss)
    pos = np.searchsorted(alld, book.days)
    cols = []
    rows = {}
    for dn, flag in dims.items():
        f = flag[pos]
        kn = known.get(dn, np.ones(len(alld), bool))[pos]
        ps, diffs, wins1, wins0 = [], [], [], []
        for j in range(book.pnl.shape[1]):
            a = book.active[:, j]
            x = book.pnl[:, j]
            g1, g0 = x[a & f & kn], x[a & ~f & kn]
            t, p = welch_p(g1, g0)
            if len(g1) >= 5 and len(g0) >= 5:
                ps.append(p)
                diffs.append(g1.mean() - g0.mean())
                wins1.append((g1 > 0).mean())
                wins0.append((g0 > 0).mean())
        # 全流れの合算(稼働流れの平均)
        n_act = np.maximum(book.active.sum(1), 1)
        agg = book.pnl.sum(1) / n_act
        has = book.active.any(1) & kn
        d_agg, p_agg = shift_test(agg[has], f[has])
        rows[dn] = {
            "streams": len(ps), "bh_sig": bh(ps) if ps else 0, "raw_sig05": int(np.sum(np.array(ps) < 0.05)) if ps else 0,
            "mean_win1": float(np.mean(wins1)) if wins1 else None, "mean_win0": float(np.mean(wins0)) if wins0 else None,
            "mean_diff_bp": float(np.mean(diffs)) if diffs else None,
            "agg_days1": int((has & f).sum()), "agg_win1": float((agg[has & f] > 0).mean()) if (has & f).sum() else None,
            "agg_win0": float((agg[has & ~f] > 0).mean()), "agg_diff_bp": d_agg, "agg_shift_p": p_agg,
        }  # fmt: skip
    # 曜日別
    wrows = {}
    n_act = np.maximum(book.active.sum(1), 1)
    agg = book.pnl.sum(1) / n_act
    has = book.active.any(1)
    for w in range(7):
        m = has & (wd[pos] == w)
        wrows[w] = {
            "days": int(m.sum()),
            "win": float((agg[m] > 0).mean()) if m.sum() else None,
            "mean": float(agg[m].mean()) if m.sum() else None,
        }
    res[sname] = {"n_streams": len(ss), "dims": rows, "weekday": wrows}
    print(sname, len(ss), flush=True)
    for dn, r in rows.items():
        print(
            f"  {dn}: 流れ{r['streams']} BH有意{r['bh_sig']} 素のp<.05 {r['raw_sig05']} 合算 日数{r['agg_days1']} 勝率 {r['agg_win1']} vs {r['agg_win0']:.3f} 差{r['agg_diff_bp']:+.2f} シフトp={r['agg_shift_p']:.3f}",
            flush=True,
        )

# 先行遅行: 時間帯(日本時間3時間ごと)×曜日の1回の損益
hours = {}
for spec in lls:
    path, name, lag, fee = spec.split(":")
    df = pd.read_csv(path)
    df = df[df.lag == int(lag)].copy()
    df["pnl"] = df.pnl_bp - float(fee)
    jst = pd.to_datetime(df.ts_s, unit="s") + pd.Timedelta(hours=9)
    df["blk"] = (jst.dt.hour // 3).values
    df["wk"] = (jst.dt.dayofweek >= 5).astype(int).values
    df["day"] = trading_day((df.ts_s * 1000).astype(np.int64))
    for key in ("blk", "wk"):
        rr = {}
        for k, g in df.groupby(key):
            d = g.groupby("day").pnl.agg(["sum", "count"])
            m = d["sum"].sum() / d["count"].sum()
            # 日でまとめた(集団)標準誤差: 比推定
            resid = d["sum"] - m * d["count"]
            se = np.sqrt((resid**2).sum()) / d["count"].sum()
            rr[int(k)] = {
                "trades": int(d["count"].sum()),
                "mean_bp": float(m),
                "t": float(m / se) if se > 0 else 0.0,
                "win_trade": float((g.pnl > 0).mean()),
            }
        hours[f"{name}:{key}"] = rr
        print(
            name,
            key,
            {k: (v["trades"], round(v["mean_bp"], 2), round(v["t"], 1)) for k, v in rr.items()},
            flush=True,
        )
json.dump({"sets": res, "ll_hours": hours}, open(out_path, "w"), ensure_ascii=False, indent=1)
