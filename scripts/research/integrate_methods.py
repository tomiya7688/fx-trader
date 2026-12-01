# 統合の方式の比較: 全部の流れ(60%級の流れ群+先行遅行)を、重みの方式ごとに統合し、日勝率を比べる
# 使い方: python integrate_methods.py 先行遅行の取引CSV 手数料bp(往復) 遅れ 流れCSV...
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.combiner import Policy, group_shares, run_combiner, run_meta
from fx_trader.integration.metrics import daily_metrics, format_row
from fx_trader.integration.regime import causal_labels, daily_features
from fx_trader.integration.streams import (
    with_meta,
    with_context,
    regroup,
    build_book, load_streams, streams_from_trades, with_vol_regime,
)  # fmt: skip

trades_csv, fee, lag, *csvs = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:]
streams = []
seen = set()
for c in csvs:
    for st in load_streams(c):
        if st.name not in seen:
            seen.add(st.name)
            streams.append(st)
df = pd.read_csv(trades_csv)
df = df[df.lag == lag]
ll = []
for sym, g in df.groupby("sym"):
    ll.append(
        streams_from_trades(
            f"ll:{sym}:{lag}s", "leadlag", (g.ts_s * 1000).astype(np.int64), g.pnl_bp - fee
        )
    )
t0 = min(int(s.days[0]) for s in ll)
others = [s for s in streams if s.days[-1] >= t0]
print(f"他の流れ{len(others)}本 先行遅行{len(ll)}本 手数料{fee}bp 遅れ{lag}s 開始日{t0}")


def asset_of(name: str) -> str:
    # 流れの名前から、商品の種類(予算を共有する単位)を決める
    if name.startswith("ll:"):
        return "leadlag"
    up = name.upper()
    if any(k in up for k in ("BTC", "ETH", "XRP", "SOL", "DOGE")):
        return "crypto"
    if any(k in up for k in ("JPY", "USD", "EUR", "GBP", "AUD", "CAD", "NZD")):
        return "fx"
    return "equity_other"


def meta_of(name: str):
    # 流れの名前から、(手法, 銘柄, 商品群)を決める
    asset = asset_of(name)
    parts = name.replace("|", ":").split(":")
    sym = next(
        (
            p
            for p in parts
            if any(k in p.upper() for k in ("BTC", "ETH", "XRP", "SOL", "DOGE", "JPY"))
        ),
        parts[-1],
    )
    if name.startswith("S0") or name.startswith("S1"):
        for k in ("BTC", "ETH", "XRP", "SOL"):
            if name.endswith(k):
                sym = k
    method = name.replace(sym, "").strip(":_") or name
    return method, sym, asset


others = regroup(others, asset_of)
z = np.load("/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/BTC.npz")
rd, rrv, _, reff = daily_features(int(z["t0"]), 300_000, z["close"], z["volume"])
rlab, rrough = causal_labels(rrv, reff)
for label, sset in (("60%級の流れだけ", others), ("先行遅行だけ", ll), ("全部", others + ll)):
    book = with_meta(with_context(build_book(sset), rd, rlab), meta_of)
    keep = book.days >= t0
    for method in ("select", "ewma", "ctx", "multi", "hier", "pool"):
        pol = Policy(method=method, lookback_days=90, warmup_days=30, min_sharpe=0.05,
                     max_weight=0.6, group_cap=0.8, abstain_lookback=10)  # fmt: skip
        res = run_combiner(book, pol)
        a = res.active & keep
        m = daily_metrics(res.pnl[keep], a[keep])
        print(format_row(f"{label}/{method}", m), flush=True)
    pol = Policy(min_sharpe=0.0, max_weight=0.6, group_cap=0.8, abstain_lookback=10)
    res, lam = run_meta(book, pol)
    hp = Policy(
        min_sharpe=0.0, max_weight=0.6, group_cap=1.0, abstain_lookback=10, hierarchical=True
    )
    hres, hlam = run_meta(book, hp)
    ha = hres.active & keep
    print(
        format_row(f"{label}/meta+商品別の予算", daily_metrics(hres.pnl[keep], ha[keep])),
        flush=True,
    )
    sh = group_shares(book, hres)
    print(
        "  商品別の予算の平均:",
        {g: round(float(v[keep & hres.active].mean()), 2) for g, v in sh.items()},
        flush=True,
    )
    a = res.active & keep
    print(
        format_row(f"{label}/meta(方式を統合が選ぶ)", daily_metrics(res.pnl[keep], a[keep])),
        flush=True,
    )
    print(
        "  方式の重みの平均(select,ewma,hedge,mv,ctx):", np.round(lam[keep].mean(0), 2), flush=True
    )
