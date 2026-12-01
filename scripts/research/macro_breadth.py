# 指数の中身(構成銘柄の寄与・散らばり・集中度)で、暗号資産・為替の荒さと流れの成績が違うかを測る
# 使い方: PYTHONPATH=src nice -n 10 python macro_breadth.py 作業DB 出力JSON
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.streams import streams_from_trades
from fx_trader.macro_context.breadth import breadth_stats, narrow_label, return_matrix
from fx_trader.macro_context.features import build_features
from fx_trader.macro_context.panel import load_panel
from fx_trader.macro_context.targets import rough_target
from fx_trader.macro_context.timing import asof_value
from fx_trader.macro_context.walkforward import auc

SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
panel = load_panel(Path(sys.argv[1]))
out = {}
bd, bm, bn = return_matrix(panel)
st = breadth_stats(bm, bn)
lab_obs = narrow_label(st["eq"], st["up"])
LAB = {
    1: "小動き",
    2: "広い上昇",
    3: "広い下落",
    4: "狭い上昇(半数未満が上昇)",
    5: "狭い下落(半数超が上昇)",
}
print("銘柄:", bn, "観測日", len(bd), flush=True)


# {
#   "責務": {"shift_p": "ラベルの循環シフトで、群の陽性率と全体との差(絶対値)の片側p値を出す"},
#   "引数": {"y": "0/1", "g": "群の真偽", "runs": "回数"}, "戻り値": {"p": "p値"}
# }
def shift_p(y, g, runs=500, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(y[g].mean() - y.mean())
    c = 0
    for _ in range(runs):
        s = int(rng.integers(30, len(y) - 30))
        gg = np.roll(g, s)
        c += abs(y[gg].mean() - y.mean()) >= obs
    return (c + 1) / (runs + 1)


for name in ("BTC", "ETH", "USD_JPY", "EUR_JPY"):
    z = np.load(f"{SC}/scan/{name}.npz")
    days, lrv, level = rough_target(int(z["t0"]), 300_000, z["close"])
    feat, age = build_features(panel, days)
    lab, _ = asof_value(bd, lab_obs.astype(float), days)
    lab = np.nan_to_num(lab).astype(int)
    fresh = (age == 1) & (level > 0)  # 米国の前日の引けが新しい日だけ(週末の古い値を除く)
    y = (level == 3).astype(float)
    row = {
        "n": int(fresh.sum()),
        "base_rough": float(y[fresh].mean()),
        "single_auc": {},
        "by_label": {},
    }
    for f in (
        "us_top_disp",
        "us_top_up",
        "us_mega_minus_rest",
        "us_top3_share",
        "us_top_eq",
        "us_spx_r",
        "us_vix_lvl",
        "us_smh_r",
        "us_crypto_eq_r",
    ):
        if f in feat:
            ok = fresh & np.isfinite(feat[f])
            row["single_auc"][f] = float(auc(y[ok], feat[f][ok])) if ok.sum() > 100 else None
    # 向きに関係なく、動きの大きさ(|収益|)・散らばりの大きさが荒さを予測するか
    for f in ("us_spx_r", "us_top_eq", "us_mega_minus_rest"):
        if f in feat:
            ok = fresh & np.isfinite(feat[f])
            row["single_auc"][f"|{f}|"] = (
                float(auc(y[ok], np.abs(feat[f][ok]))) if ok.sum() > 100 else None
            )
    for k, nm in LAB.items():
        g = fresh & (lab == k)
        if g.sum() >= 30:
            yy, gg = y[fresh], g[fresh]
            row["by_label"][nm] = {
                "n": int(g.sum()),
                "rough_rate": float(y[g].mean()),
                "p_shift": float(shift_p(yy, gg)),
            }
    out[name] = row
    print(name, json.dumps(row, ensure_ascii=False, default=float), flush=True)

# 流れ(先行遅行レバ手数料2bp、暗号・為替)の日損益を、指数の動きの種類別に
df = pd.read_csv(f"{SC}/tick/ll8_trades.csv")
df = df[df.lag == 1]
s = streams_from_trades("x", "x", (df.ts_s * 1000).astype(np.int64), df.pnl_bp - 2.0)
lab, _ = asof_value(bd, lab_obs.astype(float), s.days)
lab = np.nan_to_num(lab).astype(int)
tab = {}
for k, nm in LAB.items():
    g = lab == k
    if g.sum() >= 15:
        tab[nm] = {
            "n": int(g.sum()),
            "mean_bp": float(s.pnl_bp[g].mean()),
            "win": float((s.pnl_bp[g] > 0).mean()),
        }
out["ll8"] = {
    "all_mean": float(s.pnl_bp.mean()),
    "all_win": float((s.pnl_bp > 0).mean()),
    "by_label": tab,
}
print("ll8", json.dumps(out["ll8"], ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, default=float)
