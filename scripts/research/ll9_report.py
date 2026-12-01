# ll9の取引CSVを、銘柄×(現物/レバレッジ)×先行元の表にまとめる(P24)
# 使い方: python ll9_report.py 取引CSV [遅れ=1] [期間の窓(日)=0]
# 列: 取引数/日、1回の損益(手数料0)、勝ち取引率、日勝率(取引のあった日)、実効スプレッド(売買差の中央値)、手数料込みの1回の損益
# 現物の手数料(テイカー): BTC/ETH/XRP/DAIは片道5bp、その他は片道9bp。レバレッジは手数料0と仮定(未確認)
import sys

import numpy as np
import pandas as pd

path = sys.argv[1]
lag = int(sys.argv[2]) if len(sys.argv) > 2 else 1
df = pd.read_csv(path)
sp = pd.read_csv(path.replace(".csv", "_spread.csv"))
df = df[df.lag == lag].copy()
df["day"] = ((df.ts_s + 7200) // 86400).astype(int)
ndays = sp.groupby(["lead", "sym", "venue"]).day.nunique()
FEE1 = {"BTC": 5, "ETH": 5, "XRP": 5, "DAI": 5}
rows = []
for (lead, sym, v), g in df.groupby(["lead", "sym", "venue"]):
    nd = ndays.get((lead, sym, v), 1)
    d = g.groupby("day").pnl_bp.sum()
    fee = 2 * FEE1.get(sym, 9) if v == "spot" else 0
    s = sp[(sp.lead == lead) & (sp.sym == sym) & (sp.venue == v)]
    # 手数料込みの日勝率(取引の無い日は数えない)
    net = (g.assign(n=g.pnl_bp - fee)).groupby("day").n.sum()
    rows.append({
        "lead": lead, "sym": sym, "venue": v, "days": nd, "trades": len(g), "per_day": len(g) / nd,
        "mean_bp": g.pnl_bp.mean(), "win_trade": (g.pnl_bp > 0).mean(), "win_day": (d > 0).mean(), "act_days": len(d),
        "spread_bp": s.spread_bp.median(), "fee_rt": fee, "net_bp": g.pnl_bp.mean() - fee, "win_day_net": (net > 0).mean(),
        "worst_day": d.min(), "mean_day": d.mean(),
    })  # fmt: skip
t = pd.DataFrame(rows).sort_values(["lead", "venue", "mean_bp"], ascending=[True, True, False])
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))
