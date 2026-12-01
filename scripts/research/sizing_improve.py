# 金額の改善案の測定(提案P30〜P33): 銘柄・時間帯・合図の強さで取引を絞った時の円の損益を、同じ設定で比べる
# 使い方: python sizing_improve.py ll8_impact.csv
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.sizing import GRID_JPY, make_grid, simulate_trades, summarize_days

SPEC = {"BTC": (0.001, 0.001, 0.0), "ETH": (0.01, 0.01, 0.0), "SOL": (0.1, 0.1, 3.0)}
d = pd.read_csv(sys.argv[1])
d = d[d.lag == 1].sort_values("ts_s").reset_index(drop=True)
d["day"] = ((d.ts_s + 7200) // 86400).astype(int)
d["band"] = (((d.ts_s + 9 * 3600) % 86400) // 21600).astype(int)
cols = [f"slip_w1_{n}" for n in GRID_JPY]
d["mq"] = d.sym.map(lambda s: SPEC[s][0])
d["st"] = d.sym.map(lambda s: SPEC[s][1])
d["fee"] = d.sym.map(lambda s: SPEC[s][2])
ALLDAYS = np.unique(d.day)


def run(g, grid):
    days, y, t, _ = simulate_trades(
        g.day.values,
        g.pnl_bp.values,
        g.entry_px.values,
        g[cols].values,
        g.fee.values,
        g.mq.values,
        g.st.values,
        grid,
    )
    full = np.zeros((len(ALLDAYS), len(grid)))
    full[np.searchsorted(ALLDAYS, days)] = y  # 取引のない日も、日勝率の分母に入れる
    return summarize_days(full, grid.budget), t


def show(name, g, grid):
    m, t = run(g, grid)
    for j in range(len(grid)):
        print(
            f"{name} 建玉上限{grid.budget[j] * grid.frac[j] * grid.lev[j]:,.0f}円 取引{t[j]:.0f} 合計{m['total'][j]:+,.0f} 日平均{m['mean_day'][j]:+.0f} "
            f"日勝率{m['win'][j] * 100:.0f}%(下限{m['win_low'][j] * 100:.0f}) シャープ{m['sharpe'][j]:+.2f} 最悪{m['worst'][j]:+,.0f} DD{m['maxdd'][j]:,.0f} "
            f"前半{m['first_half'][j]:+.0f} 後半{m['second_half'][j]:+.0f} 直近{m['recent'][j]:+.0f}"
        )


caps = [20_000, 40_000, 80_000, 160_000]  # 1回の建玉の上限(円)=予算10万円×割合×倍2
grid = make_grid([1e5], [c / 2e5 for c in caps], [2.0], [0.05], [0.25])
show("全銘柄", d, grid)
show("ETHのみ", d[d.sym == "ETH"], grid)
show("BTC+ETH", d[d.sym != "SOL"], grid)
show("ETH 日本時間12-18時を除く", d[(d.sym == "ETH") & (d.band != 2)], grid)
show("全銘柄 z>=4", d[d.z >= 4], grid)
show("ETH z>=4", d[(d.sym == "ETH") & (d.z >= 4)], grid)
show("全銘柄 z>=6", d[d.z >= 6], grid)
