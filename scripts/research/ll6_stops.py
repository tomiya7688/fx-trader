# 先行遅行の連続期間の取引(ll6)に、日の損失上限と利益の確定を当て、日勝率と期待値の関係を測る(提案P6)
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.stops import apply_daily_stop
from fx_trader.integration.streams import trading_day

df = pd.read_csv(sys.argv[1])
lag = int(sys.argv[2]) if len(sys.argv) > 2 else 1
fee = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
df = df[df.lag == lag].sort_values("ts_s")
ts = (df.ts_s.values * 1000).astype(np.int64)
pnl = df.pnl_bp.values - fee
print(f"取引{len(df)} 銘柄{sorted(set(df.sym))} 遅れ{lag}s 手数料{fee}bp/往復")
for loss in (None, 30, 60, 120):
    for gain in (None, 20, 50, 100):
        keep = apply_daily_stop(ts, pnl, loss, gain)
        d = trading_day(ts[keep])
        ud, inv = np.unique(d, return_inverse=True)
        day_pnl = np.bincount(inv, pnl[keep])
        m = daily_metrics(day_pnl, np.ones(len(day_pnl), bool))
        print(
            f"損失上限{loss} 利益確定{gain}: 日{m['days']} 日勝率{m['win_rate'] * 100:.1f}% (下限{m['win_low'] * 100:.0f}%) 平均{m['mean_bp']:+.0f} 最悪{m['worst_bp']:+.0f} 取引{keep.sum()}"
        )
