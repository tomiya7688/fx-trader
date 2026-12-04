"""日の損益の列へ、固定の建玉の倍率で資金を置いた場合の成績を出す部品。"""

import numpy as np

from fx_trader.analysis.capital_metrics import DAYS, max_drawdown, ruin_probability


# {
#   "責務": {"growth_at": "日の損益(bp)へ固定の倍率で資金を置き、元手に対する複利の成績を出す"},
#   "処理": [
#     "欠測の日は、持たない日(収益0)にする",
#     "1日の損失は元手の全額で止める。全額を失った後は0のまま",
#     "最大ドローダウンは、元手そのものを最初の高値に含める",
#     "破産確率は、1年のうちに元手が下限を割る確率を、ブロックの再標本で出す"
#   ],
#   "引数": {
#     "pnl_bp": "日の損益(bp。建玉1倍あたり)",
#     "lev": "建玉の倍率(1なら元手と同じ額)",
#     "ruin_floor": "破産とみなす元手の割合",
#     "ruin_draws": "再標本の回数"
#   },
#   "戻り値": {"found": "日数、最後の元手の倍率、年率の複利の伸び、年率シャープ、最大ドローダウン、破産確率、最悪の日"}
# }
def growth_at(
    pnl_bp: np.ndarray, lev: float, *, ruin_floor: float = 0.5, ruin_draws: int = 2000
) -> dict:
    x = np.nan_to_num(np.asarray(pnl_bp, dtype=float), nan=0.0)
    r = np.maximum(x * lev / 1e4, -1.0)
    final = float(np.prod(1.0 + r))
    cagr = float(final ** (DAYS / r.size) - 1.0) if final > 0 else -1.0
    sd = r.std(ddof=1)
    drawdown, _ = max_drawdown(np.concatenate([[0.0], r]))
    return {
        "days": int(r.size),
        "final_multiple": final,
        "cagr": cagr,
        "sharpe": float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else 0.0,
        "max_dd": drawdown,
        "ruin_p": ruin_probability(r, floor=ruin_floor, b=ruin_draws),
        "worst_day": float(r.min()),
    }
