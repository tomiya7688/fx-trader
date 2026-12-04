"""倍率をかけたキャリーの日ごとの元手の倍率と、ロスカットの扱い(R29)。注文は送らない。"""

import numpy as np


# {
#   "責務": {"cut_level": "ロスカットになる価格の変化(割合、負)を返す"},
#   "処理": ["元手E、倍率Lで、E(1+Lx) = 必要証拠金率×L×E×(1+x) となるxを解く"],
#   "引数": {"lev": "倍率", "margin": "必要証拠金率"},
#   "戻り値": ["価格の変化(割合)"],
#   "エラー": ["倍率が必要証拠金率の逆数以上の時(ValueError)"]
# }
def cut_level(lev: float, margin: float) -> float:
    if not 0 < lev * margin < 1:
        raise ValueError(f"建てられない倍率です: {lev}")
    return -(1 - margin * lev) / (lev * (1 - margin))


# {
#   "責務": {"prior_sigma": "前の日までのn日の標準偏差を日ごとに返す(当日と先は使わない)"},
#   "引数": {"r": "日の変化の列", "n": "日数"},
#   "戻り値": ["日ごとの標準偏差。先頭n日はnan"]
# }
def prior_sigma(r: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(r), np.nan)
    if len(r) > n:
        view = np.lib.stride_tricks.sliding_window_view(r, n)
        out[n:] = view[:-1].std(axis=1, ddof=1)
    return out


# {
#   "責務": {"day_factors": "建玉を毎日、元手×倍率にそろえた時の、元手の倍率とロスカットの日"},
#   "処理": [
#     "持たない日は、手じまいの片道の費用だけを引く",
#     "安値が水準を下回れば、水準(か約定の変化)から滑りと手じまいの費用を引く",
#     "ロスカットの翌日は建て直すので、片道の費用を払う"
#   ],
#   "引数": {
#     "daily": "持ち続けた時の日の割合(スワップ込み)", "held": "持つ日の印",
#     "cost": "片道の費用の割合の列", "low": "日の中の最も不利な変化の列", "lev": "倍率",
#     "margin": "必要証拠金率", "slip": "ロスカットの追加の滑り",
#     "fill": "約定の変化の列(窓開けで水準より悪い時)。省略はNone"
#   },
#   "戻り値": ["日ごとの元手の倍率(0以上)", "ロスカットの日の印"]
# }
def day_factors(daily, held, cost, low, lev, margin, slip, fill=None):
    level = cut_level(lev, margin)
    factor = np.ones(len(daily))
    cut = np.zeros(len(daily), dtype=bool)
    position = 0.0
    for t in range(len(daily)):
        entry = abs(held[t] - position) * cost[t]
        if held[t] > 0 and low[t] <= level:
            at = level if fill is None else min(level, fill[t])
            cut[t] = True
            # 建てた日の費用と、手じまいの片道の費用
            change = at - slip - entry - cost[t]
            position = 0.0
        else:
            change = held[t] * daily[t] - entry
            position = held[t]
        factor[t] = max(1 + lev * change, 0.0)
    return factor, cut
