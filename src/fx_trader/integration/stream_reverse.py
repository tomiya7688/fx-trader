"""生成の処理がない流れの建玉を、価格の値動きから逆に読みます。

流れの日の損益が「銘柄ごとの向き(+1か-1)×値動きの等配分 − 乗り換えの費用」で作られたと仮定し、
全部の向きの組を試して、残りが費用の刻みの整数倍になる組を探します。合う日の割合が高ければ、
仮定した銘柄、値動きの定義、費用で流れを作り直せたことになります。設計は docs/features/stream-reverse.md。
"""

import itertools
from dataclasses import dataclass

import numpy as np


# {
#   "責務": "逆に読んだ結果",
#   "フィールド": {"signs": "日×銘柄の向き。合わない日は0", "cost": "日ごとの費用(bp)。合わない日はnan",
#     "matched": "合った日", "ambiguous": "合う向きの組が2つ以上ある日"}
# }
@dataclass(frozen=True)
class Decoded:
    signs: np.ndarray
    cost: np.ndarray
    matched: np.ndarray
    ambiguous: np.ndarray


# {
#   "責務": {"decode_with_holidays": "休みの銘柄がある日も含めて、向きを逆に読む"},
#   "処理": ["値動きがある銘柄の組ごとに分けて読む", "流れの取引数と開いている銘柄の数が違う日は合わない扱い",
#     "休みの銘柄の向きは前の日から引き継ぐ"],
#   "引数": {"pnl": "日の損益(bp)", "returns": "日×銘柄の値動き(bp)。休みはnan", "trades": "日ごとの取引した銘柄の数",
#     "flip_cost": "1銘柄の乗り換えの費用(bp)", "tol": "許すずれ(bp)"},
#   "戻り値": {"decoded": "Decoded。cost は日の費用(bp)"}
# }
def decode_with_holidays(pnl, returns, trades, flip_cost: float, tol: float) -> Decoded:
    pnl = np.asarray(pnl, dtype=float)
    returns = np.asarray(returns, dtype=float)
    open_ = np.isfinite(returns)
    count = open_.sum(axis=1)
    signs = np.zeros(returns.shape, dtype=int)
    cost = np.full(len(pnl), np.nan)
    matched = np.zeros(len(pnl), dtype=bool)
    ambiguous = np.zeros(len(pnl), dtype=bool)
    for mask in np.unique(open_, axis=0):
        width = int(mask.sum())
        rows = np.flatnonzero((open_ == mask).all(axis=1) & (count == np.asarray(trades)))
        if width == 0 or len(rows) == 0:
            continue
        got = decode_signs(pnl[rows], returns[np.ix_(rows, mask)], flip_cost / width, tol)
        signs[np.ix_(rows, mask)] = got.signs
        cost[rows], matched[rows], ambiguous[rows] = got.cost, got.matched, got.ambiguous
    for i in range(1, len(pnl)):
        keep = (signs[i] == 0) & matched[i]
        signs[i, keep] = signs[i - 1, keep]
    return Decoded(signs=signs, cost=cost, matched=matched, ambiguous=ambiguous)


# {
#   "責務": {"decode_signs": "日ごとに、流れの損益を再現する向きの組を探す"},
#   "処理": ["全部の向きの組の等配分の値動きから流れの損益を引き、費用とみなす",
#     "費用が0以上で刻みの整数倍(銘柄の数まで)になる組のうち、ずれが最小の組を選ぶ"],
#   "引数": {"pnl": "日の損益(bp)", "returns": "日×銘柄の値動き(bp)", "cost_step": "乗り換え1銘柄の費用(流れの単位のbp)",
#     "tol": "許すずれ(bp)"},
#   "戻り値": {"decoded": "Decoded"}
# }
def decode_signs(pnl, returns, cost_step: float, tol: float) -> Decoded:
    pnl = np.asarray(pnl, dtype=float)
    returns = np.asarray(returns, dtype=float)
    days, width = returns.shape
    combos = np.array(list(itertools.product((-1, 1), repeat=width)))
    ok = np.isfinite(returns).all(axis=1) & np.isfinite(pnl)
    rest = combos @ np.where(ok[:, None], returns, 0.0).T / width - np.where(ok, pnl, 0.0)
    gap = np.abs(rest - cost_step * np.clip(np.round(rest / cost_step), 0, width))
    best = gap.argmin(axis=0)
    column = np.arange(days)
    matched = ok & (gap[best, column] <= tol)
    return Decoded(
        signs=np.where(matched[:, None], combos[best], 0),
        cost=np.where(matched, rest[best, column], np.nan),
        matched=matched,
        ambiguous=ok & ((gap <= tol).sum(axis=0) > 1),
    )
