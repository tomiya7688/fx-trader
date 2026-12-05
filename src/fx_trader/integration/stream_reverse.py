"""生成の処理がない流れの建玉を、価格の値動きから逆に読みます。

流れの日の損益が「銘柄ごとの向き(+1か-1)×値動きの等配分 − 乗り換えの費用」で作られたと仮定し、
全部の向きの組を試して、残りが費用の刻みの整数倍になる組を探します。合う日の割合が高ければ、
仮定した銘柄、値動きの定義、費用で流れを作り直せたことになります。設計は docs/features/stream-reverse.md。
"""

import datetime as dt
import itertools
from dataclasses import dataclass
from zoneinfo import ZoneInfo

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


# {
#   "責務": {"closest_gap": "決めた数の銘柄を等配分で持つ全部の組のうち、流れの損益に一番近い値との差を日ごとに返す"},
#   "処理": ["銘柄の選び方と向きの全部の組を作る", "費用は引かない。正しい作り方なら差が0に寄る",
#     "値動きが欠ける日は nan"],
#   "引数": {"pnl": "日の損益(bp)", "returns": "日×銘柄の値動き(bp)", "held": "持つ銘柄の数"},
#   "戻り値": {"gap": "日ごとの差の最小値(bp)"}
# }
def closest_gap(pnl, returns, held: int) -> np.ndarray:
    pnl = np.asarray(pnl, dtype=float)
    returns = np.asarray(returns, dtype=float)
    width = returns.shape[1]
    weights = []
    for chosen in itertools.combinations(range(width), held):
        for signs in itertools.product((-1, 1), repeat=held):
            w = np.zeros(width)
            w[list(chosen)] = np.array(signs) / held
            weights.append(w)
    ok = np.isfinite(returns).all(axis=1) & np.isfinite(pnl)
    made = np.array(weights) @ np.where(ok[:, None], returns, 0.0).T
    return np.where(ok, np.abs(made - np.where(ok, pnl, 0.0)).min(axis=0), np.nan)


# {
#   "責務": {"sunday_rows_by_us_dst": "流れの日曜の行の数を、米国の夏時間の日曜と標準時間の日曜に分けて数える"},
#   "処理": ["最初の日から最後の日までの全部の日曜を、ニューヨークの17時が夏時間かどうかで分ける"],
#   "引数": {"days": "流れの日(1970-01-01からの通し番号)"},
#   "戻り値": {"rows": "daylightとstandardごとの、日曜の数と行がある日曜の数"}
# }
def sunday_rows_by_us_dst(days) -> dict:
    have = {int(d) for d in days}
    new_york = ZoneInfo("America/New_York")
    out = {k: {"sundays": 0, "with_row": 0} for k in ("daylight", "standard")}
    epoch = dt.date(1970, 1, 1)
    for day in range(min(have), max(have) + 1):
        date = epoch + dt.timedelta(days=day)
        if date.weekday() != 6:
            continue
        summer = dt.datetime.combine(date, dt.time(17), new_york).dst()
        row = out["daylight" if summer else "standard"]
        row["sundays"] += 1
        row["with_row"] += day in have
    return out
