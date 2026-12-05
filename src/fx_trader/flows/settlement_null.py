# ruff: noqa: E501
# {
#   "責務": {"settlement_null": "決まった時刻の売買を、近くの設定の格子と暦の帰無で調べる部品"},
#   "補足": ["設計は docs/verification/20261205-settlement-null.md。評価用で、発注はしません"]
# }
import datetime as dt

import numpy as np

MIN_MS = 60_000


# {
#   "責務": {"variant_matrix": "日と設定の表を、組の平均の費用後bpで作る"},
#   "処理": [
#     "売り(-1)は建ての分の買値の始値で売り、返しの分の売値の始値で買い戻します。買い(+1)は逆です",
#     "手数料を引き、値のある組だけを平均します。値のある組が無い日はNaNです"
#   ],
#   "引数": {"data": "組→(分の開始ミリ秒→買値, 同じ形の売値)", "anchors": "基準の分の開始ミリ秒", "variants": "(建ての分, 持つ分, 向き)の列", "fee_bp": "往復の手数料bp"},
#   "戻り値": {"matrix": "日×設定"}
# }
def variant_matrix(data: dict, anchors, variants, fee_bp: float) -> np.ndarray:
    anchors = np.asarray(anchors, dtype=np.int64)
    total = np.zeros((anchors.size, len(variants)))
    count = np.zeros_like(total)
    for bid, ask in data.values():
        cache: dict = {}
        # 分ごとの値の列は、設定の間で使い回します
        for j, (entry, hold, side) in enumerate(variants):
            found = []
            for minute in (entry, entry + hold):
                if minute not in cache:
                    stamps = (anchors + minute * MIN_MS).tolist()
                    cache[minute] = tuple(
                        np.array([book.get(t, np.nan) for t in stamps]) for book in (bid, ask)
                    )
                found.append(cache[minute])
            (bid_in, ask_in), (bid_out, ask_out) = found
            if side < 0:
                value = (bid_in / ask_out - 1) * 1e4 - fee_bp
            else:
                value = (bid_out / ask_in - 1) * 1e4 - fee_bp
            have = np.isfinite(value)
            total[have, j] += value[have]
            count[have, j] += 1
    with np.errstate(invalid="ignore"):
        return total / count


# {
#   "責務": {"masked_tstats": "日の選び方ごと、設定ごとの、平均のt値を返す"},
#   "処理": ["欠けた値は除きます。2日未満か散らばりが0なら0です"],
#   "引数": {"matrix": "日×設定", "masks": "選び方×日の真偽"},
#   "戻り値": {"t": "選び方×設定"}
# }
def masked_tstats(matrix: np.ndarray, masks: np.ndarray) -> np.ndarray:
    have = np.isfinite(matrix)
    value = np.where(have, matrix, 0.0)
    weight = masks.astype(float)
    count = weight @ have.astype(float)
    total = weight @ value
    square = weight @ (value**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        variance = np.maximum(square - count * mean**2, 0.0) / (count - 1)
        t = mean / np.sqrt(variance / count)
    return np.where((count >= 2) & np.isfinite(t), t, 0.0)


# {
#   "責務": {"calendar_masks": "月ごとの日の数を保ったまま、日を引き直した選び方を作る"},
#   "引数": {"month": "日ごとの月の番号", "picked": "実際に選んだ日の真偽", "draws": "引く回数", "seed": "乱数の種"},
#   "戻り値": {"masks": "回数×日の真偽"}
# }
def calendar_masks(month, picked, draws: int, seed: int) -> np.ndarray:
    month, picked = np.asarray(month), np.asarray(picked, bool)
    rng = np.random.default_rng(seed)
    masks = np.zeros((draws, month.size), bool)
    for m in np.unique(month):
        place = np.flatnonzero(month == m)
        k = int(picked[place].sum())
        if k == 0:
            continue
        order = np.argsort(rng.random((draws, place.size)), axis=1)[:, :k]
        np.put_along_axis(masks, place[order], True, axis=1)
    return masks


# {
#   "責務": {"calendar_test": "固定の設定の成績が、同じ数の日を月内で引き直した帰無でどれだけ珍しいかを返す"},
#   "処理": [
#     "single_p は固定の設定だけの分布、family_p は全部の設定の最大の分布と比べます",
#     "確率は (超えた回数+1)/(回数+1) です"
#   ],
#   "引数": {"matrix": "日×設定", "month": "日ごとの月の番号", "picked": "実際の日", "fixed": "固定の設定の列の番号", "draws": "回数", "seed": "乱数の種"},
#   "戻り値": {"found": "t値、帰無の分位、確率"}
# }
def calendar_test(matrix, month, picked, fixed: int, draws: int, seed: int) -> dict:
    observed = masked_tstats(matrix, np.asarray(picked, bool)[None, :])[0]
    null = masked_tstats(matrix, calendar_masks(month, picked, draws, seed))
    mine, best = float(observed[fixed]), null.max(axis=1)
    return {
        "t": mine,
        "rank_of_fixed": int((observed > mine).sum()) + 1,
        "best_t": float(observed.max()),
        "best_column": int(observed.argmax()),
        "null_single_q95": float(np.quantile(null[:, fixed], 0.95)),
        "null_family_q95": float(np.quantile(best, 0.95)),
        "single_p": float((1 + (null[:, fixed] >= mine).sum()) / (1 + draws)),
        "family_p": float((1 + (best >= mine).sum()) / (1 + draws)),
    }


# {
#   "責務": {"effective_trials": "設定どうしの相関の固有値から、独立な試行に直した数を返す"},
#   "処理": ["全部の設定の値がある日だけを使い、(固有値の和)^2 / 固有値の2乗の和にします"],
#   "引数": {"matrix": "日×設定"},
#   "戻り値": {"count": "1以上、列の数以下"}
# }
def effective_trials(matrix) -> float:
    full = matrix[np.isfinite(matrix).all(axis=1)]
    weights = np.linalg.eigvalsh(np.corrcoef(full, rowvar=False))
    return float(weights.sum() ** 2 / (weights**2).sum())


# {
#   "責務": {"shifted_days": "選んだ日を営業日でずらした対照の日を返す"},
#   "処理": ["ずらした先が範囲の外か、選んだ日に当たる時は除きます"],
#   "引数": {"days": "営業日の昇順の列", "picked": "選んだ日の集合", "shift": "ずらす営業日の数"},
#   "戻り値": {"found": "日の昇順の列"}
# }
def shifted_days(days: list[dt.date], picked: set, shift: int) -> list[dt.date]:
    found = set()
    for i, day in enumerate(days):
        j = i + shift
        if day in picked and 0 <= j < len(days) and days[j] not in picked:
            found.add(days[j])
    return sorted(found)
