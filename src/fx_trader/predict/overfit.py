# {
#   "責務": {"overfit": "偶然良い条件を選んだ確率(PBO)を、組み合わせ対称の交差検証で求める"},
#   "補足": [
#     "日を区切りに分け、半分を前半、残りを後半にする全部の組を数えます",
#     "前半で一番良い条件の、後半の順位の割合ωについて、ln(ω÷(1−ω))が0以下の割合です"
#   ]
# }
from itertools import combinations
from typing import Any

import numpy as np

from fx_trader.predict.config import OrchestrationConfig

_DEFAULT_MIN_DAYS = OrchestrationConfig().pbo_min_days


# {
#   "責務": {"pbo": "日ごとの損益の表から、偶然良い条件を選んだ確率を求める"},
#   "処理": [
#     "表の形と値、区切りの数を調べる",
#     "日の数が下限か区切りの数に足りないか、条件が2未満なら、判定できないにする",
#     "日を順に区切りに分け、区切りごとの合計、勝ちの日の数、最悪の日、負けた日の合計を求める",
#     "区切りの半分を前半にする全部の組で、前半と後半の平均を求めて確率にする",
#     "目的の指定があれば、組み合わせの目的の順でも確率を求め、大きい方を確率にする"
#   ],
#   "引数": {
#     "daily": "行が日、列が条件の損益(円)", "blocks": "日を分ける数(2以上の偶数)",
#     "min_days": "判定に必要な日の数",
#     "goal": "(勝ちの日の割合の下限, 日の損失の上限の円)。Noneは平均だけで順位を付ける"
#   },
#   "戻り値": {
#     "result": [
#       "probability、determinable、days、conditions、blocks、splits、",
#       "by_mean、by_objective、reason"
#     ]
#   },
#   "エラー": {"ValueError": "表が2次元でないか有限でない値がある、区切りの数が偶数でない"},
#   "補足": [
#     "順位は小さい方から数え、同じ値は平均の順位にします。ωは順位÷(条件の数+1)です",
#     "前半の一番が複数ある場合は、後半の順位が一番低い条件を数えます(確率が大きくなる側)"
#   ]
# }
def pbo(
    daily: np.ndarray,
    blocks: int,
    *,
    min_days: int = _DEFAULT_MIN_DAYS,
    goal: tuple[float, float] | None = None,
) -> dict[str, Any]:
    values = np.asarray(daily, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("日ごとの損益は、有限の値の、日×条件の表にします")
    if blocks < 2 or blocks % 2:
        raise ValueError(f"区切りの数は2以上の偶数にします: {blocks}")
    days, conditions = values.shape
    result: dict[str, Any] = {
        "probability": None,
        "determinable": False,
        "days": days,
        "conditions": conditions,
        "blocks": blocks,
        "splits": 0,
        "by_mean": None,
        "by_objective": None,
        "reason": None,
    }
    needed = max(min_days, blocks)
    if days < needed:
        return result | {"reason": f"日が足りません: {days}日(必要{needed}日)"}
    if conditions < 2:
        return result | {"reason": f"条件が足りません: {conditions}件(必要2件)"}
    parts = [values[index] for index in np.array_split(np.arange(days), blocks)]
    chosen = list(combinations(range(blocks), blocks // 2))
    first = np.zeros((len(chosen), blocks), dtype=bool)
    for number, picked in enumerate(chosen):
        first[number, list(picked)] = True
    first_stats, second_stats = _split_stats(parts, first), _split_stats(parts, ~first)
    by_mean = _overfit_share([first_stats["mean"]], [second_stats["mean"]])
    by_objective = None
    if goal is not None:
        by_objective = _overfit_share(
            _objective_keys(first_stats, goal), _objective_keys(second_stats, goal)
        )
    worst = by_mean if by_objective is None else max(by_mean, by_objective)
    return result | {
        "probability": worst,
        "determinable": True,
        "splits": len(chosen),
        "by_mean": by_mean,
        "by_objective": by_objective,
    }


# {
#   "責務": {"_split_stats": "区切りの選び方ごと、条件ごとの成績を求める"},
#   "処理": [
#     "区切りを順に足して、日の数、合計、勝ちの日の数、最悪の日、負けた日の合計と数を求める",
#     "平均、勝ちの日の割合、負けた日の平均にする。負けた日がなければ0"
#   ],
#   "引数": {"parts": "区切りごとの日×条件の損益", "picked": "分け方×区切りの、使う区切りはTrue"},
#   "戻り値": {"stats": "分け方×条件のmean、ratio、worst、loss"},
#   "補足": [
#     "行列の積は列ごとに足す順が変わり得るので、区切りごとに足します。",
#     "同じ列の値は、必ず同じ値になります"
#   ]
# }
def _split_stats(parts: list[np.ndarray], picked: np.ndarray) -> dict[str, np.ndarray]:
    shape = (len(picked), parts[0].shape[1])
    days = np.zeros((shape[0], 1))
    total, wins, lost, losses = (np.zeros(shape) for _ in range(4))
    worst = np.full(shape, np.inf)
    for number, part in enumerate(parts):
        use = picked[:, number, None]
        days += use * len(part)
        total += np.where(use, part.sum(axis=0), 0.0)
        wins += np.where(use, (part > 0).sum(axis=0), 0)
        lost += np.where(use, np.minimum(part, 0.0).sum(axis=0), 0.0)
        losses += np.where(use, (part < 0).sum(axis=0), 0)
        worst = np.where(use, np.minimum(worst, part.min(axis=0)), worst)
    return {
        "mean": total / days,
        "ratio": wins / days,
        "worst": worst,
        "loss": np.divide(lost, losses, out=np.zeros(shape), where=losses > 0),
    }


# {
#   "責務": {"_objective_keys": "分け方と条件ごとの成績を、組み合わせの目的の順の値にする"},
#   "処理": [
#     "勝ちの日の割合(下限で頭打ち)、最悪の日が上限以内か、1日の平均、負けた日の平均にする"
#   ],
#   "引数": {"stats": "_split_statsの成績", "goal": "(勝ちの日の割合の下限, 日の損失の上限の円)"},
#   "戻り値": {"keys": "先の値ほど優先する、分け方×条件の値の一覧"},
#   "補足": ["portfolio.objectiveと同じ順です"]
# }
def _objective_keys(stats: dict[str, np.ndarray], goal: tuple[float, float]) -> list[np.ndarray]:
    target, limit = goal
    return [
        np.minimum(stats["ratio"], target),
        (stats["worst"] >= -limit).astype(np.float64),
        stats["mean"],
        stats["loss"],
    ]


# {
#   "責務": {"_overfit_share": "前半の一番が後半で真ん中以下になる分け方の割合を求める"},
#   "処理": [
#     "分け方ごとに、前半の値の順で一番の条件を選ぶ",
#     "後半の値の順で、条件の順位を小さい方から付ける。同じ値は平均の順位にする",
#     "一番の条件の順位の割合ωが0.5以下(ln(ω÷(1−ω))が0以下)の分け方を数える"
#   ],
#   "引数": {
#     "first": "前半の、先の値ほど優先する分け方×条件の値", "second": "後半の同じ形の値"
#   },
#   "戻り値": {"share": "数えた分け方の割合"}
# }
def _overfit_share(first: list[np.ndarray], second: list[np.ndarray]) -> float:
    splits, conditions = first[0].shape
    best = np.ones((splits, conditions), dtype=bool)
    for key in first:
        masked = np.where(best, key, -np.inf)
        best &= masked == masked.max(axis=1, keepdims=True)
    positions = np.arange(1, conditions + 1)
    count = 0
    for number in range(splits):
        keys = np.stack([key[number] for key in second])
        # lexsortは最後の行を最優先にする
        order = np.lexsort(keys[::-1])
        ordered = keys[:, order]
        changed = (ordered[:, 1:] != ordered[:, :-1]).any(axis=0)
        group = np.concatenate(([0], np.cumsum(changed)))
        average = np.bincount(group, weights=positions) / np.bincount(group)
        rank = np.empty(conditions)
        rank[order] = average[group]
        # ω=順位÷(条件の数+1)が0.5以下
        count += int(rank[best[number]].min() * 2 <= conditions + 1)
    return count / splits
