"""複数の乱数の種の予想を平均する部品。設計は docs/features/prediction-scoreboard.md の版4。"""

from collections.abc import Sequence
from dataclasses import fields, replace

import numpy as np

from fx_trader.predict.scoreboard import Predictions

# 模型の出力。これ以外の列はデータから決まるので、種の間で同じでなければならない
_MODEL = ("p_up", "size", "low", "high")


# {
#   "責務": {"average": "同じ行の複数の予想から、模型の出力を行ごとに平均した予想を作る"},
#   "処理": ["模型の出力でない列が全部同じことを確かめる", "確率、大きさ、範囲の両端を平均する"],
#   "引数": {"predictions": "種ごとの予想(同じ行の順)"},
#   "戻り値": {"mean": "平均した予想"},
#   "エラー": ["予想が無い、またはデータの列が違う時はValueError"]
# }
def average(predictions: Sequence[Predictions]) -> Predictions:
    if not predictions:
        raise ValueError("予想がありません")
    first = predictions[0]
    for other in predictions[1:]:
        for field in fields(Predictions):
            if field.name in _MODEL:
                continue
            if not np.array_equal(getattr(first, field.name), getattr(other, field.name)):
                raise ValueError(f"種の間で{field.name}が違います")
    return replace(
        first,
        **{name: np.mean([getattr(p, name) for p in predictions], axis=0) for name in _MODEL},
    )


# {
#   "責務": {"require_backend": "固定した学習の道具で学ぶことを確かめる"},
#   "引数": {"used": "実際に使う道具の名前", "required": "固定した道具の名前"},
#   "戻り値": [],
#   "エラー": ["違う道具はValueError"]
# }
def require_backend(used: str, required: str) -> None:
    if used != required:
        raise ValueError(f"学習の道具が固定条件と違います: {used}(固定は{required})")
