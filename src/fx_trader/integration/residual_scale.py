"""日の損益の揺れを、説明の列で引いた残りの大きさと、価格差の推定の部品です。"""

import numpy as np


# {
#   "責務": {"residual_sd": "切片つきの最小二乗で説明の列を引き、残りの標準偏差を返す"},
#   "引数": {"y": "日の損益", "x": "説明の列(行は日、列は説明)"},
#   "戻り値": {"sd": "残りの標準偏差(不偏)"}
# }
def residual_sd(y: np.ndarray, x: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(y)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(np.std(y - design @ coef, ddof=1))


# {
#   "責務": {"abdi_ranaldo_bp": "高値、安値、終値の列から、実効の価格差(bp)を推定する"},
#   "処理": "終値と、同じ足と次の足の高安の中値(対数)の差の積を平均し、4倍の平方根を返す",
#   "引数": {"high": "高値", "low": "安値", "close": "終値"},
#   "戻り値": {"spread": "価格差(bp)。平均が負なら0、足が2本未満ならNaN"}
# }
def abdi_ranaldo_bp(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> float:
    if len(close) < 2:
        return float("nan")
    mid = (np.log(high) + np.log(low)) / 2
    c = np.log(close)
    s2 = 4 * np.mean((c[:-1] - mid[:-1]) * (c[:-1] - mid[1:]))
    return float(np.sqrt(max(s2, 0.0)) * 1e4)
