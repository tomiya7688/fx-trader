# 較正の期待較正誤差(ECE)が、非有限値の行で正しく求まることを確かめる回帰テスト。
# 以前は非有限の確率の行を区画から落としても、分母の件数に数えたままだった。
# そのためECEが過小に出ていた。
import math

import numpy as np

from fx_trader.predict.calibration import ece


# {
#   "責務": {
#     "test_ece_nonfinite_rows": "非有限の行を除いて正規化したECEになることを確かめる"
#   },
#   "処理": [
#     "有限の行だけでECEを求める",
#     "同じ有限の行に非有限の行を1つ足して求める",
#     "両方が一致することを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_ece_ignores_nonfinite_rows_and_normalizes_by_finite_rows() -> None:
    p = np.array([0.5, 0.5, 0.9, 0.1])
    up = np.array([1, 0, 1, 0])
    base = ece(p, up)
    with_nan = ece(np.r_[p, math.nan], np.r_[up, 1])
    assert math.isclose(with_nan, base, rel_tol=1e-12)


# {
#   "責務": {"test_ece_all_nonfinite_returns_nan": "有限の行が1つも無いときはnanを返す"},
#   "処理": ["全部が非有限の入力でECEを求め、nanになることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_ece_all_nonfinite_returns_nan() -> None:
    assert math.isnan(ece(np.array([math.nan, math.nan]), np.array([1, 0])))
