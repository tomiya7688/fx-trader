# {
#   "責務": {"test_aligned_level": "記号Bの観測が始まる前の日に、未来の水準を使わないことを確かめる"},
#   "補足": ["_aligned_level は、同じ日か直前の観測だけを使う。直前が無い日はnanにする"]
# }
import numpy as np

from fx_trader.macro_context.features import _aligned_level


# {
#   "責務": {"test_no_future_level_before_first_observation": "Bの最初の観測より前のAの日は、Bの先頭値を使わずnanにする"},
#   "処理": ["Aは5日、Bは3日目から始まる系列を作る", "Aの各日に合わせたBの水準を求める", "Bより前の2日はnan、3日目以降は同じ日か直前の値"],
#   "引数": [],
#   "戻り値": []
# }
def test_no_future_level_before_first_observation():
    days_a = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    days_b = np.array([12, 13, 14], dtype=np.int64)
    panel = {
        "^TNX": (days_a, np.array([4.0, 4.1, 4.2, 4.3, 4.4])),
        "^IRX": (days_b, np.array([3.0, 3.1, 3.2])),
    }
    level = _aligned_level(panel, "^TNX", "^IRX")
    # 12日より前は、まだ観測が無い。3.0(12日の値)を先に使うと未来の値になる
    assert np.isnan(level[0]) and np.isnan(level[1])
    assert np.allclose(level[2:], [3.0, 3.1, 3.2])
