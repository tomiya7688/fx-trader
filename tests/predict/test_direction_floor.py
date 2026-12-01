# {
#   "責務": {"test_direction_floor": "費用に満たない動きを向きの学習から除く設定を確かめる"}
# }
import numpy as np

from fx_trader.predict.evaluate import _beyond


# {
#   "責務": {"test_beyond_keeps_sign_when_zero": "倍数が0なら符号そのものを返すことを確かめる"},
#   "処理": ["小さな動きも符号が残る"],
#   "引数": {},
#   "戻り値": []
# }
def test_beyond_keeps_sign_when_zero():
    change = np.array([0.5, -0.05, 0.0])
    np.testing.assert_array_equal(_beyond(change, np.full(3, 0.1), 0.0), [1.0, -1.0, 0.0])


# {
#   "責務": {"test_beyond_drops_small_moves": "倍数×スプレッド以下の動きを0にすることを確かめる"},
#   "処理": ["2倍のスプレッド(0.2)以下は0、超えた動きは符号"],
#   "引数": {},
#   "戻り値": []
# }
def test_beyond_drops_small_moves():
    change = np.array([0.5, -0.05, 0.2, -3.0])
    np.testing.assert_array_equal(_beyond(change, np.full(4, 0.1), 2.0), [1.0, 0.0, 0.0, -1.0])
