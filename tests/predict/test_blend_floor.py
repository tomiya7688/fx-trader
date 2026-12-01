# 適応の合算で、少件数と極小のばらつきに重みが集中しないことのテスト
import numpy as np

from fx_trader.predict.blend import _score


def test_two_trades_do_not_give_a_score():
    weight = np.array([2.0])
    # 2件が同じ値(ばらつき0)でも、件数が足りないので成績は0
    assert _score(weight, np.array([2.0]), np.array([2.0]), np.array([2.0])).tolist() == [0.0]


def test_tiny_spread_does_not_dominate():
    n = 100.0
    # 平均1、ばらつきが1e-6の予想役と、平均0.2、ばらつき1の予想役
    tiny = _score(np.array([n]), np.array([n * 1.0]), np.array([n * (1 + 1e-12)]), np.array([n]))
    ordinary = _score(np.array([n]), np.array([n * 0.2]), np.array([n * 1.04]), np.array([n]))
    assert tiny[0] <= 1.0
    # 上限と下限があるので、極小のばらつきの予想役が桁違いに大きくならない
    assert tiny[0] < 10 * max(ordinary[0], 0.1)
