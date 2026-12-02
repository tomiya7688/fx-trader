import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.labels import barrier_labels, make_labels
from fx_trader.predict.series import Series

# 2024-01-03(水)10:00 日本時間。取引日の途中で、全決済まで十分ある
_START = 1_704_243_600_000


def _series(close, high=None, low=None, spread=0.001):
    close = np.asarray(close, dtype=np.float64)
    n = len(close)
    ts = _START + np.arange(n, dtype=np.int64) * MINUTE_MS
    high = close + 0.0 if high is None else np.asarray(high, dtype=np.float64)
    low = close + 0.0 if low is None else np.asarray(low, dtype=np.float64)
    return Series(ts, close.copy(), high, low, close, np.full(n, spread))


def test_barrier_first_touch_beats_close():
    # 上に0.5触れた後に、下へ下がって終わる。終値の差は負、壁の正解は+幅
    close = [100.0, 100.2, 100.4, 100.1, 99.8, 99.7] + [99.7] * 20
    high = [100.0, 100.2, 100.6, 100.1, 99.8, 99.7] + [99.7] * 20
    s = _series(close, high=high)
    index = np.array([0])
    base = make_labels(s, index, 15)
    barrier = barrier_labels(s, index, 15, np.array([0.5]))
    assert base.change[0] < 0 and base.direction[0] == -1
    assert barrier.change[0] == 0.5 and barrier.direction[0] == 1
    assert barrier.valid.tolist() == base.valid.tolist()


def test_barrier_no_touch_and_ambiguous_and_zero_width():
    close = [100.0] + [100.1] * 25
    s = _series(close)
    index = np.array([0])
    # 届かなければ従来と同じ
    same = barrier_labels(s, index, 15, np.array([1.0]))
    assert np.allclose(same.change, make_labels(s, index, 15).change)
    # 幅0は従来のまま
    zero = barrier_labels(s, index, 15, np.array([0.0]))
    assert np.allclose(zero.change, make_labels(s, index, 15).change)
    # 同じ足で上下とも届く場合は、その足の終値との差
    high = [100.0, 101.0] + [100.1] * 24
    low = [100.0, 99.0] + [100.1] * 24
    both = barrier_labels(_series(close, high=high, low=low), index, 15, np.array([0.5]))
    assert np.isclose(both.change[0], 0.1)


def test_barrier_does_not_look_past_label_end():
    # 正解の終わり(15分)の後に触れても使わない
    close = [100.0] + [100.0] * 15 + [102.0] * 10
    s = _series(close)
    out = barrier_labels(s, np.array([0]), 15, np.array([1.0]))
    assert out.change[0] == make_labels(s, np.array([0]), 15).change[0]
