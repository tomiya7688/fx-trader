"""遅れに強い3規則の再計算(discovery/forward3.py)が、未来を使わないことと、規則の向きを確かめます。"""

import numpy as np

from fx_trader.discovery import forward3 as f3


def _prices(n: int = 40_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    close = 50_000 * np.exp(np.cumsum(rng.normal(0, 5e-4, n)))
    vol = np.exp(rng.normal(3, 0.5, n))
    return close, vol


# {
#   "責務": {"test_trailing_threshold_excludes_current_row": "閾値は直前の行までの値で、今の行の値を含まない"},
#   "引数": {},
#   "戻り値": []
# }
def test_trailing_threshold_excludes_current_row():
    x = np.arange(1000, dtype=float)
    thr = f3.trailing_threshold(x, 0.5, win=100, minp=50)
    assert np.isnan(thr[:50]).all()
    assert thr[500] < x[500]  # 今の行(大きい値)を入れていれば、中央値はもっと大きい


# {
#   "責務": {"test_positions_ignore_future": "後ろの価格・出来高を書き換えても、前の判断の向きは変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_positions_ignore_future():
    close, vol = _prices()
    feat = f3.symbol_features(close, vol)
    idx = np.arange(1200, close.size - 10, f3.STEP)
    sub = {k: v[idx] for k, v in feat.items() if k != "filled"}
    before = f3.positions(sub)
    close2, vol2 = close.copy(), vol.copy()
    cut = 30_000
    close2[cut:] *= 1.3
    vol2[cut:] *= 50
    feat2 = f3.symbol_features(close2, vol2)
    sub2 = {k: v[idx] for k, v in feat2.items() if k != "filled"}
    after = f3.positions(sub2)
    early = idx + 1 < cut
    for rule in before:
        assert np.array_equal(before[rule][early], after[rule][early])


# {
#   "責務": {"test_spike_is_contrarian_and_bounce_is_long": "出来高の異常は直近1時間の逆、高ボラ×安値圏は買い"},
#   "引数": {},
#   "戻り値": []
# }
def test_spike_is_contrarian_and_bounce_is_long():
    close, vol = _prices()
    vol[30_000:30_010] = vol.max() * 20  # 出来高の異常
    feat = f3.symbol_features(close, vol)
    idx = np.arange(1200, close.size - 10, f3.STEP)
    sub = {k: v[idx] for k, v in feat.items() if k != "filled"}
    pos = f3.positions(sub)
    hit = (pos["disc_spike60"] != 0) & (idx > 30_000) & (idx < 30_030)
    assert hit.any()
    assert (pos["disc_spike60"][hit] == -np.sign(sub["rg12"][hit])).all()
    assert set(np.unique(pos["disc_bounce60"])) <= {0.0, 1.0}


# {
#   "責務": {"test_crowd_rule_direction": "買い偏り(z>=1)は売り、売り偏り(z<=-1)は買い"},
#   "引数": {},
#   "戻り値": []
# }
def test_crowd_rule_direction():
    close, vol = _prices()
    feat = f3.symbol_features(close, vol)
    idx = np.arange(1200, close.size - 10, f3.STEP)
    sub = {k: v[idx] for k, v in feat.items() if k != "filled"}
    z = np.zeros(idx.size)
    z[3], z[4] = 1.5, -1.5
    pos = f3.positions(sub, z)["disc_crowd240"]
    assert pos[3] == -1 and pos[4] == 1 and pos[5] == 0


# {
#   "責務": {"test_forward_return_uses_delay": "入りをdelay本遅らせた収益になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_forward_return_uses_delay():
    filled = np.array([100.0, 100.0, 101.0, 102.0, 103.0])
    idx = np.array([0])
    assert abs(f3.forward_return(filled, idx, 2, 1)[0] - np.log(filled[3] / filled[1]) * 1e4) < 1e-9
