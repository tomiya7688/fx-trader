"""合図ごとの期待値の部品を、合成した取引で確かめます。"""

import numpy as np
import pytest

from fx_trader.flows import ev_model


# {
#   "責務": {"test_trailing_uses_only_closed_trades": "合図より後に決済した取引は成績に入らない"},
#   "引数": {},
#   "戻り値": []
# }
def test_trailing_uses_only_closed_trades():
    symbol = np.zeros(3, dtype=int)
    signal_s = np.array([100, 200, 300])
    close_s = np.array([150, 250, 350])
    net = np.array([10.0, 20.0, 30.0])
    mean, count = ev_model.trailing_performance(symbol, signal_s, close_s, net, window=5)
    assert count.tolist() == [0, 1, 2]
    assert mean.tolist() == [0.0, 10.0, 15.0]
    # 後の取引の値を変えても、前の合図の成績は変わらない
    net2 = net.copy()
    net2[2] = -999.0
    mean2, _ = ev_model.trailing_performance(symbol, signal_s, close_s, net2, window=5)
    assert mean2.tolist() == mean.tolist()


# {
#   "責務": {"test_walk_forward_trains_only_before_the_month": "予想の月より後の値を変えても、その月の予想は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_walk_forward_trains_only_before_the_month():
    rng = np.random.default_rng(0)
    n = 600
    signal_s = np.sort(rng.integers(0, 6 * 86400 * 30, n))
    close_s = signal_s + 300
    x = rng.normal(size=(n, 3))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.1, n)
    edges = np.arange(0, 7) * 86400 * 30
    base = ev_model.walk_forward(x, y, signal_s, close_s, edges, 1.0, 60.0, 50)
    y2 = y.copy()
    y2[signal_s >= edges[4]] = 1000.0  # 4か月目以降の値を壊す
    other = ev_model.walk_forward(x, y2, signal_s, close_s, edges, 1.0, 60.0, 50)
    early = signal_s < edges[4]
    np.testing.assert_allclose(base[early], other[early], equal_nan=True)
    # 学習が足りない最初の月は予想しない。後の月は、特徴量の効きを当てられる
    assert np.isnan(base[signal_s < edges[1]]).all()
    late = (signal_s >= edges[3]) & (signal_s < edges[4])
    assert np.corrcoef(base[late], y[late])[0, 1] > 0.95


# {
#   "責務": {"test_take_first_respects_open_position": "建玉がある間の合図は捨て、基準以下は建てない"},
#   "引数": {},
#   "戻り値": []
# }
def test_take_first_respects_open_position():
    pred = np.array([5.0, 9.0, 0.5, 4.0])
    signal_s = np.array([10, 20, 400, 410])
    close_s = np.array([310, 320, 700, 710])
    taken = ev_model.take_first(pred, signal_s, close_s, margin=1.0)
    assert taken.tolist() == [0, 3]


# {
#   "責務": {"test_fit_ridge_recovers_slope": "重みが同じなら、傾きを近い値で当てる"},
#   "引数": {},
#   "戻り値": []
# }
def test_fit_ridge_recovers_slope():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = 3.0 * x[:, 1] + 1.0
    model = ev_model.fit_ridge(x, y, np.ones(500), alpha=0.01)
    assert ev_model.predict_ridge(model, np.array([[0.0, 1.0]]))[0] == pytest.approx(4.0, abs=0.05)


# {
#   "責務": {"test_gbdt_walk_forward_uses_only_earlier_trades": "予想の月より後の値を変えても、その月の予想は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_gbdt_walk_forward_uses_only_earlier_trades():
    rng = np.random.default_rng(2)
    n = 3000
    signal_s = np.sort(rng.integers(0, 6 * 86400 * 30, n))
    close_s = signal_s + 300
    x = rng.normal(size=(n, 3))
    y = 3.0 * (x[:, 0] > 0) + rng.normal(0, 0.1, n)
    edges = np.arange(0, 7) * 86400 * 30
    base = ev_model.walk_forward_gbdt(x, y, signal_s, close_s, edges, 60.0, 300, threads=1)
    y2 = y.copy()
    y2[signal_s >= edges[4]] = 1000.0
    other = ev_model.walk_forward_gbdt(x, y2, signal_s, close_s, edges, 60.0, 300, threads=1)
    early = signal_s < edges[4]
    np.testing.assert_allclose(base[early], other[early], equal_nan=True)
    late = (signal_s >= edges[3]) & (signal_s < edges[4])
    assert np.corrcoef(base[late], y[late])[0, 1] > 0.8


# {
#   "責務": {"test_curve_learns_symbol_specific_slope": "銘柄ごとに、強さと値幅の関係を別々に当てる。後の値は使わない"},
#   "引数": {},
#   "戻り値": []
# }
def test_curve_learns_symbol_specific_slope():
    rng = np.random.default_rng(3)
    n = 4000
    signal_s = np.sort(rng.integers(0, 6 * 86400 * 30, n))
    close_s = signal_s + 300
    symbol = rng.integers(0, 2, n)
    cell = np.zeros(n, dtype=int)
    strength = rng.uniform(0, 10, n)
    y = np.where(symbol == 0, strength - 5.0, -3.0) + rng.normal(0, 0.5, n)
    edges = np.arange(0, 7) * 86400 * 30
    pred = ev_model.walk_forward_curve(
        symbol, cell, strength, y, signal_s, close_s, edges, 90.0, 50.0, 200
    )
    late = signal_s >= edges[3]
    up = late & (symbol == 0) & (strength > 8)
    flat = late & (symbol == 1) & (strength > 8)
    assert pred[up].mean() > 1.5
    assert pred[flat].mean() < -2.0
    y2 = y.copy()
    y2[signal_s >= edges[4]] = 1000.0
    other = ev_model.walk_forward_curve(
        symbol, cell, strength, y2, signal_s, close_s, edges, 90.0, 50.0, 200
    )
    early = signal_s < edges[4]
    np.testing.assert_allclose(pred[early], other[early], equal_nan=True)


# {
#   "責務": {"test_generic_model_walk_forward_no_lookahead_and_per_symbol": "任意のsklearn形式のモデルの歩進が、後の値を使わず、銘柄別の学習で銘柄ごとの関係を当てる"},
#   "引数": {},
#   "戻り値": []
# }
def test_generic_model_walk_forward_no_lookahead_and_per_symbol():
    from sklearn.ensemble import ExtraTreesRegressor

    rng = np.random.default_rng(3)
    n = 4000
    signal_s = np.sort(rng.integers(0, 6 * 86400 * 30, n))
    close_s = signal_s + 300
    sym = rng.integers(0, 2, n)
    x = rng.normal(size=(n, 2))
    # 銘柄0は x0 が効き、銘柄1は逆向きに効く(全体で1本の線では当たらない)
    y = np.where(sym == 0, 3.0, -3.0) * (x[:, 0] > 0) + rng.normal(0, 0.1, n)
    edges = np.arange(0, 7) * 86400 * 30

    def make():
        return ExtraTreesRegressor(n_estimators=40, min_samples_leaf=20, random_state=0, n_jobs=1)

    base = ev_model.walk_forward_model(make, x, y, signal_s, close_s, edges, 60.0, 300, symbol=sym)
    y2 = y.copy()
    y2[signal_s >= edges[4]] = 1000.0
    other = ev_model.walk_forward_model(
        make, x, y2, signal_s, close_s, edges, 60.0, 300, symbol=sym
    )
    early = signal_s < edges[4]
    np.testing.assert_allclose(base[early], other[early], equal_nan=True)
    late = (signal_s >= edges[3]) & (signal_s < edges[4])
    assert np.corrcoef(base[late], y[late])[0, 1] > 0.8
