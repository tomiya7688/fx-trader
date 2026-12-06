import numpy as np
import pytest

from fx_trader.flows.trend_venue import (
    asset_signal,
    order_units,
    pnl_table,
    regime_labels,
    sharpe,
    shift_p,
)


# {
#   "責務": {"test_asset_signal_averages_and_drops_shorts": "向きの平均。買いだけは売りを0"},
#   "引数": [],
#   "戻り値": []
# }
def test_asset_signal_averages_and_drops_shorts():
    rules = [np.array([1.0, -1.0]), np.array([1.0, -1.0]), np.array([-1.0, 0.0])]
    assert np.allclose(asset_signal(rules, long_only=False), [1 / 3, -2 / 3])
    assert np.allclose(asset_signal(rules, long_only=True), [2 / 3, 0.0])


# {
#   "責務": {"test_order_units_rounds_toward_zero": "刻みへ切り捨て、最小の注文未満は0"},
#   "引数": [],
#   "戻り値": []
# }
def test_order_units_rounds_toward_zero():
    signal = np.array([1.0, -1.0, 1 / 3])
    price = np.array([15_000_000.0, 15_000_000.0, 18_000_000.0])
    units = order_units(signal, 50_000.0, price, minimum=0.001, step=0.001)
    assert np.allclose(units, [0.003, -0.003, 0.0])


# {
#   "責務": {"test_order_units_keeps_exact_multiple": "ちょうど刻みの倍数は、誤差で1つ減らさない"},
#   "引数": [],
#   "戻り値": []
# }
def test_order_units_keeps_exact_multiple():
    units = order_units(np.array([1.0]), 300.0, np.array([100.0]), minimum=0.1, step=0.1)
    assert np.allclose(units, [3.0])


# {
#   "責務": {"test_pnl_table_matches_hand_calculation": "費用の内訳と最後の閉じ"},
#   "引数": [],
#   "戻り値": []
# }
def test_pnl_table_matches_hand_calculation():
    units = np.array([2.0, -1.0, 5.0])
    price = np.array([100.0, 110.0, 120.0])
    crossings = np.array([1.0, 2.0])
    out = pnl_table(units, price, crossings, fee_bp=10.0, spread_bp=4.0, slip_bp=2.0, hold_bp=100.0)
    # 持つのは2(100→110)と-1(110→120)。3番目の判断は持たない
    assert np.allclose(out["gross"], [20.0, -10.0])
    # 売買の円: 建て200、反転3×110=330、最後の閉じ1×120=120
    traded = np.array([200.0, 330.0 + 120.0])
    assert np.allclose(out["fee"], traded * 10e-4)
    assert np.allclose(out["spread"], traded * 2e-4)
    assert np.allclose(out["slip"], traded * 1e-4)
    # 持ち越しはまたぐ回数と、次の値の時価
    assert np.allclose(out["holding"], [1 * 2 * 110 * 0.01, 2 * 1 * 120 * 0.01])
    cost = out["fee"] + out["spread"] + out["slip"] + out["holding"]
    assert np.allclose(out["net"], out["gross"] - cost)


# {
#   "責務": {"test_pnl_table_ignores_later_prices": "後の値を変えても前の損益は同じ"},
#   "引数": [],
#   "戻り値": []
# }
def test_pnl_table_ignores_later_prices():
    rng = np.random.default_rng(1)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 50)))
    units = order_units(np.sign(rng.normal(size=50)), 1000.0, price, 0.01, 0.01)
    args = dict(fee_bp=5.0, spread_bp=2.0, slip_bp=0.0, hold_bp=4.0)
    base = pnl_table(units, price, np.ones(49), **args)
    changed = price.copy()
    changed[30:] *= 2.0
    again = pnl_table(units, changed, np.ones(49), **args)
    assert np.allclose(base["net"][:29], again["net"][:29])


# {
#   "責務": {"test_pnl_table_rejects_bad_length": "長さの食い違いは誤り"},
#   "引数": [],
#   "戻り値": []
# }
def test_pnl_table_rejects_bad_length():
    with pytest.raises(ValueError):
        pnl_table(np.zeros(3), np.ones(3), np.ones(3), 0.0, 0.0, 0.0, 0.0)


# {
#   "責務": {"test_shift_p_finds_planted_timing": "当たる向きは小さい確率"},
#   "引数": [],
#   "戻り値": []
# }
def test_shift_p_finds_planted_timing():
    rng = np.random.default_rng(5)
    change = rng.normal(0, 1, 600)
    noise = np.sign(rng.normal(size=600))

    def score(signal):
        return sharpe(signal * change)

    good = np.where(rng.random(600) < 0.3, np.sign(change), noise)
    assert shift_p(good[:, None], lambda s: score(s[:, 0]), min_shift=30) < 0.01
    assert shift_p(noise[:, None], lambda s: score(s[:, 0]), min_shift=30) > 0.05


# {
#   "責務": {"test_shift_p_counts_all_allowed_shifts": "ずらし幅の下限を守り、1を足して数える"},
#   "引数": [],
#   "戻り値": []
# }
def test_shift_p_counts_all_allowed_shifts():
    seen = []

    def score(signal):
        seen.append(int(np.argmax(signal[:, 0])))
        return 0.0

    signal = np.zeros((10, 1))
    signal[0] = 1.0
    assert shift_p(signal, score, min_shift=3) == 1.0
    assert seen == [0, 3, 4, 5, 6, 7]


# {
#   "責務": {"test_regime_labels_use_past_only": "局面は後の値で変わらない"},
#   "引数": [],
#   "戻り値": []
# }
def test_regime_labels_use_past_only():
    rng = np.random.default_rng(7)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
    trend, high = regime_labels(price, trend_days=90, vol_days=30)
    changed = price.copy()
    changed[200:] *= np.exp(np.cumsum(rng.normal(0, 0.2, 100)))
    trend2, high2 = regime_labels(changed, trend_days=90, vol_days=30)
    assert np.array_equal(trend[:200], trend2[:200]) and np.array_equal(high[:200], high2[:200])
    assert trend[150] == int(price[150] > price[60])
    assert trend[10] == -1 and high[10] == -1
