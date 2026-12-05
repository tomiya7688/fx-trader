import numpy as np
import pandas as pd

from fx_trader.integration.regime_forward import breakeven_bp, charge_trades, continuing


def frame():
    index = pd.Index([10, 11, 12, 13])
    return pd.DataFrame(
        {"a|x": [1.0, 2.0, 3.0, 4.0], "a|y": [1.0, 2.0, np.nan, np.nan], "a|z": [np.nan] * 4},
        index=index,
    )


def test_continuing_keeps_streams_with_a_value_on_or_after_the_end_day():
    assert continuing(frame(), 12).tolist() == [True, False, False]
    assert continuing(frame(), 11).tolist() == [True, True, False]


def test_continuing_looks_only_at_presence_not_at_values():
    changed = frame() * -100.0
    assert continuing(changed, 12).tolist() == continuing(frame(), 12).tolist()


def test_charge_trades_subtracts_cost_per_trade_and_keeps_missing_days():
    m = frame()
    trades = pd.DataFrame(
        {"a|x": [0.0, 1.0, 2.0, 3.0], "a|y": [5.0, np.nan, 7.0, 7.0]}, index=m.index
    )
    out = charge_trades(m, trades, 0.5)
    assert out["a|x"].tolist() == [1.0, 1.5, 2.0, 2.5]
    # 取引数が欠けた日は費用0、損益が欠けた日は欠けのまま
    assert out["a|y"].iloc[:2].tolist() == [-1.5, 2.0]
    assert out["a|y"].iloc[2:].isna().all()
    assert out["a|z"].isna().all()
    assert m["a|x"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_breakeven_interpolates_the_first_cost_where_the_difference_reaches_zero():
    assert breakeven_bp([0.0, 1.0, 2.0], [100.0, 50.0, -50.0]) == 1.5
    assert breakeven_bp([0.0, 1.0], [100.0, 20.0]) is None
    assert breakeven_bp([0.0, 1.0], [-5.0, 20.0]) == 0.0
