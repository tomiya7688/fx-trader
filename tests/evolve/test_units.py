"""判断の単位の表のテスト。円は費用の正本の後で、未来の列を持たないことを確かめる。"""

import numpy as np
import pandas as pd
import pytest

from fx_trader.evolve import units

HOLD = {"r1": 10, "r2": 60}


def _raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": [2_000_000, 1_000_000, 3_000_000],
            "sym": ["A", "A", "B"],
            "rule": ["r2", "r1", "r1"],
            "dir": [1, -1, 1],
            "net": [5.0, -3.0, 2.0],  # 表の費用後(bp)
        }
    )


def _cost(sym, ts, hold_ms, notional, quantile="median"):
    return np.full(len(ts), 1.5)


def test_units_rebuilt_with_canonical_cost():
    t = units.build_units(
        _raw(), HOLD, table_cost_bp=1.0, delay_ms=300_000, cost_bp=_cost, notional_yen=50_000
    )
    assert list(t["ts"]) == [1_000_000, 2_000_000, 3_000_000]  # 時刻の順
    # 費用の前 = 表の費用後 + 表の費用
    assert list(t["gross_bp"]) == [-2.0, 6.0, 3.0]
    # 正本の費用の後 = 費用の前 - 正本の費用
    assert list(t["net_bp"]) == [-3.5, 4.5, 1.5]
    # 円 = 費用の後(bp) / 1万 × 建玉
    assert t["yen"].tolist() == pytest.approx([-17.5, 22.5, 7.5])


def test_end_time_is_entry_plus_delay_plus_hold():
    t = units.build_units(_raw(), HOLD, 1.0, 300_000, _cost, 50_000)
    assert t["end"].tolist() == [
        1_000_000 + 300_000 + 600_000,
        2_000_000 + 300_000 + 3_600_000,
        3_000_000 + 300_000 + 600_000,
    ]


def test_no_outcome_columns_in_features():
    t = units.build_units(_raw(), HOLD, 1.0, 300_000, _cost, 50_000)
    feats = units.feature_columns(t)
    assert not {"net", "net_bp", "gross_bp", "yen", "end"} & set(feats)


def test_unknown_rule_rejected():
    raw = _raw()
    raw.loc[0, "rule"] = "zzz"
    with pytest.raises(ValueError):
        units.build_units(raw, HOLD, 1.0, 300_000, _cost, 50_000)
