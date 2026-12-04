"""成績を年と規則ごとに、費用の前の値と費用へ分ける集計の検査。"""

import numpy as np
import pandas as pd
import pytest

from fx_trader.discovery.breakdown import cost_breakdown

MS_2025 = pd.Timestamp("2025-06-01", tz="UTC").value // 10**6
MS_2026 = pd.Timestamp("2026-06-01", tz="UTC").value // 10**6


def table(rows):
    return pd.DataFrame(
        rows, columns=["ts", "rule", "net", "fee_bp", "spread_bp", "carry_bp", "day"]
    )


def test_components_add_up_per_year_and_rule():
    t = table(
        [
            (MS_2025, "a", 8.0, 0.0, 1.0, 4.0, 1),
            (MS_2025, "a", 4.0, 6.0, 3.0, 0.0, 2),
            (MS_2026, "a", -2.0, 6.0, 0.0, 0.0, 3),
        ]
    )
    out = cost_breakdown(t, base_bp=2.0).set_index(["年", "規則"])
    row = out.loc[(2025, "a")]
    assert row["件数"] == 2
    assert row["費用の前bp"] == pytest.approx(8.0)
    assert row["差引bp"] == pytest.approx(6.0 - 3.0 - 2.0 - 2.0)
    costs = 2.0 + row["手数料bp"] + row["価格差超過bp"] + row["持ち越しbp"]
    assert row["費用の前bp"] - costs == pytest.approx(row["差引bp"])
    assert row["差引の合計bp"] == pytest.approx(row["差引bp"] * 2)
    assert out.loc[(2026, "a")]["差引bp"] == pytest.approx(-8.0)


def test_t_value_is_clustered_by_day():
    # 同じ日の取引は1つのまとまりなので、行を複製しても検定値は増えない
    base = [(MS_2025, "a", v, 0.0, 0.0, 0.0, d) for d, v in enumerate([5.0, 1.0, 3.0, 7.0])]
    once = cost_breakdown(table(base), base_bp=2.0)["t"].iloc[0]
    twice = cost_breakdown(table(base + base), base_bp=2.0)["t"].iloc[0]
    assert twice == pytest.approx(once)


def test_non_finite_values_are_rejected():
    with pytest.raises(ValueError):
        cost_breakdown(table([(MS_2025, "a", np.nan, 0.0, 0.0, 0.0, 1)]), base_bp=2.0)
