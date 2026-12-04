"""束×局面の表が、揺れのない束を除き、局面の水準と半分ごとの値を返すことの検査。"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import regime_cells_run as run  # noqa: E402


def test_cells_skip_flat_bundles_and_report_levels():
    n = 400
    rng = np.random.default_rng(3)
    label = np.tile([1, 2], n // 2)
    noisy = rng.normal(0.0, 5.0, n) + np.where(label == 1, 30.0, -30.0)
    daily = pd.DataFrame({"flat": np.full(n, -63.4), "planted": noisy})
    table = run.cells(daily, {"L5": label})
    assert set(table["bundle"]) == {"planted"}
    good = table[table["regime"] == 1].iloc[0]
    assert good["level_yen"] > 25 and good["first_level"] > 25 and good["second_level"] > 25
    assert good["excess_yen"] > 25 and good["t"] > 10


def test_cells_t_value_compares_regime_days_with_the_other_days():
    # 局面が日の大半を占めても、t値は局面の内と外の差の検定(独立なら Welch)に一致する
    n = 4000
    rng = np.random.default_rng(11)
    label = np.where(np.arange(n) % 7 < 5, 1, 2)
    x = rng.normal(0.0, 10.0, n) + np.where(label == 1, 1.5, 0.0)
    table = run.cells(pd.DataFrame({"b": x}), {"L5": label})
    welch = stats.ttest_ind(x[label == 1], x[label == 2], equal_var=False).statistic
    assert np.isclose(table[table["regime"] == 1]["t"].iloc[0], welch, rtol=0.15)
    assert np.isclose(table[table["regime"] == 2]["t"].iloc[0], -welch, rtol=0.15)
