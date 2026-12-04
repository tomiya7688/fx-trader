"""束と局面の表の検査。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_PATH = Path(__file__).parents[2] / "scripts" / "research" / "regime_alloc_run.py"


# {
#   "責務": {"_run": "測定の道具を読み込む"},
#   "引数": [],
#   "戻り値": {"module": "regime_alloc_run のモジュール"}
# }
def _run():
    spec = importlib.util.spec_from_file_location("regime_alloc_run", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_constant_bundle_has_no_t_value():
    rng = np.random.default_rng(3)
    m = pd.DataFrame({"flat|a": np.full(200, -0.1), "live|a": rng.normal(0.0, 5.0, 200)})
    table = _run().bundle_table(m, {"L5": np.ones(200, dtype=int)}).set_index("bundle")
    assert np.isnan(table.loc["flat", "t"])
    assert np.isfinite(table.loc["live", "t"])
