import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "pair_compat.py"
_s = importlib.util.spec_from_file_location("pair_compat", _p)
pc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pc)


# {
#   "責務": {"test_corr": "同じ系列で1、符号を反転した系列で-1になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_corr():
    x = np.array([1.0, -2.0, 3.0, 0.5, -1.0])
    assert abs(pc.corr(x, x) - 1) < 1e-12
    assert abs(pc.corr(x, -x) + 1) < 1e-12


# {
#   "責務": {"test_pair_and_cutoff": "同じ系列の組の相関が1で、使う期限が2026-08-29であること"},
#   "引数": {},
#   "戻り値": []
# }
def test_pair_and_cutoff():
    idx = pd.date_range("2022-01-03", periods=30)
    a = pd.Series(np.sin(np.arange(30)), index=idx)
    r = pc.pair_stats(a, a)
    assert r["corr_union_zero_filled"] == 1.0 and r["both_trade_share"] == 1.0
    assert pc.CUTOFF == pd.Timestamp("2026-08-29")
