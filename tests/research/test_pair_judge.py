import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "pair_judge.py"
_s = importlib.util.spec_from_file_location("pair_judge", _p)
pj = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pj)


# {
#   "責務": {"test_bootstrap_extremes": "全て正の差ならpが0、全て負なら1になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_bootstrap_extremes():
    rng = np.random.default_rng(1)
    pos = rng.uniform(0.5, 2.0, 80)
    assert pj.block_bootstrap_p(pos, runs=500) < 0.01
    assert pj.block_bootstrap_p(-pos, runs=500) > 0.99


# {
#   "責務": {"test_config_matches_constants": "設定の値とコード内の定数が一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_config_matches_constants():
    cfg = tomllib.loads(pj.CONFIG.read_text(encoding="utf-8"))["judge"]
    assert pd.Timestamp(cfg["holdout_start"]) == pj.HOLDOUT_START
    assert cfg["hold_days"] == pj.HOLD
    assert cfg["bootstrap_block_days"] == pj.BLOCK
    assert cfg["bootstrap_runs"] == pj.RUNS
    assert cfg["bootstrap_seed"] == pj.SEED
    assert cfg["capital_yen"] == pj.CAPITAL
    assert cfg["trading_days_per_year"] == pj.DAYS_PER_YEAR
    assert cfg["alpha_one_sided"] == pj.ALPHA
    assert cfg["min_holdout_trade_days"] == pj.MIN_TRADE_DAYS
    assert pj.DISCOVERY_END < pj.HOLDOUT_START
