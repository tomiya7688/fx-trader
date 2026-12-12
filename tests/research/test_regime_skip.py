import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "regime_skip_judge.py"
_s = importlib.util.spec_from_file_location("regime_skip_judge", _p)
rs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rs)


# {
#   "責務": {"_prices": "テスト用の終値系列を作る"},
#   "引数": {"n": "日数"},
#   "戻り値": {"s": "営業日の終値"}
# }
def _prices(n: int = 80) -> pd.Series:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2022-01-03", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)


# {
#   "責務": {"test_indicator_uses_only_past": "その日と未来の価格を変えても、その日の指標が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_indicator_uses_only_past():
    c = _prices()
    base = rs.vol_indicator(c)
    t = c.index[50]
    c2 = c.copy()
    c2.loc[c2.index >= t] *= 3.0
    c2.loc[c2.index > t] *= 0.5
    alt = rs.vol_indicator(c2)
    assert base.loc[t] == pytest.approx(alt.loc[t])
    assert base.loc[: c.index[49]].equals(alt.loc[: c.index[49]]) or np.allclose(
        base.loc[:t].dropna(), alt.loc[:t].dropna()
    )
    # 前日の価格を変えると、その日の指標は変わる(前日までは使っている)
    c3 = c.copy()
    c3.loc[c.index[49]] *= 1.5
    assert base.loc[t] != pytest.approx(rs.vol_indicator(c3).loc[t])


# {
#   "責務": {"test_indicator_holiday_forward_fill": "休場日(欠け)の日も、直前までの指標を引き継ぎ、欠けのままにならない"},
#   "引数": {},
#   "戻り値": []
# }
def test_indicator_holiday_forward_fill():
    c = _prices()
    c.iloc[40] = np.nan
    ind = rs.vol_indicator(c)
    assert not np.isnan(ind.iloc[41])
    assert not np.isnan(ind.iloc[40])


# {
#   "責務": {"test_cutoff_uses_discovery_only": "境目は発見期間の日だけで決まり、保留期間の値を変えても変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_cutoff_uses_discovery_only():
    idx = pd.bdate_range("2021-12-01", "2026-12-01")
    ind = pd.Series(np.linspace(0.005, 0.02, len(idx)), index=idx)
    cut = rs.discovery_cutoff(ind)
    ind2 = ind.copy()
    ind2[ind2.index > rs.DISCOVERY_END] = 9.9
    assert rs.discovery_cutoff(ind2) == cut
    d = ind[(ind.index >= rs.DISCOVERY_START) & (ind.index <= rs.DISCOVERY_END)]
    assert abs((d > cut).mean() - 1 / 3) < 0.01


# {
#   "責務": {"test_config_matches_constants": "設定(登録済みの場合)の値とコード内の定数が一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_config_matches_constants():
    if not rs.CONFIG.exists():
        pytest.skip("発見で候補なし。登録は作られていない")
    cfg = tomllib.loads(rs.CONFIG.read_text(encoding="utf-8"))["judge"]
    assert pd.Timestamp(cfg["holdout_start"]) == rs.HOLDOUT_START
    assert pd.Timestamp(cfg["discovery_end"]) == rs.DISCOVERY_END
    assert cfg["hold_days"] == rs.HOLD
    assert cfg["bootstrap_block_days"] == rs.BLOCK
    assert cfg["bootstrap_runs"] == rs.RUNS
    assert cfg["alpha_one_sided"] == rs.ALPHA
    assert cfg["min_holdout_trade_days"] == rs.MIN_TRADE_DAYS
    assert cfg["trials"] == len(rs.INDICATORS)
