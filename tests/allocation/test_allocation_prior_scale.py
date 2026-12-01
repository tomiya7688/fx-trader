# 事前値を1件の損益の大きさに合わせるテスト(数十円の取引でも順位がつく)
from alloc_data import D0, cfg, trades

from fx_trader.allocation.config import AllocationConfig
from fx_trader.allocation.scoring import score_symbols

NOW_DAY = D0 + 29


def test_small_trades_rank_under_median_prior_but_not_under_fixed():
    items = trades("A", 30, 20, NOW_DAY) + trades("B", -30, 20, NOW_DAY)
    from alloc_data import at

    now = at(D0 + 30, 0)
    fixed = score_symbols(["A", "B"], items, [], now, cfg(prior_scale="fixed"))
    median = score_symbols(["A", "B"], items, [], now, cfg(prior_scale="median"))
    # 固定の2,000円だと、数十円の取引の成績が0に張り付く
    assert abs(fixed["A"].pnl_edge) < 0.05
    # 中央値の事前値だと、順位がはっきりつく
    assert median["A"].pnl_edge > 0.3 > -0.3 > median["B"].pnl_edge


def test_prior_scale_is_checked():
    import pytest

    from fx_trader.config import ConfigError

    with pytest.raises(ConfigError):
        AllocationConfig(prior_scale="other")
