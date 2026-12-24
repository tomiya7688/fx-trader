"""発見期間だけの比較のテスト。確認期間・保留の行を読まないことを確かめる。実データは使わない。"""
# ruff: noqa: E501

import pytest

from fx_trader.trading.stage_a_aggregate import Opinion
from fx_trader.trading.stage_a_discovery import (
    DiscoveryBoundaryError,
    DiscoveryRow,
    best_on_discovery,
    score_methods_on_discovery,
)
from fx_trader.trading.stage_a_split import _ms, discovery_end_ms


def row(t, real, xs=(3.0, 2.0, -1.0)):
    ops = [Opinion(pid=f"p{i}", x=x, t_avail=t) for i, x in enumerate(xs)]
    return DiscoveryRow(t_decide=t, t_exit=t + 1, opinions=ops, realized_bp=real, cost_bp=0.5)


def test_cost_bp_is_required():
    # 費用を渡し忘れると黙って費用なしになるので、既定値を持たせない
    with pytest.raises(TypeError):
        DiscoveryRow(t_decide=0, t_exit=1, opinions=[], realized_bp=1.0)  # type: ignore[call-arg]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -0.5])
def test_rejects_non_finite_or_negative_cost(bad):
    ops = [Opinion(pid="p0", x=1.0, t_avail=0)]
    with pytest.raises(ValueError):
        DiscoveryRow(t_decide=0, t_exit=1, opinions=ops, realized_bp=1.0, cost_bp=bad)


def test_accepts_zero_cost():
    ops = [Opinion(pid="p0", x=1.0, t_avail=0)]
    assert (
        DiscoveryRow(t_decide=0, t_exit=1, opinions=ops, realized_bp=1.0, cost_bp=0.0).cost_bp
        == 0.0
    )


def test_rejects_rows_at_or_after_confirm_start():
    end = discovery_end_ms("fx")
    with pytest.raises(DiscoveryBoundaryError):
        score_methods_on_discovery("fx", [row(end, 1.0)])
    with pytest.raises(DiscoveryBoundaryError):
        score_methods_on_discovery("fx", [row(end - 1, 1.0)])  # 決済がちょうど境界


def test_discovery_score_ignores_confirm_values():
    end = discovery_end_ms("fx")
    base = [row(end - 1000, 5.0), row(end - 2000, -2.0)]
    s0 = score_methods_on_discovery("fx", base)
    b0 = best_on_discovery("fx", base)
    # 確認期間の値を大きく変えても、発見の採点は渡した行だけで決まる。確認の行は拒否される
    with pytest.raises(DiscoveryBoundaryError):
        score_methods_on_discovery("fx", [*base, row(end + 10, 1e9)])
    assert score_methods_on_discovery("fx", list(base)) == s0
    assert best_on_discovery("fx", base) == b0
    assert s0["L2:mean()|gated>>L3:mean()|gated"] == pytest.approx((5.0 - 0.5) + (-2.0 - 0.5))


def test_holdout_dates_never_read():
    hold = _ms((2026, 8, 29))
    for asset in ("fx", "crypto"):
        for t in (hold, hold + 86_400_000):
            with pytest.raises(DiscoveryBoundaryError):
                score_methods_on_discovery(asset, [row(t, 1.0)])
