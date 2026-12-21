"""発見で選び確認で測る処理のテスト。合成の行だけを使い、実データ・保留は読まない。"""
# ruff: noqa: E501

import pytest

from fx_trader.trading.stage_a_aggregate import Opinion, candidate_specs
from fx_trader.trading.stage_a_discovery import DiscoveryBoundaryError, DiscoveryRow
from fx_trader.trading.stage_a_discovery_trade import (
    choose_with_min_trades,
    select_and_confirm,
    split_rows,
)
from fx_trader.trading.stage_a_run_discovery import ConfirmBoundaryError
from fx_trader.trading.stage_a_split import confirm_end_ms, discovery_end_ms

SPECS = [
    s for s in candidate_specs() if s.name in ("mean", "median", "majority")
] or candidate_specs()[:6]


def row(t, real, xs=(3.0, 2.0, -1.0), dur=1):
    ops = [Opinion(pid=f"p{i}", x=x, t_avail=t) for i, x in enumerate(xs)]
    return DiscoveryRow(t_decide=t, t_exit=t + dur, opinions=ops, realized_bp=real, cost_bp=0.5)


def disc(n=120, real=3.0):
    end = discovery_end_ms("fx")
    return [row(end - 1000 * (i + 2), real) for i in range(n)]


def conf(n=5, real=-4.0):
    end = discovery_end_ms("fx")
    return [row(end + 1000 * (i + 1), real) for i in range(n)]


def test_choose_uses_discovery_rows_only():
    res = select_and_confirm("fx", disc() + conf(), specs=SPECS)
    assert res["chosen"] is not None
    assert res["n_discovery_rows"] == 120 and res["n_confirm_rows"] == 5
    assert res["discovery_trades"] >= 100


def test_confirm_rows_do_not_affect_choice():
    a = select_and_confirm("fx", disc() + conf(real=-4.0), specs=SPECS)
    b = select_and_confirm("fx", disc() + conf(real=50.0), specs=SPECS)
    assert a["chosen"] == b["chosen"]
    assert a["discovery_bp"] == b["discovery_bp"]
    assert a["confirm_bp"] != b["confirm_bp"]


def test_straddle_row_rejected_and_optionally_dropped():
    end = discovery_end_ms("fx")
    bad = row(end - 1, 1.0, dur=5)
    with pytest.raises(ConfirmBoundaryError):
        split_rows("fx", [bad])
    d, c, n = split_rows("fx", [bad], drop_straddle=True)
    assert (d, c, n) == ([], [], 1)
    with pytest.raises(DiscoveryBoundaryError):
        choose_with_min_trades("fx", [bad], specs=SPECS, min_trades=1)


def test_holdout_row_rejected():
    stop = confirm_end_ms()
    with pytest.raises(ConfirmBoundaryError):
        split_rows("fx", [row(stop - 1, 1.0, dur=5)], drop_straddle=True)


def test_under_100_trades_not_chosen():
    res = select_and_confirm("fx", disc(n=99) + conf(), specs=SPECS)
    assert res["chosen"] is None and res["confirm_trades"] == 0
    assert choose_with_min_trades("fx", disc(n=99), specs=SPECS) is None
    assert choose_with_min_trades("fx", disc(n=100), specs=SPECS) is not None


def test_empty_input_gives_no_choice():
    res = select_and_confirm("fx", [], specs=SPECS)
    assert res["chosen"] is None and res["n_discovery_rows"] == 0


def test_invalid_input_raises():
    with pytest.raises(ValueError):
        split_rows("nope", [row(1, 1.0)])
    with pytest.raises(AttributeError):
        split_rows("fx", [object()])  # type: ignore[list-item]
