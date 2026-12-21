"""発見期間の経路の配線(費用・境界・fit)のテスト。合成の行だけを使い、実データは読まない。"""
# ruff: noqa: E501

import pytest

from fx_trader.trading.stage_a_aggregate import fit_clusters, fit_ivw_weights, select_topk
from fx_trader.trading.stage_a_discovery import DiscoveryBoundaryError
from fx_trader.trading.stage_a_rows import (
    DEFAULT_NOTIONAL_JPY,
    joined_rows_to_discovery,
    make_cost_bp_fn,
)
from fx_trader.trading.stage_a_run_discovery import (
    ConfirmBoundaryError,
    choose_on_discovery,
    evaluate_on_confirm,
)
from fx_trader.trading.stage_a_split import discovery_end_ms
from fx_trader.trading.stage_a_trader import default_cost

STEP = 3_600_000


def jrow(t, ret, asset="fx", symbol="USDJPY"):
    return {
        "asset": asset, "symbol": symbol, "frame": "1h", "rep": "r0", "group": "g0",
        "t_decide": t, "t_exit": t + STEP, "c0": 100.0, "c1": 100.0, "hi1": 100.0, "lo1": 100.0,
        "ret": ret, "pred_dir": 1, "p_pred": 0.9,
    }  # fmt: skip


def test_notional_is_capital_times_one():
    assert DEFAULT_NOTIONAL_JPY == 100_000


def test_cost_fn_uses_trader_default_cost_with_row_values():
    calls = []

    def spy(asset, symbol, ts_ms, notional, hold_ms):
        calls.append((asset, symbol, ts_ms, notional, hold_ms))
        return default_cost(asset, symbol, ts_ms, notional, hold_ms)

    t = discovery_end_ms("fx") - 10 * STEP
    row = jrow(t, 0.0001)
    fn = make_cost_bp_fn(cost_fn=spy)
    got = fn(row)
    assert calls == [("fx", "USDJPY", t, 100_000, STEP)]
    assert got == default_cost("fx", "USDJPY", t, 100_000, STEP).total_bp
    assert got > 0


def test_cost_fn_default_matches_trader_for_crypto():
    t = discovery_end_ms("crypto") - 10 * STEP
    row = jrow(t, 0.0001, asset="crypto", symbol="BTC_JPY")
    assert make_cost_bp_fn()(row) == default_cost("crypto", "BTC_JPY", t, 100_000, STEP).total_bp


def test_cost_flows_into_discovery_row():
    t0 = discovery_end_ms("fx") - 100 * STEP
    rows = [jrow(t0 + i * STEP, 0.0001 * (1 if i % 2 else -1)) for i in range(25)]
    out = joined_rows_to_discovery(rows, make_cost_bp_fn(), stop_window=20)
    expect = default_cost("fx", "USDJPY", out[0].t_decide, 100_000, STEP).total_bp
    assert out[0].cost_bp == pytest.approx(expect)


def test_row_crossing_boundary_rejected_not_dropped():
    end = discovery_end_ms("fx")
    # t_decide は境界前だが t_exit が境界以上(決済が越える)
    rows = [jrow(end - STEP // 2, 0.0001)]
    out = joined_rows_to_discovery(rows, lambda r: 0.5, stop_window=2)
    assert len(out) == 1  # 変換では黙って落とさない
    with pytest.raises(DiscoveryBoundaryError):
        choose_on_discovery("fx", out)


def test_confirm_rows_rejected_for_discovery_and_crossing_for_confirm():
    end = discovery_end_ms("fx")
    conf = joined_rows_to_discovery([jrow(end + STEP, 0.0001)], lambda r: 0.5, stop_window=2)
    with pytest.raises(DiscoveryBoundaryError):
        choose_on_discovery("fx", conf)
    cross = joined_rows_to_discovery([jrow(end - STEP // 2, 0.0001)], lambda r: 0.5, stop_window=2)
    with pytest.raises(ConfirmBoundaryError):
        evaluate_on_confirm("fx", "mean", cross)


def test_fit_rejects_confirm_rows_with_discovery_end_minus_one():
    end = discovery_end_ms("fx")
    ok = {"a": ([end - 2, end - 1], [0.1, 0.2])}
    bad = {"a": ([end - 1, end], [0.1, 0.2])}
    assert fit_ivw_weights(ok, end - 1)
    with pytest.raises(ValueError):
        fit_ivw_weights(bad, end - 1)
    with pytest.raises(ValueError):
        fit_clusters({"a": ([end], [0.1, 0.2][:1]), "b": ([end], [0.1])}, 0.5, end - 1)
    with pytest.raises(ValueError):
        select_topk({"a": ([end], [1.0])}, 1, end - 1)
