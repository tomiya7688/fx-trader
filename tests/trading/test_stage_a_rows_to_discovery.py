"""結合済みの行から DiscoveryRow への変換のテスト。合成の行だけを使い、実データは読まない。"""
# ruff: noqa: E501

import math

import pytest

from fx_trader.trading.stage_a_discovery import DiscoveryBoundaryError
from fx_trader.trading.stage_a_rows import joined_rows_to_discovery
from fx_trader.trading.stage_a_run_discovery import choose_on_discovery
from fx_trader.trading.stage_a_split import discovery_end_ms

STEP = 3_600_000


def jrow(t, ret, d=1, p=0.9, rep="r0", group="g0", symbol="USDJPY"):
    return {
        "asset": "fx", "symbol": symbol, "frame": "1h", "rep": rep, "group": group,
        "t_decide": t, "t_exit": t + STEP, "c0": 100.0, "c1": 100.0, "hi1": 100.0, "lo1": 100.0,
        "ret": ret, "pred_dir": d, "p_pred": p,
    }  # fmt: skip


def series(t0, n, rets, **kw):
    return [jrow(t0 + i * STEP, rets[i % len(rets)], **kw) for i in range(n)]


def cost(row):
    return 0.5


def test_keeps_times_and_realized_bp():
    t0 = discovery_end_ms("fx") - 100 * STEP
    out = joined_rows_to_discovery(series(t0, 30, [0.0001, -0.0002]), cost, stop_window=20)
    assert [r.t_decide for r in out] == [t0 + i * STEP for i in range(30)]
    assert all(r.t_exit - r.t_decide == STEP for r in out)
    assert out[3].realized_bp == pytest.approx(math.expm1(-0.0002) * 1e4)  # 対数変化→価格比
    assert out[3].cost_bp == 0.5


def test_no_look_ahead_sigma_uses_only_past_rows():
    t0 = discovery_end_ms("fx") - 100 * STEP
    rows = series(t0, 30, [0.0001, -0.0002])
    base = joined_rows_to_discovery(rows, cost, stop_window=20)
    # 未来の行(25番目)の変化を大きく変えても、それより前の判断の意見は変わらない
    changed = [dict(r) for r in rows]
    changed[25]["ret"] = 0.5
    after = joined_rows_to_discovery(changed, cost, stop_window=20)
    for i in range(25):
        assert [o.x for o in base[i].opinions] == [o.x for o in after[i].opinions]
    assert all(o.t_avail <= r.t_decide for r in base for o in r.opinions)


def test_warmup_rows_have_zero_opinion():
    t0 = discovery_end_ms("fx") - 100 * STEP
    out = joined_rows_to_discovery(series(t0, 25, [0.0001, -0.0002]), cost, stop_window=20)
    assert all(o.x == 0.0 for r in out[:20] for o in r.opinions)
    assert any(o.x != 0.0 for r in out[20:] for o in r.opinions)


def test_signed_edge_and_no_direction_or_no_prob_is_zero():
    t0 = discovery_end_ms("fx") - 100 * STEP
    up = joined_rows_to_discovery(series(t0, 22, [0.0001, -0.0002], d=1), cost, stop_window=20)
    dn = joined_rows_to_discovery(series(t0, 22, [0.0001, -0.0002], d=-1), cost, stop_window=20)
    assert up[21].opinions[0].x > 0 > dn[21].opinions[0].x
    assert up[21].opinions[0].x == pytest.approx(-dn[21].opinions[0].x)
    flat = joined_rows_to_discovery(series(t0, 22, [0.0001, -0.0002], d=0), cost, stop_window=20)
    noprob = joined_rows_to_discovery(
        series(t0, 22, [0.0001, -0.0002], p=None), cost, stop_window=20
    )
    assert flat[21].opinions[0].x == 0.0 and noprob[21].opinions[0].x == 0.0


def test_cells_at_same_decision_become_one_row_with_many_opinions():
    t0 = discovery_end_ms("fx") - 100 * STEP
    rows = series(t0, 22, [0.0001, -0.0002], rep="a") + series(t0, 22, [0.0001, -0.0002], rep="b")
    out = joined_rows_to_discovery(rows, cost, stop_window=20)
    assert len(out) == 22
    assert sorted(o.pid for o in out[21].opinions) == ["a/g0", "b/g0"]


def test_boundary_rows_rejected_by_existing_path():
    end = discovery_end_ms("fx")
    out = joined_rows_to_discovery(series(end - STEP, 3, [0.0001]), cost, stop_window=2)
    with pytest.raises(DiscoveryBoundaryError):
        choose_on_discovery("fx", out)
    ok = joined_rows_to_discovery(series(end - 50 * STEP, 5, [0.0001]), cost, stop_window=2)
    assert choose_on_discovery("fx", ok) is not None
