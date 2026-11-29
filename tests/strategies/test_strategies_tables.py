import numpy as np
import pytest
from strategies_data import START_MS, walk

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs
from fx_trader.predict.sessions import FX_CRYPTO_RULE
from fx_trader.strategies.experts import generated_forecasts
from fx_trader.strategies.records import StrategyTrade
from fx_trader.strategies.runs import RunSettings
from fx_trader.strategies.tables import scene_table, scenes_of, trailing_table

HOUR = 60 * MINUTE_MS


def trade(strategy="a", scene=0, exit_hours=1, pnl=0.001, move=1.0, entry_hours=0):
    return StrategyTrade(
        strategy=strategy,
        run=0,
        account_id=strategy,
        symbol="USD_JPY",
        source="fxcm",
        horizon_min=60,
        scene=scene,
        entry_ms=START_MS + entry_hours * HOUR,
        exit_ms=START_MS + exit_hours * HOUR,
        direction=1,
        entry_price=100.0,
        exit_price=100.1,
        pnl_rate=pnl,
        move_stops=move,
        reason="horizon",
    )


def test_scene_table_groups_by_strategy_and_scene():
    trades = [
        trade("a", 0, pnl=0.002),
        trade("a", 0, pnl=-0.001),
        trade("a", 1, pnl=0.003),
        trade("b", 0, pnl=-0.002),
        trade("a", -1, pnl=0.5),
    ]
    rows = scene_table(trades)
    keyed = {(r["strategy"], r["scene"]): r for r in rows}
    assert set(keyed) == {("a", 0), ("a", 1), ("b", 0)}
    first = keyed[("a", 0)]
    assert first["count"] == 2
    assert first["mean_pnl_rate"] == pytest.approx(0.0005)
    assert first["win_rate"] == 0.5
    assert first["score"] == pytest.approx(0.0005 / np.std([0.002, -0.001], ddof=1))
    # 1件では、ばらつきが求められない
    assert keyed[("a", 1)]["score"] is None
    # 場面が分からない取引は表に入れない
    assert all(r["scene"] >= 0 for r in rows)


def test_scene_table_can_also_split_by_account():
    from dataclasses import replace

    trades = [
        replace(trade("a", 0, pnl=0.002), account_id="random-01"),
        replace(trade("a", 0, pnl=-0.004), account_id="trend-01"),
        replace(trade("a", 0, pnl=0.006), account_id="random-01"),
    ]
    # 既定は、戦略と場面だけ。口座は分けない
    assert [r["count"] for r in scene_table(trades)] == [3]
    assert "account_id" not in scene_table(trades)[0]
    rows = scene_table(trades, by_account=True)
    assert [(r["account_id"], r["strategy"], r["count"]) for r in rows] == [
        ("random-01", "a", 2),
        ("trend-01", "a", 1),
    ]
    assert rows[0]["mean_pnl_rate"] == pytest.approx(0.004)
    # 確定済みだけの表も、口座で分けられる
    assert len(trailing_table(trades, START_MS + 2 * HOUR, by_account=True)) == 2


def test_trailing_table_ignores_unresolved_trades():
    trades = [trade(exit_hours=1, pnl=0.001), trade(exit_hours=5, pnl=-0.5, entry_hours=2)]
    # 3時間後の時点で、結果が確定しているのは1件目だけ
    rows = trailing_table(trades, START_MS + 3 * HOUR)
    assert [r["count"] for r in rows] == [1]
    assert rows[0]["mean_pnl_rate"] == pytest.approx(0.001)
    # 決済の時刻ちょうどは確定している
    assert trailing_table(trades, START_MS + 1 * HOUR)[0]["count"] == 1
    assert trailing_table(trades, START_MS + HOUR - 1) == []


def test_generated_forecasts_use_only_resolved_trades():
    # 場面0の過去の取引。1件目は2時間目に確定し、動きは+2。2件目は6時間目に確定し、動きは-10
    history = [trade(scene=0, exit_hours=2, move=2.0), trade(scene=0, exit_hours=6, move=-10.0)]
    ts_ms = np.array([START_MS + h * HOUR for h in (1, 3, 5, 7)], dtype=np.int64)
    signals = {"a": (ts_ms, np.array([1, 1, -1, 1]))}
    ev = generated_forecasts(
        ("a",),
        history,
        signals,
        ts_ms,
        scene=np.zeros(4, dtype=np.int8),
        stop_width=np.full(4, 0.5),
        shrink=0,
    )[:, 0]
    # 確定前(1時間目)は予想がない。3、5時間目は+2だけ。7時間目は平均が負なので0以下→予想なし
    assert np.isnan(ev[0])
    assert ev[1] == pytest.approx(1 * 0.5 * 2.0)
    assert ev[2] == pytest.approx(-1 * 0.5 * 2.0)
    assert np.isnan(ev[3])


def test_generated_forecasts_no_signal_is_nan_and_shrinks_to_overall():
    history = [trade(scene=0, exit_hours=1, move=1.0) for _ in range(3)] + [
        trade(scene=1, exit_hours=1, move=3.0)
    ]
    ts_ms = np.array([START_MS + 2 * HOUR + k * MINUTE_MS for k in range(3)], dtype=np.int64)
    signals = {"a": (ts_ms[:2], np.array([1, 1]))}
    ev = generated_forecasts(
        ("a",),
        history,
        signals,
        ts_ms,
        scene=np.array([1, 0, 1], dtype=np.int8),
        stop_width=np.ones(3),
        shrink=1,
    )[:, 0]
    # 全場面の平均は1.5。場面1は件数1なので、重み1/2で3と1.5の平均
    assert ev[0] == pytest.approx(2.25)
    # 場面0は件数3なので、重み3/4で1と1.5
    assert ev[1] == pytest.approx(0.75 * 1.0 + 0.25 * 1.5)
    assert np.isnan(ev[2])


def test_generated_forecasts_unknown_strategy_is_nan():
    ts_ms = np.array([START_MS + HOUR], dtype=np.int64)
    ev = generated_forecasts(
        ("a",), [], {"a": (ts_ms, np.array([1]))}, ts_ms, np.zeros(1, dtype=np.int8), np.ones(1)
    )
    assert np.isnan(ev).all()


def test_scenes_of_uses_past_only_and_known_codes():
    series = walk(45, seed=5)
    ts, codes = scenes_of(series, 15, FX_CRYPTO_RULE)
    assert len(ts) == len(codes) > 0
    assert codes.min() >= 0 and codes.max() <= 15
    assert (np.diff(ts) > 0).all()
    # 後の足を切っても、前の場面は変わらない
    size = 40 * 1440
    short_ts, short_codes = scenes_of(
        type(series)(
            *(
                getattr(series, f)[:size]
                for f in ("ts_ms", "open", "high", "low", "close", "spread")
            )
        ),
        15,
        FX_CRYPTO_RULE,
    )
    keep = ts <= short_ts[-1]
    assert np.array_equal(ts[keep][: len(short_ts)], short_ts)
    assert np.array_equal(codes[keep][: len(short_ts)], short_codes)


def test_run_settings_costs_type():
    assert RunSettings(60, 2.0, Costs(0.0, 0.0)).horizon_min == 60
