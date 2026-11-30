import numpy as np
import pytest
from external_data import DAY_MS, START_MS, walk

from fx_trader.external.evaluate import (
    count_external_trials,
    daily_pnl,
    evaluate_externals,
    ic_by_key,
    rank_ic,
    render,
    trial_keys,
    utc_year,
)
from fx_trader.external.signals import SignalSettings
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs, Trade
from fx_trader.predict.config import GuardConfig
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE

COSTS = Costs(0.0, 0.0)


def persistent_walk(days=40, seed=3, phi=0.995):
    # 1分の変化が強く続く(長い流れがある)合成の価格
    rng = np.random.default_rng(seed)
    size = days * 1440
    step = np.zeros(size)
    noise = rng.normal(0, 0.01, size)
    for i in range(1, size):
        step[i] = phi * step[i - 1] + noise[i]
    close = 100 + np.cumsum(step)
    open_ = np.concatenate([[100.0], close[:-1]])
    wiggle = np.abs(rng.normal(0, 0.005, size))
    ts = START_MS + np.arange(size, dtype=np.int64) * MINUTE_MS
    return Series(
        ts,
        open_,
        np.maximum(open_, close) + wiggle,
        np.minimum(open_, close) - wiggle,
        close,
        np.full(size, 0.001),
    )


def test_rank_ic_is_one_for_a_monotone_relation_and_minus_one_for_the_reverse():
    x = np.arange(100.0)
    assert rank_ic(x, x**3) == pytest.approx(1.0)
    assert rank_ic(x, -x) == pytest.approx(-1.0)


def test_rank_ic_ignores_non_finite_rows_and_handles_ties():
    x = np.concatenate([np.arange(50.0), [np.nan] * 5])
    y = np.concatenate([np.arange(50.0), np.arange(5.0)])
    assert rank_ic(x, y) == pytest.approx(1.0)
    ties = np.repeat([0.0, 1.0], 50)
    assert rank_ic(ties, ties) == pytest.approx(1.0)


def test_rank_ic_is_none_when_not_computable():
    assert rank_ic(np.arange(10.0), np.arange(10.0)) is None
    assert rank_ic(np.ones(100), np.arange(100.0)) is None


def test_rank_ic_is_near_zero_for_independent_noise():
    rng = np.random.default_rng(0)
    assert abs(rank_ic(rng.normal(size=5000), rng.normal(size=5000))) < 0.05


def test_ic_by_key_splits_rows_and_drops_small_groups():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    y = np.concatenate([x[:150], -x[150:250], x[250:]])
    keys = np.repeat([1, 2, 3], [150, 100, 50])
    table = ic_by_key(keys, x, y, min_rows=60)
    assert set(table) == {1, 2}
    assert table[1]["ic"] == pytest.approx(1.0)
    assert table[2]["ic"] == pytest.approx(-1.0)
    assert table[1]["n"] == 150


def test_utc_year():
    ts = np.array([0, 1_704_067_200_000 - 1, 1_704_067_200_000], dtype=np.int64)
    assert utc_year(ts).tolist() == [1970, 2023, 2024]


def test_daily_pnl_sums_by_exit_day_and_fills_open_days_with_zero():
    day = int(FX_CRYPTO_RULE.trading_day(START_MS + 10 * 3_600_000))
    trades = [
        Trade(START_MS, START_MS + 10 * 3_600_000, 1, 1.0, 1.0, 0.01, "time"),
        Trade(START_MS, START_MS + 11 * 3_600_000, 1, 1.0, 1.0, 0.02, "time"),
    ]
    daily = daily_pnl(trades, FX_CRYPTO_RULE, {day, day + 1, day + 2})
    assert daily == pytest.approx([0.03, 0.0, 0.0])


def test_trial_keys_depend_on_settings_and_horizon():
    base = trial_keys(["tsmom"], 60, 15, SignalSettings())
    assert base != trial_keys(["tsmom"], 240, 15, SignalSettings())
    assert base != trial_keys(["tsmom"], 60, 15, SignalSettings(st_mult=2.0))
    assert base == trial_keys(["tsmom"], 60, 15, SignalSettings())


def test_count_external_trials_counts_distinct_keys_of_the_same_market_and_horizon():
    keys = ["a", "b"]
    trials = [
        {"kind": "external", "status": "ok", "symbol": "USD_JPY", "horizon_min": 60,
         "trial_keys": ["b", "c"]},
        {"kind": "external", "status": "ok", "symbol": "USD_JPY", "horizon_min": 240,
         "trial_keys": ["d"]},
        {"kind": "external", "status": "failed", "symbol": "USD_JPY", "horizon_min": 60,
         "trial_keys": ["e"]},
        {"kind": "train", "status": "ok", "symbol": "USD_JPY", "horizon_min": 60},
    ]  # fmt: skip
    assert count_external_trials(trials, symbol="USD_JPY", horizon_min=60, keys=keys) == 3
    assert count_external_trials([], symbol="USD_JPY", horizon_min=60, keys=[]) == 1


def test_evaluate_externals_reports_ic_yearly_scene_trades_and_guard():
    series = persistent_walk()
    guard = GuardConfig(random_runs=20, random_runs_max=20)
    result = evaluate_externals(
        series,
        start_ms=START_MS + 25 * DAY_MS,
        horizon_min=60,
        step_min=15,
        atr_multiple=2.0,
        costs=COSTS,
        names=["tsmom", "ibs_reversion"],
        guard=guard,
        random_runs=20,
        min_scene_rows=30,
    )
    assert result["trial_count"] == 2
    assert len(result["trial_keys"]) == 2
    assert result["rows"] > 500
    by_name = {item["name"]: item for item in result["experts"]}
    assert set(by_name) == {"tsmom", "ibs_reversion"}
    momentum = by_name["tsmom"]
    # 流れが続く価格では、順張りのICは正
    assert momentum["ic"] > 0.05
    assert momentum["trades"] > 0
    assert momentum["guard"]["trial_count"] == 2
    assert momentum["guard"]["evaluated"]["beats_random"] is True
    assert momentum["random_rank"] is not None
    assert momentum["ic_by_scene"] or momentum["scene_net"]
    # 費用なしで流れが続くので、順張りは乱数売買より良い
    assert momentum["mean_daily"] > 0
    assert momentum["random_rank"] > 0.5
    text = render(result)
    assert "tsmom" in text and "ibs_reversion" in text


def test_evaluate_externals_uses_the_given_trial_count_for_the_correction():
    series = persistent_walk(days=30)
    result = evaluate_externals(
        series,
        start_ms=START_MS + 20 * DAY_MS,
        horizon_min=60,
        step_min=15,
        atr_multiple=2.0,
        costs=COSTS,
        names=["tsmom"],
        guard=GuardConfig(random_runs=10, random_runs_max=10),
        trial_count=50,
        random_runs=10,
        min_scene_rows=30,
    )
    assert result["trial_count"] == 50
    assert result["experts"][0]["guard"]["trial_count"] == 50
    assert result["experts"][0]["guard"]["z"] > 2.5


def test_evaluate_externals_does_not_use_rows_before_the_start():
    series = persistent_walk(days=30)
    start = START_MS + 22 * DAY_MS
    result = evaluate_externals(
        series,
        start_ms=start,
        horizon_min=60,
        step_min=15,
        atr_multiple=2.0,
        costs=COSTS,
        names=["tsmom"],
        guard=GuardConfig(random_runs=10, random_runs_max=10),
        random_runs=10,
        min_scene_rows=30,
    )
    assert result["period"]["first_ms"] >= start


def test_evaluate_externals_rejects_a_start_after_the_data():
    series = walk(days=3)
    with pytest.raises(ValueError):
        evaluate_externals(
            series,
            start_ms=START_MS + 100 * DAY_MS,
            horizon_min=60,
            step_min=15,
            atr_multiple=2.0,
            costs=COSTS,
            names=["tsmom"],
        )
