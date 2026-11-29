import numpy as np
import pytest
from strategies_data import START_MS, walk

from fx_trader.predict.backtest import Costs
from fx_trader.strategies.runs import (
    RandomDistribution,
    RunSettings,
    beats_random,
    random_distribution,
    run_strategy,
    stop_horizon_grid,
)
from fx_trader.strategies.signals import StrategySettings

COSTS = Costs(fee_rate=0.00002, slippage_spreads=0.5)
SETTINGS = RunSettings(horizon_min=60, atr_multiple=2.0, costs=COSTS, strategy=StrategySettings())


def test_run_strategy_trades_once_a_day():
    series = walk(8, seed=2)
    trades = run_strategy("tokyo_open", series, SETTINGS)
    assert 5 <= len(trades) <= 8
    assert all(t.direction == 1 and t.pnl_rate < 0.01 for t in trades)


def test_run_strategy_random_needs_rng_and_is_seeded():
    series = walk(8, seed=2)
    a = run_strategy("random", series, SETTINGS, rng=np.random.default_rng(1))
    b = run_strategy("random", series, SETTINGS, rng=np.random.default_rng(1))
    assert a == b and a
    with pytest.raises(ValueError):
        run_strategy("random", series, SETTINGS)


def test_random_distribution_is_seeded_and_costly():
    series = walk(12, seed=7)
    first = random_distribution(series, SETTINGS, runs=40, seed=3)
    again = random_distribution(series, SETTINGS, runs=40, seed=3)
    other = random_distribution(series, SETTINGS, runs=40, seed=4)
    assert len(first.mean) == 40
    assert np.array_equal(first.mean, again.mean)
    assert not np.array_equal(first.mean, other.mean)
    # 値動きに向きがないので、費用の分だけ平均はマイナス
    assert first.mean.mean() < 0
    assert (first.trades > 0).all()


def test_random_distribution_trade_count_and_window():
    series = walk(12, seed=7)
    dist = random_distribution(series, SETTINGS, runs=10, seed=1, trade_count=15)
    assert (dist.trades <= 15).all() and dist.trades.max() >= 10
    inside = random_distribution(
        series,
        SETTINGS,
        runs=5,
        seed=1,
        trade_count=100,
        window=(START_MS, START_MS + 2 * 86_400_000),
    )
    # 2日の窓の中の足の数を超えない
    assert inside.trades.max() <= 2 * 96


def test_random_distribution_without_prices_fails():
    series = walk(1)
    with pytest.raises(ValueError):
        random_distribution(series, SETTINGS, runs=3, seed=1, window=(0, 1))


def test_quantile_and_rank():
    dist = RandomDistribution(
        mean=np.arange(100, dtype=float),
        total=np.zeros(100),
        trades=np.ones(100, dtype=int),
        win_day_ratio=np.zeros(100),
    )
    assert dist.quantile(0.95) == pytest.approx(94.05)
    assert dist.rank(50.5) == pytest.approx(0.51)
    assert beats_random(99.0, dist) is True
    assert beats_random(94.0, dist) is False
    # 等しい値は超えていない
    assert beats_random(dist.quantile(0.95), dist) is False
    assert beats_random(None, dist) is False
    assert dist.rank(None) is None


def test_stop_horizon_grid():
    series = walk(12, seed=9)
    rows = stop_horizon_grid(
        series, StrategySettings(), COSTS, horizons=(15, 60), multiples=(1.0, 3.0), runs=3, seed=1
    )
    assert [(r["horizon_min"], r["atr_multiple"]) for r in rows] == [
        (15, 1.0),
        (15, 3.0),
        (60, 1.0),
        (60, 3.0),
    ]
    for row in rows:
        assert row["trades"] > 0
        assert 0 <= row["win_rate"] <= 1 and 0 <= row["stop_share"] <= 1
        assert row["mean_pnl_rate"] < 0.001
    # 損切りが狭いほど、損切りで終わる割合が多い
    assert rows[0]["stop_share"] >= rows[1]["stop_share"]
