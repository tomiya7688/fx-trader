from decimal import Decimal

import numpy as np
import pytest
from strategies_data import DAY_MS, START_MS, cut, walk

from fx_trader.models import MINUTE_MS, Bar
from fx_trader.predict.series import Series
from fx_trader.runtime.accounts import AccountSpec, ExternalStrategy, StrategyView
from fx_trader.storage import Store
from fx_trader.strategies.external import (
    GeneratedStrategy,
    build_strategies,
    make_strategy,
    series_from_store,
)
from fx_trader.strategies.signals import STRATEGIES, StrategySettings, direction_now

SERIES = walk(days=6, seed=3)
STEP_MS = 15 * MINUTE_MS
RICH = StrategySettings(random_rate=0.5)


def view(ts_ms, account_id="random-01", step_min=15, symbol="USD_JPY"):
    return StrategyView(
        account_id, symbol, "gmo_fx", 15, ts_ms, 99.99, 100.01, 0, step_min=step_min
    )


def history(item):
    # 予測の時刻より前に始まった足だけ
    return cut(SERIES, int(np.searchsorted(SERIES.ts_ms, item.ts_ms)))


def short_history(item):
    # 直近2時間だけ読む提供元
    bars = history(item)
    keep = bars.ts_ms >= item.ts_ms - 120 * MINUTE_MS
    names = ("ts_ms", "open", "high", "low", "close", "spread")
    return Series(*(getattr(bars, name)[keep] for name in names))


def grid(count, start=START_MS + 3 * DAY_MS):
    return [start + i * STEP_MS for i in range(count)]


@pytest.mark.parametrize("name", STRATEGIES)
def test_the_factory_makes_every_named_strategy(name):
    made = make_strategy(name, history, seed=1)
    assert isinstance(made, GeneratedStrategy) and made.name == name
    # 差し込み口の形を満たす(型の検査)
    strategy: ExternalStrategy = made
    assert strategy.entry_direction(view(grid(1)[0])) in (1, -1, 0)


def test_the_factory_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="知らない戦略"):
        make_strategy("nope", history)


def test_the_strategy_matches_direction_now_on_the_confirmed_bars():
    made = make_strategy("momentum", history)
    for ts_ms in grid(40):
        expected = direction_now("momentum", history(view(ts_ms)), StrategySettings(step_min=15))
        assert made.entry_direction(view(ts_ms)) == expected


def test_a_timed_strategy_buys_only_at_its_time():
    # 日本時間9時(UTCの0時)に終わる足の次の予測の時刻だけ買う
    made = make_strategy("tokyo_open", history)
    morning = START_MS + 3 * DAY_MS
    assert made.entry_direction(view(morning)) == 1
    assert made.entry_direction(view(morning + STEP_MS)) == 0
    assert made.entry_direction(view(morning - STEP_MS)) == 0


def test_the_strategy_never_reads_bars_from_the_prediction_time_on():
    seen = []

    def spy(item):
        seen.append(item.ts_ms)
        return SERIES  # 将来の足まで全部返す

    made = make_strategy("momentum", spy)
    clean = make_strategy("momentum", history)
    for ts_ms in grid(30):
        assert made.entry_direction(view(ts_ms)) == clean.entry_direction(view(ts_ms))
    assert seen


def test_no_bars_means_no_entry():
    made = make_strategy("random", lambda item: cut(SERIES, 0), settings=RICH)
    assert made.entry_direction(view(grid(1)[0])) == 0


def test_the_step_comes_from_the_view_unless_the_settings_set_it():
    by_view = make_strategy("momentum", history)
    explicit = make_strategy("momentum", history, settings=StrategySettings(step_min=5))
    ts_ms = grid(1)[0]
    bars = history(view(ts_ms))
    assert by_view.entry_direction(view(ts_ms, step_min=60)) == direction_now(
        "momentum", bars, StrategySettings(step_min=60)
    )
    assert explicit.entry_direction(view(ts_ms, step_min=60)) == direction_now(
        "momentum", bars, StrategySettings(step_min=5)
    )


def test_random_is_reproducible_per_seed_and_does_not_depend_on_call_order():
    times = grid(120)
    first = make_strategy("random", history, settings=RICH, seed=7)
    ahead = [first.entry_direction(view(t)) for t in times]
    again = make_strategy("random", history, settings=RICH, seed=7)
    # 逆の順に呼んでも、時刻ごとの向きは同じ
    backward = {t: again.entry_direction(view(t)) for t in reversed(times)}
    assert ahead == [backward[t] for t in times]
    other = make_strategy("random", history, settings=RICH, seed=8)
    assert [other.entry_direction(view(t)) for t in times] != ahead
    assert set(ahead) == {1, -1, 0}
    # 建てる割合は、設定の確率に近い
    assert abs(np.mean([d != 0 for d in ahead]) - 0.5) < 0.12


def test_random_does_not_depend_on_how_much_history_is_read():
    short = make_strategy("random", short_history, settings=RICH, seed=3)
    long = make_strategy("random", history, settings=RICH, seed=3)
    for ts_ms in grid(60):
        assert short.entry_direction(view(ts_ms)) == long.entry_direction(view(ts_ms))


def test_random_differs_between_symbols():
    made = make_strategy("random", history, settings=RICH, seed=1)
    usd = [made.entry_direction(view(t)) for t in grid(80)]
    eur = [made.entry_direction(view(t, symbol="EUR_JPY")) for t in grid(80)]
    assert usd != eur


def test_build_strategies_makes_one_per_configured_account():
    specs = (
        AccountSpec("main"),
        AccountSpec(
            "random-01",
            policy="external",
            strategy="random",
            seed=5,
            strategy_settings={"random_rate": 0.3},
        ),
        AccountSpec("trend-01", policy="external", strategy="ma_cross"),
        AccountSpec("hand-01", policy="external"),
    )
    built = build_strategies(specs, history)
    assert set(built) == {"random-01", "trend-01"}
    assert (built["random-01"].name, built["trend-01"].name) == ("random", "ma_cross")
    assert built["random-01"].seed == 5
    assert built["random-01"].settings.random_rate == 0.3


def put_bars(store, count, end_ms):
    rows = []
    for number in range(count):
        ts_ms = end_ms - (count - number) * MINUTE_MS
        for kind, shift in (("bid", -0.005), ("ask", 0.005)):
            price = Decimal(f"{100 + number * 0.001 + shift:.4f}")
            rows.append(Bar("gmo_fx", "USD_JPY", ts_ms, kind, price, price, price, price, "quote"))
    store.upsert_bars(rows)


def test_series_from_store_returns_only_confirmed_bars_within_the_lookback(tmp_path):
    now = START_MS + 6 * DAY_MS
    with Store(tmp_path / "fx.sqlite3") as store:
        put_bars(store, 5 * 1440, now + 30 * MINUTE_MS)
        bars = series_from_store(store, lookback_days=2)(view(now))
    assert bars.ts_ms[-1] == now - MINUTE_MS
    assert bars.ts_ms[0] >= now - 2 * DAY_MS
    assert len(bars.ts_ms) > 2 * 1400


def test_series_from_store_without_bars_is_empty(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as store:
        assert len(series_from_store(store)(view(START_MS)).ts_ms) == 0
