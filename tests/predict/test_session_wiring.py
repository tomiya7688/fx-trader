import numpy as np
import pytest
from equity_data import START_MS as EQUITY_START
from equity_data import exchanges
from pipeline_data import FX_SPREAD, MINUTES, START_MS, mid_prices

from fx_trader.models import MINUTE_MS
from fx_trader.predict import sessions
from fx_trader.predict.backtest import Costs, simulate
from fx_trader.predict.execution import Plan, execute
from fx_trader.predict.features import build_features
from fx_trader.predict.labels import make_labels
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule, rule_of

# 置き換えの前の実装で求めた値。FXと暗号資産の結果が変わらないことを確かめる
GOLDEN_FEATURES = (680, 30, 2459.163, 274000000)
GOLDEN_LABELS = {
    15: (680, 679, 11, 0.906),
    60: (680, 676, 4, 2.364),
    240: (477, 664, -2, 0.0809),
    1440: (533, 657, -577, -325.2341),
}
GOLDEN_SIMULATE = {
    15: (81, -0.02488853, 680260000),
    240: (57, -0.09742065, 16700000),
    1440: (31, -0.05492943, 496420000),
}
GOLDEN_EXECUTE = (14, -0.00103149, 404800000)
GROUPS = ["levels", "round", "session", "events"]


def fx_series():
    close = mid_prices(1)
    ts = START_MS + np.arange(MINUTES, dtype=np.int64) * MINUTE_MS
    return Series(ts, close, close + 0.05, close - 0.05, close, np.full(MINUTES, FX_SPREAD))


@pytest.mark.parametrize("explicit", [False, True])
def test_features_and_labels_keep_the_values_before_the_rule_was_used(explicit):
    series = fx_series()
    extra = {"rule": FX_CRYPTO_RULE} if explicit else {}
    features = build_features(series, step_min=15, others={}, groups=GROUPS, **extra)
    rows, columns = features.matrix.shape
    total = round(float(features.matrix.astype(np.float64).sum()), 3)
    assert (rows, columns, total, int(features.ts_ms.sum() % 10**9)) == GOLDEN_FEATURES
    args = (FX_CRYPTO_RULE,) if explicit else ()
    for horizon, expected in GOLDEN_LABELS.items():
        window = (FX_CRYPTO_RULE if explicit else sessions).prediction_window(
            features.ts_ms, horizon
        )
        labels = make_labels(series, features.index, horizon, *args)
        found = (
            int(window.sum()),
            int(labels.valid.sum()),
            int(labels.direction.astype(int).sum()),
            round(float(np.nansum(labels.change)), 4),
        )
        assert found == expected


@pytest.mark.parametrize("explicit", [False, True])
def test_simulate_and_execute_keep_the_values_before_the_rule_was_used(explicit):
    series = fx_series()
    features = build_features(series, step_min=15, others={}, groups=GROUPS)
    costs = Costs(0.00002, 0.5)
    stop = np.full(MINUTES, 0.3)
    signals = [(int(i), 1 if k % 2 else -1) for k, i in enumerate(features.index[::7])]
    extra = {"rule": FX_CRYPTO_RULE} if explicit else {}
    for horizon, (count, total, exits) in GOLDEN_SIMULATE.items():
        trades = simulate(series, signals, horizon_min=horizon, stop=stop, costs=costs, **extra)
        assert len(trades) == count
        assert sum(trade.pnl_rate for trade in trades) == pytest.approx(total, abs=1e-8)
        assert sum(trade.exit_ms for trade in trades) % 10**9 == exits
    plan = Plan("limit", 1.5, 5)
    made = []
    for k, i in enumerate(features.index[::50]):
        direction = 1 if k % 2 else -1
        made.append(
            execute(series, int(i), direction, 0.3, 0.2, 240, plan, costs, *(extra.values()))
        )
    done = [trade for trade in made if trade]
    assert len(done) == GOLDEN_EXECUTE[0]
    assert sum(trade.pnl_rate for trade in done) == pytest.approx(GOLDEN_EXECUTE[1], abs=1e-8)
    assert sum(trade.exit_ms for trade in done) % 10**9 == GOLDEN_EXECUTE[2]


def test_fx_rule_methods_equal_the_module_functions():
    rng = np.random.default_rng(3)
    ts = START_MS + rng.integers(0, 40 * 86_400_000, 500).astype(np.int64)
    rule = FX_CRYPTO_RULE
    assert np.array_equal(rule.trading_day(ts), sessions.trading_day(ts))
    assert np.array_equal(rule.next_close_all(ts), sessions.next_close_all(ts))
    assert np.array_equal(rule.no_entry(ts), sessions.no_entry(ts))
    for horizon in (15, 60, 240, 1440):
        assert np.array_equal(
            rule.prediction_window(ts, horizon), sessions.prediction_window(ts, horizon)
        )
        assert np.array_equal(rule.label_end_ms(ts, horizon), sessions.label_end_ms(ts, horizon))
        assert rule.stop_basis_min(horizon) == sessions.stop_basis_min(horizon)
    assert (rule.min_day_bars, rule.open_day_min) == (360, 360)


def test_rule_of_picks_the_rule_from_the_source_and_symbol():
    table = exchanges()
    sessions_table = {
        "yahoo_jp": {
            "no_entry_open_min": 5,
            "close_all_before_close_min": 10,
            "eod_min_remaining_min": 60,
        },
        "yahoo_us": {
            "no_entry_open_min": 5,
            "close_all_before_close_min": 10,
            "eod_min_remaining_min": 60,
        },
    }
    assert rule_of("gmo_fx", "USD_JPY") is FX_CRYPTO_RULE
    assert rule_of("gmo_crypto", "BTC", table, sessions_table) is FX_CRYPTO_RULE
    assert rule_of("yahoo", "SPY", table, sessions_table).exchange is table["us"]
    assert rule_of("yahoo", "7203.T", table, sessions_table).exchange is table["jpx"]
    with pytest.raises(ValueError, match="取引所"):
        rule_of("yahoo", "SPY")
    with pytest.raises(ValueError, match="取引日の設定"):
        rule_of("yahoo", "SPY", table, {})


def us_day_series(rule):
    """2026年10月5日(月)の米国の立会(夏時間)の1分足と、それ以外の足の長さを返す。"""
    start = EQUITY_START + 4 * 86_400_000
    minutes = np.arange(start, start + 86_400_000, MINUTE_MS, dtype=np.int64)
    minutes = minutes[rule.exchange.is_open(minutes)]
    close = 100 + 0.001 * np.arange(len(minutes))
    return Series(minutes, close, close + 0.01, close - 0.01, close, np.full(len(minutes), 0.01))


def test_equity_rule_closes_all_before_the_close_and_fx_rule_does_not():
    equity = SessionRule(exchanges()["us"], 5, 10, 60)
    series = us_day_series(equity)
    assert len(series.ts_ms) == 390
    stop = np.full(len(series.ts_ms), 5.0)
    costs = Costs(0.0, 0.0)
    trades = simulate(series, [(10, 1)], horizon_min=1440, stop=stop, costs=costs, rule=equity)
    assert [trade.reason for trade in trades] == ["close_all"]
    # 夏時間の引け(16時=20時UTC)の10分前
    close_all = sessions.next_close_all
    assert trades[0].exit_ms == int(series.ts_ms[0]) + (6 * 60 + 20) * MINUTE_MS
    assert close_all(series.ts_ms[10]) != trades[0].exit_ms
    # 場の始めの5分は建てない
    early = simulate(series, [(2, 1)], horizon_min=15, stop=stop, costs=costs, rule=equity)
    assert early == []


def test_equity_levels_features_need_the_equity_day_length():
    rule = SessionRule(exchanges()["jpx"], 5, 10, 60)
    start = EQUITY_START
    minutes = np.arange(start, start + 12 * 86_400_000, MINUTE_MS, dtype=np.int64)
    minutes = minutes[rule.exchange.is_open(minutes)]
    wave = 100 + np.sin(np.arange(len(minutes)) / 40.0) + 0.0005 * np.arange(len(minutes))
    series = Series(minutes, wave, wave + 0.02, wave - 0.02, wave, np.full(len(minutes), 0.03))
    # 日本の立会は325本で、FXの360本の基準では前の取引日にならない
    assert rule.min_day_bars == 300 and FX_CRYPTO_RULE.min_day_bars == 360
    with_rule = build_features(series, step_min=5, others={}, groups=["levels"], rule=rule)
    with_fx = build_features(series, step_min=5, others={}, groups=["levels"])
    assert len(with_rule.ts_ms) > 0
    assert len(with_fx.ts_ms) == 0
