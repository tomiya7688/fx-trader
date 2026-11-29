import numpy as np
import pytest
from strategies_data import START_MS, walk

from fx_trader.ledger import journal
from fx_trader.ledger.records import Trade as LedgerTrade
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs
from fx_trader.storage import Store
from fx_trader.strategies.records import (
    KIND,
    StrategyTrade,
    load_trades,
    make_trades,
    save_trades,
)
from fx_trader.strategies.runs import RunSettings, run_strategy


def sample(**changes):
    body = dict(
        strategy="random",
        run=0,
        account_id="random",
        symbol="USD_JPY",
        source="fxcm",
        horizon_min=60,
        scene=3,
        entry_ms=START_MS + 2 * MINUTE_MS,
        exit_ms=START_MS + 20 * MINUTE_MS,
        direction=1,
        entry_price=100.0,
        exit_price=100.5,
        pnl_rate=0.004,
        move_stops=1.5,
        reason="horizon",
    )
    return StrategyTrade(**(body | changes))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


def test_roundtrip_and_kind_is_separate(store):
    save_trades(store, [sample(), sample(strategy="ma_cross", run=0)])
    loaded = load_trades(store)
    assert loaded == [sample(), sample(strategy="ma_cross", run=0)]
    assert load_trades(store, "ma_cross") == [sample(strategy="ma_cross", run=0)]
    # 通常の取引の記録には混ざらない
    assert journal.load(store, LedgerTrade) == []
    assert len(store.ledger_rows(KIND)) == 2


def test_same_key_is_corrected_by_later_row(store):
    save_trades(store, [sample(pnl_rate=0.001)])
    save_trades(store, [sample(pnl_rate=0.002)])
    assert [t.pnl_rate for t in load_trades(store)] == [0.002]


@pytest.mark.parametrize(
    "changes",
    [
        {"strategy": ""},
        {"direction": 0},
        {"scene": 16},
        {"exit_ms": START_MS},
        {"pnl_rate": float("nan")},
    ],
)
def test_invalid_records(changes):
    with pytest.raises(ValueError):
        sample(**changes)


def test_make_trades_from_simulation():
    series = walk(6, seed=2)
    settings = RunSettings(60, 2.0, Costs(0.00002, 0.5))
    stop = np.full(len(series.ts_ms), 0.5)
    trades = run_strategy("tokyo_open", series, settings, stop=stop)
    # 予測の時刻は、約定の足の開始の1分前
    predicted = np.array([t.entry_ms - MINUTE_MS for t in trades], dtype=np.int64)
    made = make_trades(
        trades,
        series,
        stop,
        strategy="tokyo_open",
        run=0,
        symbol="USD_JPY",
        source="fxcm",
        horizon_min=60,
        scene_ts=predicted[:2],
        scene_codes=np.array([5, 6], dtype=np.int8),
    )
    assert len(made) == len(trades) >= 3
    assert [t.scene for t in made][:3] == [5, 6, -1]
    first, source = made[0], trades[0]
    assert first.account_id == "tokyo_open"
    assert first.move_stops == pytest.approx(
        source.direction * (source.exit_price - source.entry_price) / 0.5
    )
