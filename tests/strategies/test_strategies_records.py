import numpy as np
import pytest
from strategies_data import START_MS, walk

from fx_trader.ledger import journal
from fx_trader.ledger.records import Prediction as LedgerPrediction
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
    trades_from_ledger,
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


def test_the_account_id_must_have_the_shape_of_an_account_identifier():
    for bad in ("Random", "has space", "", "x" * 33):
        with pytest.raises(ValueError):
            sample(account_id=bad)
    # 戦略の名前(random、ma_cross)も、仮想口座の識別子(random-01)も同じ形
    assert sample(account_id="ma_cross").account_id == "ma_cross"
    assert sample(account_id="random-01").account_id == "random-01"


def test_old_rows_without_an_account_id_are_read_as_the_strategy_name(store):
    from dataclasses import asdict

    body = asdict(sample(strategy="ma_cross", account_id="x"))
    del body["account_id"]
    store.append_ledger([(KIND, "ma_cross|0|USD_JPY|60|1", body)])
    broken = dict(body, account_id="Not Valid")
    store.append_ledger([(KIND, "ma_cross|0|USD_JPY|60|2", broken)])
    loaded = load_trades(store)
    assert [t.account_id for t in loaded] == ["ma_cross", "ma_cross"]
    assert load_trades(store, account_id="ma_cross") == loaded
    assert load_trades(store, account_id="random-01") == []


def test_load_trades_can_filter_by_account(store):
    save_trades(
        store,
        [
            sample(account_id="random"),
            sample(account_id="random-01", entry_ms=START_MS + 9 * MINUTE_MS),
        ],
    )
    assert [t.account_id for t in load_trades(store, account_id="random-01")] == ["random-01"]
    assert len(load_trades(store, "random")) == 2


def ledger_prediction(ts_ms, account_id, version="random", horizon=15):
    return LedgerPrediction(
        ts_ms, "USD_JPY", horizon, version, 1, 0.5, 0.0, 0.0, 0.0, None, 150.0, 0.003, account_id
    )


def ledger_trade(prediction, account_id, pnl, side="buy", account="virtual", number=1):
    return LedgerTrade(
        f"t{number}", account, "fx", "USD_JPY", side, 1000.0, 1.0, prediction.ts_ms + MINUTE_MS,
        prediction.ts_ms + 16 * MINUTE_MS, 150.0, 150.1, 0.1, pnl, "horizon", prediction.key,
        None, account_id,
    )  # fmt: skip


def test_ledger_trades_become_strategy_trades_per_virtual_account(store):
    ts_ms = START_MS + 30 * MINUTE_MS
    random_p = ledger_prediction(ts_ms, "random-01")
    trend_p = ledger_prediction(ts_ms, "trend-01", version="ma_cross")
    main_p = ledger_prediction(ts_ms, "main", version="v-usd-15")
    real_p = ledger_prediction(ts_ms + 15 * MINUTE_MS, "main", version="v-usd-15")
    journal.save(store, [random_p, trend_p, main_p, real_p])
    journal.save(
        store,
        [
            ledger_trade(random_p, "random-01", 150.0, number=1),
            ledger_trade(trend_p, "trend-01", -300.0, side="sell", number=1),
            ledger_trade(main_p, "main", 15.0, number=1),
            # 実口座の取引は読まない
            ledger_trade(real_p, "main", 99.0, account="real", number=2),
        ],
    )
    scene_ts = np.array([ts_ms - 15 * MINUTE_MS, ts_ms, ts_ms + 15 * MINUTE_MS])
    scene_codes = np.array([1, 7, 9], dtype=np.int8)
    made = trades_from_ledger(store, source="gmo_fx", scene_ts=scene_ts, scene_codes=scene_codes)
    by_account = {t.account_id: t for t in made}
    assert set(by_account) == {"random-01", "trend-01", "main"}
    random_trade = by_account["random-01"]
    # 戦略の名前は予測の版。口座の識別子は、記録の口座
    assert (random_trade.strategy, random_trade.account_id) == ("random", "random-01")
    assert by_account["trend-01"].strategy == "ma_cross"
    assert by_account["main"].strategy == "v-usd-15"
    assert (random_trade.symbol, random_trade.source, random_trade.horizon_min) == (
        "USD_JPY",
        "gmo_fx",
        15,
    )
    # 損益の割合は、損益 ÷ (建値 × 数量)。向きは売買。場面は予測の時刻の場面
    assert random_trade.pnl_rate == pytest.approx(150.0 / (150.0 * 1000.0))
    assert by_account["trend-01"].pnl_rate == pytest.approx(-300.0 / (150.0 * 1000.0))
    assert (random_trade.direction, by_account["trend-01"].direction) == (1, -1)
    assert random_trade.scene == 7
    assert (random_trade.entry_ms, random_trade.exit_ms) == (
        ts_ms + MINUTE_MS,
        ts_ms + 16 * MINUTE_MS,
    )
    # 絞り込み
    only = trades_from_ledger(
        store, source="gmo_fx", scene_ts=scene_ts, scene_codes=scene_codes, account_ids=["trend-01"]
    )
    assert [t.account_id for t in only] == ["trend-01"]
    # 場面の表にない時刻は、場面-1
    unknown = trades_from_ledger(
        store, source="gmo_fx", scene_ts=scene_ts[:1], scene_codes=scene_codes[:1]
    )
    assert {t.scene for t in unknown} == {-1}
    # 保存先を変えない
    assert load_trades(store) == []


def test_ledger_trades_without_a_known_prediction_are_skipped(store):
    prediction = ledger_prediction(START_MS, "random-01")
    journal.save(store, [ledger_trade(prediction, "random-01", 1.0)])
    assert trades_from_ledger(
        store, source="gmo_fx", scene_ts=np.empty(0, dtype=np.int64),
        scene_codes=np.empty(0, dtype=np.int8),
    ) == []  # fmt: skip
