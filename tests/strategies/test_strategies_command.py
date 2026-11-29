from decimal import Decimal
from pathlib import Path

import pytest
from strategies_data import DAY_MS, START_MS, walk

from fx_trader.ledger import journal
from fx_trader.ledger.records import Prediction as LedgerPrediction
from fx_trader.ledger.records import Trade as LedgerTrade
from fx_trader.models import MINUTE_MS, Bar
from fx_trader.predict.config import load_predict_config
from fx_trader.storage import Store
from fx_trader.strategies.command import render, run_strategies
from fx_trader.strategies.records import load_trades

CONFIG = load_predict_config(Path(__file__).parents[2] / "config" / "predict.toml")
DAYS = 50
END_MS = START_MS + DAYS * DAY_MS
# 最終確認の日数を引くと、境目が系列の終わりになる
NOW_MS = END_MS + CONFIG.holdout_days * DAY_MS


@pytest.fixture
def store(tmp_path):
    series = walk(DAYS, seed=11)
    with Store(tmp_path / "fx.sqlite3") as opened:
        bars = []
        for ts_ms, mid, spread in zip(
            series.ts_ms.tolist(), series.close.tolist(), series.spread.tolist(), strict=True
        ):
            for price_type, side in (("bid", -1), ("ask", 1)):
                price = Decimal(f"{mid + side * spread / 2:.5f}")
                bars.append(
                    Bar(
                        "gmo_fx", "USD_JPY", ts_ms, price_type, price, price, price, price, "broker"
                    )
                )
        opened.upsert_bars(bars)
        yield opened


def run(store, **changes):
    options = dict(
        source="gmo_fx",
        symbol="USD_JPY",
        horizon_min=15,
        days=10,
        runs=4,
        names=("tokyo_open", "ma_cross"),
        seed=1,
        now_ms=NOW_MS,
    )
    return run_strategies(store, CONFIG, **(options | changes))


def test_result_shape_and_no_writes_by_default(store):
    result = run(store)
    assert result["period"] == {"start_ms": END_MS - 10 * DAY_MS, "end_ms": END_MS}
    assert set(result["strategies"]) == {"tokyo_open", "ma_cross"}
    assert result["tried"] == 3
    assert result["confirm_used"] is False and result["holdout_used"] is False
    assert result["random"]["runs"] == 4
    assert result["grid"]
    assert load_trades(store) == [] and store.trials() == []
    text = render(result)
    assert "乱数売買 4回" in text and "tokyo_open" in text


def test_record_saves_trades_and_trial(store):
    result = run(store, record=True)
    saved = load_trades(store)
    assert {t.strategy for t in saved} == {"tokyo_open", "ma_cross", "random"}
    assert {t.run for t in saved if t.strategy == "random"} == {0, 1, 2}
    assert all(t.symbol == "USD_JPY" and t.source == "gmo_fx" for t in saved)
    # 期間の外の取引は記録しない
    assert all(result["period"]["start_ms"] <= t.entry_ms < END_MS for t in saved)
    (trial,) = store.trials()
    assert trial["kind"] == "strategies" and trial["tried"] == 3
    assert trial["holdout_used"] is False


def test_period_end_follows_the_boundary(store):
    early = run(store, now_ms=NOW_MS - 5 * DAY_MS)
    assert early["period"]["end_ms"] == END_MS - 5 * DAY_MS


def test_unknown_strategy_and_missing_prices(store):
    with pytest.raises(ValueError):
        run(store, names=("random",))
    with pytest.raises(ValueError):
        run(store, source="fxcm", symbol="EUR_JPY")


def test_earliest_saved_boundary_of_any_horizon_is_used(store):
    # 240分の境目だけが保存されている時も、15分の読みはそれより前で切る
    boundary = END_MS - 7 * DAY_MS
    store.save_checkpoint("holdout_start:USD_JPY:240", {"start_ms": boundary})
    result = run(store)
    assert result["period"]["end_ms"] == boundary


def put_ledger(store, account_id, version, pnls, symbol="USD_JPY", horizon=15, first_day=40):
    # 運用した取引を、予測の間隔(15分)の時刻に記録する
    predictions, trades = [], []
    for number, pnl in enumerate(pnls):
        ts_ms = START_MS + first_day * DAY_MS + number * 3 * 3_600_000
        made = LedgerPrediction(
            ts_ms, symbol, horizon, version, 1, 0.5, 0.0, 0.0, 0.0, None, 100.0, 0.01, account_id
        )
        predictions.append(made)
        trades.append(
            LedgerTrade(
                f"t{symbol}{horizon}{first_day}-{number}", "virtual", "fx", symbol, "buy",
                1000.0, 1.0, ts_ms + MINUTE_MS, ts_ms + 16 * MINUTE_MS, 100.0, 100.1, 0.0,
                pnl, "horizon", made.key, None, account_id,
            )
        )  # fmt: skip
    journal.save(store, predictions + trades)


def test_from_ledger_adds_per_account_tables_next_to_the_backtest(store):
    put_ledger(store, "random-01", "random", [5.0, -3.0, 4.0, -1.0, 2.0, 6.0])
    put_ledger(store, "trend-01", "ma_cross", [-2.0, -4.0, 1.0], first_day=41)
    # 別の銘柄と時間幅の取引は、表に入れない
    put_ledger(store, "trend-01", "ma_cross", [9.0], symbol="EUR_JPY")
    put_ledger(store, "trend-01", "ma_cross", [9.0], horizon=60, first_day=42)
    result = run(store, from_ledger=True)
    # 過去データの結果は、そのまま残る
    assert set(result["strategies"]) == {"tokyo_open", "ma_cross"}
    accounts = result["ledger"]["accounts"]
    assert set(accounts) == {"random-01", "trend-01"}
    random = accounts["random-01"]
    assert random["trades"] == 6 and random["strategies"] == ["random"]
    assert random["mean_pnl_rate"] == pytest.approx(13.0 / 6 / 100_000.0)
    assert random["win_rate"] == pytest.approx(4 / 6)
    assert accounts["trend-01"]["trades"] == 3
    assert accounts["trend-01"]["strategies"] == ["ma_cross"]
    # 場面ごとの表は、口座ごとに、過去データの表と同じ形
    assert random["scenes"] and set(random["scenes"][0]) == {
        "strategy", "scene", "count", "mean_pnl_rate", "win_rate", "score"
    }  # fmt: skip
    assert sum(row["count"] for row in random["scenes"]) <= 6
    text = render(result)
    assert "仮想運用の口座別の成績" in text and "random-01" in text and "trend-01" in text
    # 読むだけで、保存先を変えない
    assert load_trades(store) == [] and store.trials() == []


def test_without_from_ledger_there_is_no_ledger_section(store):
    put_ledger(store, "random-01", "random", [1.0])
    result = run(store)
    assert "ledger" not in result
    assert "仮想運用" not in render(result)


def test_from_ledger_with_no_virtual_trades_is_empty_and_renders(store):
    result = run(store, from_ledger=True)
    assert result["ledger"] == {"accounts": {}}
    assert "記録した取引がありません" in render(result)
