from decimal import Decimal
from pathlib import Path

import pytest
from strategies_data import DAY_MS, START_MS, walk

from fx_trader.models import Bar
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
