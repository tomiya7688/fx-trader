from decimal import Decimal
from pathlib import Path

import pytest
from external_data import DAY_MS, START_MS, walk

from fx_trader.external.command import run_externals
from fx_trader.external.experts import external_names
from fx_trader.models import Bar
from fx_trader.predict.config import load_predict_config
from fx_trader.storage import Store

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
        days=8,
        runs=4,
        names=("tsmom", "ibs_reversion"),
        now_ms=NOW_MS,
    )
    return run_externals(store, CONFIG, **(options | changes))


def test_result_shape_and_no_writes_by_default(store):
    before = len(store.trials())
    result = run(store)
    assert result["period"]["last_ms"] <= END_MS
    assert {item["name"] for item in result["experts"]} == {"tsmom", "ibs_reversion"}
    assert result["trial_count"] == 2
    assert result["holdout_used"] is False and result["confirm_used"] is False
    assert len(store.trials()) == before


def test_record_saves_the_tried_keys_and_the_next_run_counts_them(store):
    run(store, record=True)
    saved = [item for item in store.trials() if item["kind"] == "external"]
    assert len(saved) == 1 and len(saved[0]["trial_keys"]) == 2
    again = run(store, names=("tsmom", "supertrend"), record=True)
    # 記録済みの2件と、新しい1件
    assert again["trial_count"] == 3


def test_unknown_names_and_missing_settings_are_rejected(store):
    with pytest.raises(ValueError):
        run(store, names=("nope",))
    with pytest.raises(ValueError):
        run(store, horizon_min=7)
    with pytest.raises(ValueError):
        run(store, symbol="NOPE_JPY")


def test_default_runs_every_expert(store):
    result = run(store, names=(), days=6)
    assert [item["name"] for item in result["experts"]] == list(external_names())
