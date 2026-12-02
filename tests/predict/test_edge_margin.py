import shutil

import numpy as np
from pipeline_data import END_MS, small_config
from predict_helpers import Trained, light_models

from fx_trader.predict.backtest import Costs
from fx_trader.predict.decision import decide, entry_cost
from fx_trader.predict.evaluate import train
from fx_trader.predict.registry import load_signals
from fx_trader.storage import Store


def test_costs_default_margin_keeps_old_behavior():
    assert Costs(0.0001, 0.5).edge_margin == 1.0


def test_margin_scales_the_threshold_only():
    prob = np.array([0.9, 0.9, 0.1])
    size = np.array([2.0, 2.0, 2.0])
    change = np.array([1.5, 0.5, -1.5])
    cost = entry_cost(np.full(3, 100.0), np.full(3, 0.1), Costs(0.0, 0.0))
    plain = decide("change", prob, size, change, cost)
    wide = decide("change", prob, size, change, cost * 10)
    # 余裕を大きくすると、建つ行は減るだけで、増えも向きの反転もない
    assert (wide != 0).sum() < (plain != 0).sum()
    assert np.all((wide == 0) | (wide == plain))


def test_larger_margin_gives_fewer_signals(fx_template, tmp_path_factory):
    results = {}
    for margin in (1.0, 50.0):
        root = tmp_path_factory.mktemp(f"margin{int(margin)}")
        db, saved = root / "fx.sqlite3", root / "models"
        shutil.copy(fx_template, db)
        with light_models(), Store(db) as store:
            records = train(
                store,
                small_config(edge_margin=margin),
                saved,
                symbol="USD_JPY",
                horizon_min=15,
                source="fxcm",
                methods=["logistic"],
                now_ms=END_MS,
                progress=lambda message: None,
            )
        trained = Trained(db, saved, records)
        assert all(record["status"] == "ok" for record in records)
        results[margin] = {
            record["decision"]: int(
                (load_signals(saved, record["version"])["direction"] != 0).sum()
            )
            for record in trained.records
        }
    for decision, count in results[1.0].items():
        assert results[50.0][decision] <= count
    assert sum(results[50.0].values()) < sum(results[1.0].values())
