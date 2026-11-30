import contextlib
import io
import json
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from macro_data import open_ms, spec, walk_closes, weekdays
from pipeline_data import END_MS, small_config

from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.macro import spec_from_dict
from fx_trader.models import Bar
from fx_trader.predict import registry
from fx_trader.predict.blend import BlendSettings
from fx_trader.predict.evaluate import final_check, train
from fx_trader.predict.features import FEATURE_VERSION
from fx_trader.predict.orchestrate_blend import indicator_rows
from fx_trader.predict.registry import ModelMismatch, load_meta, load_model, predict_latest
from fx_trader.runtime.sources import predict_from_registry
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")

DEFAULT = Path(__file__).resolve().parents[2] / "config" / "default.toml"
# 最後の日足(3月12日)の取引日
LAST_DAY = date(2026, 3, 12)
SPECS = {
    "^GSPC": spec(features=("1d", "5d", "z20")),
    "^VIX": spec("^VIX", "vix", close_time="16:15", features=("1d", "z20")),
}


def daily_bars(symbol, closes, days):
    return [
        Bar(
            "yahoo_1d",
            symbol,
            open_ms(day),
            "trade",
            *[Decimal(f"{close:.4f}")] * 4,
            "file",
            None,
        )
        for day, close in zip(days, closes, strict=True)
    ]


def put_daily(path, seeds=(1, 2), last=LAST_DAY, count=60):
    days = weekdays(last, count)
    with Store(path) as store:
        for (symbol, _), seed in zip(SPECS.items(), seeds, strict=True):
            store.upsert_bars(daily_bars(symbol, walk_closes(count, seed), days))


def data_config():
    config = load_config(DEFAULT)
    from dataclasses import replace

    return replace(config, macro=dict(SPECS))


def run_train(db, models, macro_store=None, groups=("macro",)):
    with Store(db) as store:
        return train(
            store,
            small_config(feature_groups=groups),
            models,
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic"],
            now_ms=END_MS,
            progress=lambda message: None,
            data_config=data_config(),
            macro_store=macro_store,
        )


@pytest.fixture
def aux(tmp_path):
    path = tmp_path / "macro_aux.sqlite3"
    put_daily(path)
    return path


@pytest.fixture
def macro_trained(fx_db, aux, tmp_path):
    models = tmp_path / "models"
    with Store(aux) as macro_store:
        records = run_train(fx_db, models, macro_store)
    return records, models


def first_ok(records):
    ok = [record for record in records if record["status"] == "ok"]
    assert ok, [record["reason"] for record in records]
    return ok[0]


def predict(db, models, version, aux=None, now_ms=END_MS):
    with Store(db) as store:
        if aux is None:
            return predict_latest(store, models, version, now_ms)
        with Store(aux) as macro_store:
            return predict_latest(store, models, version, now_ms, macro_store=macro_store)


def test_train_saves_the_series_in_the_version(macro_trained):
    records, models = macro_trained
    record = first_ok(records)
    meta = load_meta(models, record["version"])
    assert meta["feature_version"] == FEATURE_VERSION == 5
    assert meta["feature_groups"] == ["macro"]
    assert [item["symbol"] for item in meta["macro"]] == ["^GSPC", "^VIX"]
    assert [spec_from_dict(item) for item in meta["macro"]] == [SPECS["^GSPC"], SPECS["^VIX"]]
    assert meta["features"][-5:] == [
        "macro_gspc_1d",
        "macro_gspc_5d",
        "macro_gspc_z20",
        "macro_vix_1d",
        "macro_vix_z20",
    ]
    # 試行の記録に、系列の日数と期間を残す。予測の時刻(3月12日0時)より後に始まる足は読まない
    assert record["macro"] == [
        {"symbol": "^GSPC", "rows": 59, "first_day": "2025-12-19", "last_day": "2026-03-11"},
        {"symbol": "^VIX", "rows": 59, "first_day": "2025-12-19", "last_day": "2026-03-11"},
    ]


def test_train_without_macro_group_saves_no_series(fx_db, tmp_path):
    records = run_train(fx_db, tmp_path / "models", groups=())
    meta = load_meta(tmp_path / "models", first_ok(records)["version"])
    assert meta["macro"] == [] and meta["feature_groups"] == []


def test_macro_group_without_configured_series_fails(fx_db, tmp_path, aux):
    from dataclasses import replace

    with Store(fx_db) as store, Store(aux) as macro_store:
        records = train(
            store,
            small_config(feature_groups=("macro",)),
            tmp_path / "models",
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic"],
            now_ms=END_MS,
            progress=lambda message: None,
            data_config=replace(load_config(DEFAULT), macro={}),
            macro_store=macro_store,
        )
    assert records[0]["status"] == "failed" and "macro" in records[0]["reason"]


def test_train_fails_when_a_series_has_no_daily_bars(fx_db, tmp_path):
    empty = tmp_path / "empty.sqlite3"
    with Store(empty):
        pass
    with Store(empty) as macro_store:
        records = run_train(fx_db, tmp_path / "models", macro_store)
    assert records[0]["status"] == "failed" and "日足" in records[0]["reason"]


def test_predict_uses_the_saved_series_and_the_aux_store(macro_trained, fx_db, aux):
    records, models = macro_trained
    version = first_ok(records)["version"]
    prediction = predict(fx_db, models, version, aux)
    assert prediction is not None
    # 価格の保存先に日足を写しても、補助の保存先を渡した場合と同じ予測になる
    other = fx_db.parent / "same.sqlite3"
    shutil.copy(fx_db, other)
    put_daily(other)
    again = predict(other, models, version)
    assert again == prediction


def test_predict_ignores_daily_bars_confirmed_after_now(macro_trained, fx_db, aux):
    records, models = macro_trained
    version = first_ok(records)["version"]
    before = predict(fx_db, models, version, aux)
    # 3月12日0時UTC(END_MS)より後に確定する日足を足しても、書き換えても、予測は同じ
    later = weekdays(date(2026, 3, 20), 6)[-6:]
    with Store(aux) as store:
        for symbol in SPECS:
            store.upsert_bars(daily_bars(symbol, [1.0, 1e6, 3.0, 4.0, 5.0, 6.0], later))
        store.upsert_bars(daily_bars("^GSPC", [1e9], [LAST_DAY]))
    assert predict(fx_db, models, version, aux) == before


def test_predict_changes_when_a_confirmed_daily_bar_changes(macro_trained, fx_db, aux, monkeypatch):
    records, models = macro_trained
    version = first_ok(records)["version"]
    seen = []
    original = registry.build_features

    def spy(*args, **kwargs):
        features = original(*args, **kwargs)
        seen.append(features.matrix[-1].copy())
        return features

    monkeypatch.setattr(registry, "build_features", spy)
    predict(fx_db, models, version, aux)
    # END_MSの前に確定した3月11日の日足を書き換える
    with Store(aux) as store:
        store.upsert_bars(daily_bars("^GSPC", [1e5], [date(2026, 3, 11)]))
    predict(fx_db, models, version, aux)
    before, after = seen
    assert not np.array_equal(before[-5:], after[-5:])
    # 価格の列と他の系列(^VIX)の列は変わらない
    assert np.array_equal(before[:-5], after[:-5])
    assert np.array_equal(before[-2:], after[-2:])


def test_predict_fails_when_the_saved_series_has_no_bars(macro_trained, fx_db, tmp_path):
    records, models = macro_trained
    version = first_ok(records)["version"]
    empty = tmp_path / "empty.sqlite3"
    with Store(empty):
        pass
    with pytest.raises(ValueError, match="日足"):
        predict(fx_db, models, version, empty)


def test_old_feature_version_is_refused(macro_trained, fx_db):
    records, models = macro_trained
    version = first_ok(records)["version"]
    meta_path = models / version / "meta.json"
    assert meta_path.exists()
    text = meta_path.read_text(encoding="utf-8").replace(
        '"feature_version": 5', '"feature_version": 3'
    )
    meta_path.write_text(text, encoding="utf-8")
    with pytest.raises(ModelMismatch, match="版番号"):
        load_model(models, version)


def test_mismatched_series_in_meta_is_refused(macro_trained):
    records, models = macro_trained
    version = first_ok(records)["version"]
    meta_path = models / version / "meta.json"
    text = meta_path.read_text(encoding="utf-8").replace('"name": "vix"', '"name": "volatility"')
    meta_path.write_text(text, encoding="utf-8")
    with pytest.raises(ModelMismatch, match="特徴"):
        load_model(models, version)


def test_final_check_builds_the_same_columns(macro_trained, fx_db, aux):
    records, models = macro_trained
    version = first_ok(records)["version"]
    with Store(fx_db) as store, Store(aux) as macro_store:
        record = final_check(
            store,
            models,
            version,
            now_ms=END_MS,
            fx_holidays=(),
            macro_store=macro_store,
        )
    assert record["status"] == "ok"
    assert record["features"] == load_meta(models, version)["features"]


def test_indicator_rows_builds_the_same_columns_as_the_version(macro_trained, fx_db, aux):
    records, models = macro_trained
    version = first_ok(records)["version"]
    meta = load_meta(models, version)
    holdout_ms = int(meta["holdout_start"])
    with Store(fx_db) as store, Store(aux) as macro_store:
        rows = indicator_rows(
            store,
            meta,
            BlendSettings(min_fit_rows=100, refit_days=1),
            0,
            holdout_ms,
            macro_store=macro_store,
        )
        assert len(rows.ts_ms) > 0
        # 外部市場の日足がなければ、版と同じ列を作れず失敗する
        empty = fx_db.parent / "empty.sqlite3"
        with Store(empty) as nothing, pytest.raises(ValueError, match="日足"):
            indicator_rows(
                store,
                meta,
                BlendSettings(min_fit_rows=100, refit_days=1),
                0,
                holdout_ms,
                macro_store=nothing,
            )


def test_runtime_provider_passes_the_macro_store(macro_trained, fx_db, aux):
    records, models = macro_trained
    version = first_ok(records)["version"]
    target = SimpleNamespace(version=version)
    with Store(fx_db) as store, Store(aux) as macro_store:
        predict_with = predict_from_registry(store, models, macro_store)
        got = predict_with(target, END_MS)
        assert got == predict_latest(store, models, version, END_MS, macro_store=macro_store)
        assert got is not None


def test_predict_command_reads_the_aux_database(macro_trained, fx_db, aux, tmp_path):
    records, models = macro_trained
    version = first_ok(records)["version"]
    text = DEFAULT.read_text(encoding="utf-8")
    text = text.replace('"data/fx_trader.sqlite3"', json.dumps(fx_db.as_posix()))
    text = text.replace('"data/yahoo_aux.sqlite3"', json.dumps(aux.as_posix()))
    config = tmp_path / "config.toml"
    config.write_text(text, encoding="utf-8")
    # 模型の保存先は、価格の保存先と同じフォルダの models
    assert models == fx_db.parent / "models"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(["--config", str(config), "predict", "--version", version], now_ms=END_MS)
    assert code == 0
    assert json.loads(out.getvalue())["direction"] in (-1, 0, 1)
