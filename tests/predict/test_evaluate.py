import math
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from pipeline_data import (
    DAY_MS,
    END_MS,
    FX_SPREAD,
    HOLDOUT_MS,
    REAL_CONFIG,
    SOURCE_SHIFT,
    START_MS,
    delete_rows,
    make_crypto_db,
    make_fx_db,
    mid_prices,
    price_bars,
    small_config,
)
from predict_helpers import light_models

from fx_trader.market_hours import is_open
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.predict import evaluate
from fx_trader.predict.backtest import Trade
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.decision import DECISIONS
from fx_trader.predict.evaluate import (
    ResultNotSaved,
    final_check,
    input_for,
    other_symbols,
    stop_widths,
    train,
)
from fx_trader.predict.features import build_features, feature_names
from fx_trader.predict.indicators import atr
from fx_trader.predict.labels import make_labels
from fx_trader.predict.metrics import vote_signals
from fx_trader.predict.models import (
    BASE_METHODS,
    DirectionModel,
    EnsembleDirection,
    MoveModel,
    NotEnoughData,
    RangeModel,
)
from fx_trader.predict.registry import load_model, load_signals, predict_latest
from fx_trader.predict.series import Series, load_series, resample
from fx_trader.predict.sessions import label_end_ms, prediction_window
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")

# 約定の遅れ1分の場合の、区間の境目で空ける時間(15分幅)
EMBARGO_MS = 17 * MINUTE_MS


# {
#   "責務": {"run_train": "標準の引数を指定の値で置き換えて学習する"},
#   "処理": ["学習を呼ぶ"],
#   "引数": {"store": "保存先", "root": "模型の保存先", "changes": "置き換える引数"},
#   "戻り値": {"records": "試行の内容の一覧"}
# }
def run_train(store, root, **changes):
    arguments = {
        "symbol": "USD_JPY",
        "horizon_min": 15,
        "source": "fxcm",
        "methods": ["logistic"],
        "now_ms": END_MS,
        "progress": lambda message: None,
    }
    config = changes.pop("config", None) or small_config()
    return train(store, config, root, **(arguments | changes))


# {
#   "責務": {"fx_features": "保存したfxcmの全期間から、テストの側で独立に特徴と正解を作る"},
#   "処理": ["2銘柄を読み込み、特徴と正解を作る"],
#   "引数": {"db": "保存先のファイル"},
#   "戻り値": ["足", "特徴", "正解"]
# }
def fx_features(db):
    with Store(db) as store:
        series = load_series(store, "fxcm", "USD_JPY", 0, END_MS)
        other = load_series(store, "fxcm", "EUR_JPY", 0, END_MS)
    features = build_features(series, step_min=5, others={"EUR_JPY": other})
    return series, features, make_labels(series, features.index, 15)


# {
#   "責務": {"comparable": "実行のたびに変わる項目を除いた試行の内容を返す"},
#   "処理": ["版の名前、かかった時間、番号、日時を除く"],
#   "引数": {"record": "試行の内容"},
#   "戻り値": {"values": "比べる内容"}
# }
def comparable(record):
    ignored = ("version", "elapsed_seconds", "id", "logged_at")
    return {key: value for key, value in record.items() if key not in ignored}


def test_other_symbols():
    groups = small_config().groups
    assert other_symbols(groups, "BTC") == ("ETH",)
    assert other_symbols(groups, "USD_JPY") == ("EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD")
    assert other_symbols(groups, "FX_BTC_JPY") == ()


@pytest.mark.parametrize(
    ("source", "symbol", "others", "expected"),
    [
        (
            "fxcm",
            "USD_JPY",
            ["EUR_JPY"],
            ("gmo_fx", "USD_JPY", {"EUR_JPY": "EUR_JPY"}),
        ),
        ("histdata", "USD_JPY", [], ("gmo_fx", "USD_JPY", {})),
        ("gmo_fx", "USD_JPY", [], ("gmo_fx", "USD_JPY", {})),
        ("gmo_crypto", "BTC", ["ETH"], ("gmo_crypto", "BTC", {"ETH": "ETH"})),
        ("gmo_crypto", "ETH", ["BTC"], ("gmo_crypto", "ETH", {"BTC": "BTC"})),
        ("gmo_crypto", "BTC_JPY", [], ("gmo_crypto", "BTC_JPY", {})),
        (
            "gmo_crypto",
            "BTC_JPY",
            ["ETH_JPY"],
            ("gmo_crypto", "BTC_JPY", {"ETH_JPY": "ETH_JPY"}),
        ),
        ("gmo_crypto", "ETH_JPY", [], ("gmo_crypto", "ETH_JPY", {})),
        ("bitflyer", "BTC_JPY", ["ETH_JPY"], ("bitflyer", "BTC_JPY", {"ETH_JPY": "ETH_JPY"})),
    ],
)
def test_input_for(source, symbol, others, expected):
    assert input_for(source, symbol, others) == expected


def test_stop_widths_use_only_finished_buckets():
    count = 600
    ts = np.arange(count, dtype=np.int64) * MINUTE_MS
    close = 100 + np.random.default_rng(0).normal(0, 0.1, count).cumsum()
    series = Series(ts, close, close + 0.05, close - 0.05, close, np.full(count, 0.01))
    widths = stop_widths(series, 15, 2.0)
    bars = resample(series, 15)
    expected = 2.0 * atr(bars.high, bars.low, bars.close, 14)
    # 15本目のまとまりは分210から224。分224の足の終わりで、初めて使える
    assert widths[224] == expected[14]
    assert widths[223] == expected[13]
    assert widths[238] == expected[14]
    assert np.isnan(widths[:208]).all()
    # 後の価格を変えても、前の位置の幅は変わらない
    high = series.high.copy()
    high[300:] += 50
    changed = stop_widths(Series(ts, close, high, series.low, close, series.spread), 15, 2.0)
    assert np.array_equal(changed[:300], widths[:300], equal_nan=True)
    assert not np.array_equal(changed[300:], widths[300:])


def test_pipeline_on_synthetic_data(trained):
    records = trained.records
    with Store(trained.db) as store:
        saved = store.trials()
    assert [comparable(item) for item in saved] == [comparable(item) for item in records]
    assert [(item["method"], item["decision"]) for item in records] == [
        ("logistic", decision) for decision in DECISIONS
    ]
    for record in records:
        assert record["status"] == "ok", record.get("reason")
        check_decision_results(record)
        models, meta = load_model(trained.models, record["version"])
        assert (meta["method"], meta["decision"]) == (record["method"], record["decision"])
        assert meta["adopted"] is record["adopted"]
        assert meta["scores"] == record["results"]
        assert models.move.kind == "logistic"
    # 方式によらず、予測の行と採点は同じ
    for name in ("rows", "labelled_rows", "accuracy", "brier", "calibration", "baseline"):
        assert len({repr(item["results"][name]) for item in records}) == 1
    assert len({item["version"] for item in records}) == 3
    record = trained.record
    assert record["kind"] == "train"
    assert (record["symbol"], record["horizon_min"], record["source"]) == ("USD_JPY", 15, "fxcm")
    assert record["method"] == "logistic"
    assert record["input"] == {
        "source": "gmo_fx",
        "symbol": "USD_JPY",
        "others": {"EUR_JPY": "EUR_JPY"},
    }
    assert record["others"] == ["EUR_JPY"]
    assert record["excluded_others"] == ["AUD_JPY", "EUR_USD", "GBP_JPY"]
    assert record["periods"]["holdout_start_ms"] == HOLDOUT_MS
    assert record["folds"] >= 2
    assert record["folds_skipped"] == 0
    results = record["results"]
    assert 0 < results["direction_count"] <= results["rows"]
    assert 0.5 < results["accuracy"] <= 1
    assert 0 <= results["brier"] <= 1
    assert 0 <= results["range_coverage"] <= 1
    assert sum(row["count"] for row in results["calibration"]) > 0
    # 較正の誤差、基準比のブライア、自信の上位の割合ごとの正解率、分位点の損失を出す
    assert 0 <= results["calibration_error"] <= 0.5
    assert results["calibration_slope"] is not None
    assert results["brier_skill"] <= 1
    assert [row["share"] for row in results["selective_accuracy"]][0] == 1.0
    assert results["pinball"]["low"] >= 0 and results["pinball"]["high"] >= 0
    trades = results["trades"]
    assert trades["count"] > 0
    assert trades["trading_days"] > 0
    low, high = trades["daily_interval"]
    assert low <= high
    assert results["baseline"]["count"] > 0
    assert results["difference"] == pytest.approx(
        trades["total_pnl_rate"] - results["baseline"]["total_pnl_rate"]
    )

    models, meta = load_model(trained.models, record["version"])
    assert meta["symbol"] == "USD_JPY"
    assert meta["source"] == "fxcm"
    assert meta["holdout_start"] == HOLDOUT_MS
    assert meta["adopted"] is record["adopted"]
    assert meta["config"]["threshold"] == 0.55
    assert meta["scores"] == results
    assert meta["input"]["source"] == "gmo_fx"
    assert meta["input"]["spread_tables"] == {}
    assert models.direction.kind == "logistic"


def test_excluded_rows_no_change_and_source_difference(trained):
    record = trained.record
    series, features, labels = fx_features(trained.db)
    # 開発の期間の、予測の時刻の足の数
    ends = series.ts_ms + MINUTE_MS
    before = ends < HOLDOUT_MS - EMBARGO_MS
    prediction_times = int((before & (ends % (5 * MINUTE_MS) == 0)).sum())
    rows = features.ts_ms < HOLDOUT_MS - EMBARGO_MS
    excluded = record["excluded"]
    assert excluded["prediction_times"] == prediction_times
    assert excluded["feature_rows"] == rows.sum()
    assert excluded["no_features"] == prediction_times - rows.sum() > 0
    assert excluded["no_features_ratio"] == pytest.approx(
        excluded["no_features"] / prediction_times
    )
    assert excluded["invalid_labels"] == (~labels.valid[rows]).sum()
    assert excluded["invalid_labels_ratio"] == pytest.approx(
        excluded["invalid_labels"] / rows.sum()
    )
    no_change = record["results"]["no_change"]
    assert no_change["signals"] > 0
    assert no_change["ratio"] == pytest.approx(no_change["count"] / no_change["signals"])
    assert no_change["trades"] <= record["results"]["trades"]["count"]
    difference = record["source_difference"]
    developed = series.ts_ms < HOLDOUT_MS
    assert difference["overlap_minutes"] == developed.sum()
    assert difference["mean_abs_ratio"] == pytest.approx(
        np.mean(SOURCE_SHIFT / series.close[developed]), rel=1e-2
    )


def test_backtest_segment_signals_and_progress(fx_db, tmp_path, monkeypatch):
    db = fx_db
    # 2つ目の検証の期間に10分の欠けを作る。直前の行は特徴を作れるが、正解がない
    gap_ms = HOLDOUT_MS - DAY_MS // 2
    delete_rows(
        db,
        "bars",
        "source='fxcm' AND symbol='USD_JPY' AND start_ms>=? AND start_ms<?",
        (gap_ms, gap_ms + 10 * MINUTE_MS),
    )
    calls, messages = [], []
    real = evaluate.simulate

    # {
    #   "責務": {"spy": "呼び出しの内容を残して、元の関数を呼ぶ"},
    #   "処理": ["呼び出しを記録する", "元の関数を呼ぶ"],
    #   "引数": {
    #     "series": "テストで受け取る値",
    #     "signals": "テストで受け取る値",
    #     "kwargs": "テストで受け取る値"
    #   },
    #   "戻り値": {"result": "元の関数の戻り値"}
    # }
    def spy(series, signals, **kwargs):
        signals = list(signals)
        calls.append((series, signals, kwargs))
        return real(series, signals, **kwargs)

    monkeypatch.setattr(evaluate, "simulate", spy)
    with Store(db) as store:
        records = run_train(store, tmp_path / "models", progress=messages.append)
    record = records[0]
    assert record["status"] == "ok", record.get("reason")
    text = " ".join(messages)
    assert "読み込み" in text
    assert f"分割 1/{record['folds']}" in text
    assert f"分割 {record['folds']}/{record['folds']}" in text
    assert all(item["version"] in text for item in records)
    assert "秒" in text
    assert math.isfinite(record["elapsed_seconds"])
    # 方式ごとに、模型と多数決の模擬の売買を同じ区間で呼ぶ
    assert len(calls) == 2 * len(DECISIONS)
    assert all(call[0] is calls[0][0] for call in calls)
    assert all(calls[1][1] == call[1] for call in calls[1::2])
    (segment, model_signals, kwargs), (same, vote, vote_kwargs) = calls[:2]
    assert same is segment
    assert vote_kwargs["costs"] == kwargs["costs"]
    assert kwargs["costs"].fee_rate == 0.00002
    assert kwargs["costs"].slippage_spreads == 0.5
    assert kwargs["horizon_min"] == 15
    assert segment.ts_ms[-1] + MINUTE_MS <= HOLDOUT_MS
    periods = record["periods"]
    assert segment.ts_ms[0] + MINUTE_MS == periods["test_first_ms"]

    series, features, labels = fx_features(db)
    # 検証の2日の期間の、特徴がある全部の行。正解の有無では選ばない
    wanted = np.flatnonzero(
        (features.ts_ms >= HOLDOUT_MS - 2 * DAY_MS) & (features.ts_ms < HOLDOUT_MS - EMBARGO_MS)
    )
    assert periods["test_first_ms"] == features.ts_ms[wanted[0]]
    assert periods["test_last_ms"] == features.ts_ms[wanted[-1]]
    unlabelled = set(features.ts_ms[wanted][~labels.valid[wanted]].tolist())
    assert unlabelled
    results = record["results"]
    assert results["rows"] == len(wanted)
    assert results["labelled_rows"] == len(wanted) - len(unlabelled)
    votes = vote_signals(features)[wanted]
    expected = {
        (int(ts), int(side)) for ts, side in zip(features.ts_ms[wanted], votes, strict=True) if side
    }
    actual = {(int(segment.ts_ms[i]) + MINUTE_MS, side) for i, side in vote if side}
    assert actual == expected
    assert unlabelled & {ts for ts, _ in actual}
    model_times = [int(segment.ts_ms[i]) + MINUTE_MS for i, _ in model_signals]
    assert set(model_times) <= set(features.ts_ms[wanted].tolist())
    # 正解がない合図は、変化なしに入れずに別に数える
    no_change = results["no_change"]
    without = sum(ts in unlabelled for ts in model_times)
    assert without > 0
    assert no_change["unlabelled_signals"] == without
    assert no_change["signals"] == len(model_times) - without > 0
    assert 0 <= no_change["unlabelled_trades"] <= without
    assert math.isfinite(no_change["unlabelled_total_pnl_rate"])


def test_signals_do_not_use_later_prices(trained, tmp_path):
    db = tmp_path / "altered.sqlite3"
    make_fx_db(db, alter_from_ms=HOLDOUT_MS)
    with Store(db) as store:
        records = run_train(store, tmp_path / "altered_models")
    assert len(records) == len(trained.records)
    x = fx_features(db)[1].matrix
    for record, before in zip(records, trained.records, strict=True):
        assert record["status"] == "ok", record.get("reason")
        # 学習の取得元と入力の取得元の、最終確認の期間の価格を変えても、結果は同じ
        assert comparable(record) == comparable(before)
        assert record["results"]["daily"] == before["results"]["daily"]
        assert record["results"]["signals_beyond_cost"] == before["results"]["signals_beyond_cost"]
        original, original_meta = load_model(trained.models, before["version"])
        altered, altered_meta = load_model(tmp_path / "altered_models", record["version"])
        assert original_meta == altered_meta
        # 保存する合図も、最終確認の期間の価格で変わらない
        kept = load_signals(trained.models, before["version"])
        changed = load_signals(tmp_path / "altered_models", record["version"])
        for name, values in kept.items():
            assert np.array_equal(values, changed[name], equal_nan=True), name
        assert np.array_equal(original.change_calibrate, altered.change_calibrate)
        assert np.array_equal(original.median_calibrate, altered.median_calibrate)
        assert np.array_equal(
            original.direction.probability_up(x), altered.direction.probability_up(x)
        )
        pairs = zip(
            (*original.range.predict(x), *original.move.predict(x)),
            (*altered.range.predict(x), *altered.move.predict(x)),
            strict=True,
        )
        for first, second in pairs:
            assert np.array_equal(first, second)


def test_final_model_rows_end_before_boundary(fx_db, tmp_path, monkeypatch):
    db = fx_db
    direction_calls, range_calls = [], []
    real_direction, real_range = DirectionModel.fit, RangeModel.fit

    # {
    #   "責務": {"direction_fit": "学習と補正の特徴を残して、元の学習を呼ぶ"},
    #   "処理": ["特徴を写して残す", "元の学習を呼ぶ"],
    #   "引数": {
    #     "self": "差し替え先の対象",
    #     "x": "テストで受け取る値",
    #     "direction": "テストで受け取る値",
    #     "x_calibrate": "テストで受け取る値",
    #     "direction_calibrate": "テストで受け取る値"
    #   },
    #   "戻り値": []
    # }
    def direction_fit(self, x, direction, x_calibrate, direction_calibrate, *rest, **named):
        direction_calls.append((x.copy(), x_calibrate.copy()))
        real_direction(self, x, direction, x_calibrate, direction_calibrate, *rest, **named)

    # {
    #   "責務": {"range_fit": "学習の特徴を残して、元の学習を呼ぶ"},
    #   "処理": ["特徴を写して残す", "元の学習を呼ぶ"],
    #   "引数": {
    #     "self": "差し替え先の対象",
    #     "x": "テストで受け取る値",
    #     "change": "テストで受け取る値"
    #   },
    #   "戻り値": []
    # }
    def range_fit(self, x, change, *rest, **named):
        range_calls.append(x.copy())
        real_range(self, x, change, *rest, **named)

    monkeypatch.setattr(DirectionModel, "fit", direction_fit)
    monkeypatch.setattr(RangeModel, "fit", range_fit)
    with Store(db) as store:
        record = run_train(store, tmp_path / "models")[0]
    assert record["status"] == "ok", record.get("reason")

    _, features, labels = fx_features(db)
    time_of = {
        row.tobytes(): int(ts) for row, ts in zip(features.matrix, features.ts_ms, strict=True)
    }
    assert len(time_of) == len(features.ts_ms)

    # {
    #   "責務": {"times": "特徴の行を、予測の時刻にする"},
    #   "処理": ["行の内容から時刻を引く"],
    #   "引数": {"x": "テストで受け取る値"},
    #   "戻り値": {"result": "予測の時刻の配列"}
    # }
    def times(x):
        return np.array([time_of[row.tobytes()] for row in x])

    # 検証の分割と最終の模型の、どの学習と補正の行も境目の手前
    for x, x_calibrate in direction_calls:
        assert times(x).max() < HOLDOUT_MS - EMBARGO_MS
        assert times(x_calibrate).max() < HOLDOUT_MS - EMBARGO_MS

    end = HOLDOUT_MS - EMBARGO_MS
    calibrate_start = end - DAY_MS
    train_end = calibrate_start - EMBARGO_MS
    ts = features.ts_ms[labels.valid]
    expected_train = ts[(ts >= train_end - 2 * DAY_MS) & (ts < train_end)]
    expected_calibrate = ts[(ts >= calibrate_start) & (ts < end)]
    x, x_calibrate = direction_calls[-1]
    assert np.array_equal(times(x), expected_train)
    assert np.array_equal(times(x_calibrate), expected_calibrate)
    assert np.array_equal(times(range_calls[-1]), expected_train)
    bundle, meta = load_model(tmp_path / "models", record["version"])
    rows = np.searchsorted(features.ts_ms, expected_calibrate)
    assert np.array_equal(bundle.change_calibrate, labels.change[rows])
    assert np.array_equal(bundle.median_calibrate, bundle.range.predict(features.matrix[rows])[1])
    assert meta["train_period"]["start_ms"] == expected_train[0]
    assert meta["train_period"]["end_ms"] == expected_calibrate[-1]


# {
#   "責務": {"assert_one_failure": "失敗の試行が1件だけ記録されたことを確かめる"},
#   "処理": ["保存した試行を読んで調べる"],
#   "引数": {"store": "保存先", "text": "理由に含まれる文字"},
#   "戻り値": {"record": "保存した試行"}
# }
def assert_one_failure(store, text):
    saved = store.trials()
    assert len(saved) == 1
    assert saved[0]["kind"] == "train"
    assert saved[0]["status"] == "failed"
    assert text in saved[0]["reason"]
    return saved[0]


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"symbol": "GBP_JPY"}, "足がありません"),
        ({"horizon_min": 30}, "時間幅"),
        ({"source": "unknown"}, "足がありません"),
        ({"config": small_config(holdout_days=100)}, "NotEnoughHistory"),
        ({"config": small_config(delay_min=2)}, "遅れ"),
        ({"config": small_config(fee_rates={"fxcm": 0.00002})}, "手数料"),
    ],
)
def test_failed_train_records_one_trial(fx_db, tmp_path, changes, text):
    with Store(fx_db) as store:
        [record] = run_train(store, tmp_path / "new_models", methods=["logistic", "mlp"], **changes)
        assert record["status"] == "failed"
        saved = assert_one_failure(store, text)
    # 失敗した学習は、指定した手法の全部を1件に記録する
    assert saved["methods"] == ["logistic", "mlp"]
    assert "method" not in saved
    assert not (tmp_path / "new_models").exists()


def test_all_folds_skipped_is_one_failed_trial(tmp_path):
    db = tmp_path / "flat.sqlite3"
    make_fx_db(db, flat=True)
    with Store(db) as store:
        [record] = run_train(store, tmp_path / "models")
        saved = assert_one_failure(store, "分割")
    assert record["status"] == "failed"
    assert saved["folds"] >= 2
    assert saved["folds_skipped"] == saved["folds"]


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_failure_while_saving_records_one_trial(fx_db, tmp_path, monkeypatch, error):
    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "テストで受け取る値", "kwargs": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(evaluate, "save_model", fail)
    with Store(fx_db) as store:
        if isinstance(error, KeyboardInterrupt):
            # 中断は記録した後で、呼び出し元に伝える
            with pytest.raises(KeyboardInterrupt):
                run_train(store, tmp_path / "models")
        else:
            assert [item["status"] for item in run_train(store, tmp_path / "models")] == ["failed"]
        saved = assert_one_failure(store, type(error).__name__)
    # 失敗までに分かった内容も残る
    assert saved["periods"]["holdout_start_ms"] == HOLDOUT_MS
    assert saved["folds"] > 0
    assert saved["versions"] == []


# {
#   "責務": {
#     "test_crypto_trades_on_gmo_spreads_and_fee":
#       "暗号資産の費用がGMOコインのスプレッドと手数料になることを確かめる"
#   },
#   "処理": ["学習する", "模擬の売買の費用と版の入力と表を調べる"],
#   "引数": {"tmp_path": "テストの一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_crypto_trades_on_gmo_spreads_and_fee(tmp_path, monkeypatch):
    db = tmp_path / "crypto.sqlite3"
    make_crypto_db(db)
    costs, spreads = [], []
    real = evaluate.simulate

    # {
    #   "責務": {"spy": "呼び出しの内容を残して、元の関数を呼ぶ"},
    #   "処理": ["呼び出しを記録する", "元の関数を呼ぶ"],
    #   "引数": {
    #     "series": "テストで受け取る値",
    #     "signals": "テストで受け取る値",
    #     "kwargs": "テストで受け取る値"
    #   },
    #   "戻り値": {"result": "元の関数の戻り値"}
    # }
    def spy(series, signals, **kwargs):
        costs.append(kwargs["costs"])
        spreads.append(series.spread)
        return real(series, signals, **kwargs)

    monkeypatch.setattr(evaluate, "simulate", spy)
    with Store(db) as store:
        [record, *_] = run_train(
            store, tmp_path / "models", symbol="BTC", source="gmo_crypto", methods=["boosting"]
        )
    assert record["status"] == "ok", record.get("reason")
    assert record["input"] == {
        "source": "gmo_crypto",
        "symbol": "BTC",
        "others": {"ETH": "ETH"},
    }
    assert {item.fee_rate for item in costs} == {0.0005}
    # bitFlyerの0.04ではなく、gmo_cryptoの気配の表の0.02を、模型と多数決の両方に渡す
    assert len(spreads) == 2 * len(DECISIONS)
    for spread in spreads:
        np.testing.assert_allclose(spread, 0.02)
    # 学習の取得元と取引先が同じなので、費用の下限と取得元の差はない
    assert record["venue_cost_missing_hours"] is None
    assert record["source_difference"] is None
    assert record["spread_table_includes_holdout"] is False
    bundle, meta = load_model(tmp_path / "models", record["version"])
    assert bundle.direction.kind == "boosting"
    tables = meta["input"]["spread_tables"]
    assert set(tables) == {"BTC", "ETH"}
    assert tables["BTC"] == {str(hour): pytest.approx(0.02) for hour in range(24)}


# {
#   "責務": {
#     "test_histdata_is_not_a_training_source": "histdataの学習が失敗の試行になることを確かめる"
#   },
#   "処理": ["学習して、理由と、境目と版がないことを調べる"],
#   "引数": {"tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_histdata_is_not_a_training_source(tmp_path):
    with Store(tmp_path / "histdata.sqlite3") as store:
        store.upsert_bars(price_bars("histdata", "USD_JPY", mid_prices(1), {"bid": 0.0}))
        store.insert_quotes(hourly_quotes("gmo_fx", "USD_JPY", START_MS, "0.2"))
        [record] = run_train(store, tmp_path / "models", source="histdata")
        saved = assert_one_failure(store, "買値だけで、仮定のスプレッドの段差が正解に出るため")
        assert store.load_checkpoint(BOUNDARY_KEY) is None
    assert record["status"] == "failed"
    assert "histdata" in saved["reason"]
    assert not (tmp_path / "models").exists()


# {
#   "責務": {
#     "test_bid_only_source_uses_venue_quotes_before_the_boundary":
#       "買値だけの取得元が、取引先の境目より前の気配を使うことを確かめる"
#   },
#   "処理": ["気配がない場合の失敗を調べる", "境目の前後の気配を入れて学習する"],
#   "引数": {"tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_bid_only_source_uses_venue_quotes_before_the_boundary(tmp_path):
    db = tmp_path / "bid.sqlite3"
    with Store(db) as store:
        store.upsert_bars(price_bars("fxcm", "USD_JPY", mid_prices(1), {"bid": 0.0}))
        # 取引先の気配の記録がなければ、費用を推測せずに失敗する
        [record] = run_train(store, tmp_path / "models")
        assert record["status"] == "failed"
        assert "気配の記録がありません: gmo_fx USD_JPY" in record["reason"]
        store.insert_quotes(hourly_quotes("gmo_fx", "USD_JPY", START_MS, "0.02"))
        store.insert_quotes(hourly_quotes("gmo_fx", "USD_JPY", HOLDOUT_MS, "9"))
        record = run_train(store, tmp_path / "models")[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["spread_table_includes_holdout"] is False
    assert record["venue_cost_missing_hours"] == []
    assert record["source_difference"] == {"mean_abs_ratio": None, "overlap_minutes": 0}


# {
#   "責務": {"hourly_quotes": "指定の時刻から1時間ごとの24件の気配を作る"},
#   "処理": ["同じ買値と売値の差の気配を並べる"],
#   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "最初の時刻", "spread": "差"},
#   "戻り値": {"quotes": "気配の一覧"}
# }
def hourly_quotes(source, symbol, start_ms, spread):
    bid = Decimal(150)
    return [
        Quote(source, symbol, start_ms + hour * 3_600_000, bid, bid + Decimal(spread))
        for hour in range(24)
    ]


# {
#   "責務": {"spy_calls": "模擬の売買と正解の作成の呼び出しを残す"},
#   "処理": ["2つの関数を、内容を残して元の関数を呼ぶ関数に差し替える"],
#   "引数": {"monkeypatch": "差し替えの道具"},
#   "戻り値": ["模擬の売買の(足, 引数)の一覧", "正解を作った足の一覧"]
# }
def spy_calls(monkeypatch):
    simulated, labelled = [], []
    real_simulate, real_labels = evaluate.simulate, evaluate.make_labels

    # {
    #   "責務": {"simulate": "足と引数を残して、元の模擬の売買を呼ぶ"},
    #   "処理": ["記録して呼ぶ"],
    #   "引数": {"series": "足", "signals": "合図", "kwargs": "条件"},
    #   "戻り値": {"trades": "取引"}
    # }
    def simulate(series, signals, **kwargs):
        simulated.append((series, kwargs))
        return real_simulate(series, signals, **kwargs)

    # {
    #   "責務": {"labels": "足を残して、元の正解の作成を呼ぶ"},
    #   "処理": ["記録して呼ぶ"],
    #   "引数": {"series": "足", "args": "残りの引数", "kwargs": "名前付きの引数"},
    #   "戻り値": {"labels": "正解"}
    # }
    def labels(series, *args, **kwargs):
        labelled.append(series)
        return real_labels(series, *args, **kwargs)

    monkeypatch.setattr(evaluate, "simulate", simulate)
    monkeypatch.setattr(evaluate, "make_labels", labels)
    return simulated, labelled


# {
#   "責務": {"jst_hours": "時刻の日本時間の時を返す"},
#   "処理": ["時の単位にして時差を足し、24で割った余りにする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒の配列"},
#   "戻り値": {"hours": "0から23の時"}
# }
def jst_hours(ts_ms):
    return (ts_ms // 3_600_000 + 9) % 24


# {
#   "責務": {
#     "test_venue_spread_is_a_floor_only_for_costs":
#       "取引先のスプレッドが費用の下限になり、他の成績を変えないことを確かめる"
#   },
#   "処理": ["一部の時だけ大きい取引先の気配で学習する", "費用、正解、損切りの幅を調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先",
#     "trained_once": "テスト全体で共有する学習の結果",
#     "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_venue_spread_is_a_floor_only_for_costs(fx_db, trained_once, tmp_path, monkeypatch):
    # 取引先の費用は、境目より前の日本時間9時から20時の気配だけにする
    delete_rows(fx_db, "bars", "source='gmo_fx' AND symbol='USD_JPY'")
    simulated, labelled = spy_calls(monkeypatch)
    with Store(fx_db) as store:
        quotes = hourly_quotes("gmo_fx", "USD_JPY", START_MS, "0.5")[:12]
        store.insert_quotes(quotes + hourly_quotes("gmo_fx", "USD_JPY", HOLDOUT_MS, "9"))
        records = run_train(store, tmp_path / "models")
    record = records[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["venue_cost_missing_hours"] == [*range(9), 21, 22, 23]
    assert len(simulated) == 2 * len(DECISIONS)
    for segment, _ in simulated:
        held = (jst_hours(segment.ts_ms) >= 9) & (jst_hours(segment.ts_ms) <= 20)
        assert held.any() and not held.all()
        np.testing.assert_allclose(segment.spread[held], 0.5)
        np.testing.assert_allclose(segment.spread[~held], 0.02)
    # 正解、損切りの幅、予測の成績は、取引先の費用で変わらない
    np.testing.assert_allclose(labelled[0].spread, 0.02)
    segment, kwargs = simulated[0]
    series = fx_features(fx_db)[0]
    first = int(np.searchsorted(series.ts_ms, segment.ts_ms[0]))
    expected = stop_widths(series, 15, 2.0)[first : first + len(segment.ts_ms)]
    assert np.array_equal(kwargs["stop"], expected, equal_nan=True)
    # 保存する合図の費用は、成績と同じく取引先の下限を使ったスプレッドから求める
    signals = load_signals(tmp_path / "models", records[0]["version"])
    positions = np.searchsorted(series.ts_ms, signals["ts_ms"] - MINUTE_MS)
    hours = jst_hours(series.ts_ms[positions])
    spread = np.where((hours >= 9) & (hours <= 20), 0.5, 0.02)
    np.testing.assert_allclose(signals["cost"], spread * 2 + 0.00004 * series.close[positions])
    for record, trained_record in zip(records, trained_once.records, strict=True):
        results, before = record["results"], trained_record["results"]
        for name in ("rows", "labelled_rows", "accuracy", "brier", "calibration", "range_coverage"):
            assert results[name] == before[name]
        # 費用が大きい時は建てにくくなる。多数決は同じ合図で費用だけが増える
        assert results["signals_beyond_cost"] < before["signals_beyond_cost"]
        assert results["mean_cost_rate"] > before["mean_cost_rate"]
        assert results["baseline"]["total_pnl_rate"] < before["baseline"]["total_pnl_rate"]


# {
#   "責務": {
#     "test_smaller_venue_spread_keeps_training_spread":
#       "取引先のスプレッドが小さい場合は学習の値のままであることを確かめる"
#   },
#   "処理": ["小さい気配で学習して、費用のスプレッドを調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先",
#     "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_smaller_venue_spread_keeps_training_spread(fx_db, tmp_path, monkeypatch):
    delete_rows(fx_db, "bars", "source='gmo_fx' AND symbol='USD_JPY'")
    simulated, _ = spy_calls(monkeypatch)
    with Store(fx_db) as store:
        store.insert_quotes(hourly_quotes("gmo_fx", "USD_JPY", START_MS, "0.001"))
        record = run_train(store, tmp_path / "models")[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["venue_cost_missing_hours"] == []
    for segment, _ in simulated:
        np.testing.assert_allclose(segment.spread, 0.02)


# {
#   "責務": {
#     "test_venue_prices_only_after_the_boundary_are_not_used":
#       "境目より後の取引先の価格を費用に使わないことを確かめる"
#   },
#   "処理": ["取引先の価格を境目以後だけにして学習し、欠けた時の記録を調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先",
#     "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_venue_prices_only_after_the_boundary_are_not_used(fx_db, tmp_path, monkeypatch):
    delete_rows(
        fx_db,
        "bars",
        "source='gmo_fx' AND symbol='USD_JPY' AND start_ms<?",
        (HOLDOUT_MS,),
    )
    simulated, _ = spy_calls(monkeypatch)
    with Store(fx_db) as store:
        store.insert_quotes(hourly_quotes("gmo_fx", "USD_JPY", HOLDOUT_MS, "9"))
        record = run_train(store, tmp_path / "models")[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["venue_cost_missing_hours"] == list(range(24))
    for segment, _ in simulated:
        np.testing.assert_allclose(segment.spread, 0.02)


# {
#   "責務": {
#     "test_same_source_and_venue_needs_no_cost_floor":
#       "取得元と取引先が同じ場合は費用を置き換えないことを確かめる"
#   },
#   "処理": ["gmo_fxで学習して記録を調べる"],
#   "引数": {"fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_same_source_and_venue_needs_no_cost_floor(fx_db, tmp_path):
    with Store(fx_db) as store:
        record = run_train(store, tmp_path / "models", source="gmo_fx")[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["venue_cost_missing_hours"] is None
    assert record["spread_table_includes_holdout"] is None


# {
#   "責務": {
#     "test_training_spread_table_prefers_quotes_before_boundary":
#       "学習の仮定の表が、できる限り境目より前の気配で作られることを確かめる"
#   },
#   "処理": ["境目の前の気配を必要に応じて消す", "学習して、記録と正解の作成の足を調べる"],
#   "引数": {
#     "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具",
#     "moved": "境目より前の気配を消す銘柄",
#     "included": "最終確認の期間の気配を含み得る場合はTrue"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("moved", "included"),
    [
        # 境目より前の24時間がそろうので、後の気配は使わない
        ((), False),
        # 1銘柄の1時間が境目より前にないので、全部の気配で表を作る
        (("BTC",), True),
        # 他の銘柄だけでも、記録する
        (("ETH",), True),
    ],
)
def test_training_spread_table_prefers_quotes_before_boundary(
    tmp_path, monkeypatch, moved, included
):
    db = tmp_path / "crypto.sqlite3"
    make_crypto_db(db)
    for symbol in moved:
        delete_rows(
            db, "quotes", "source='gmo_crypto' AND symbol=? AND ts_ms=?", (symbol, START_MS)
        )
    _, labelled = spy_calls(monkeypatch)
    with Store(db) as store:
        for symbol in ("BTC", "ETH"):
            # 境目ちょうど以後の気配は、違う値
            store.insert_quotes(hourly_quotes("gmo_crypto", symbol, HOLDOUT_MS, "0.03"))
        record = run_train(store, tmp_path / "models", symbol="BTC", source="gmo_crypto")[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["spread_table_includes_holdout"] is included
    # 対象の銘柄の表は、自分の時が欠けた場合だけ、後の気配の値になる
    assert bool(np.all(labelled[0].spread == 0.02)) is ("BTC" not in moved)


# {
#   "責務": {"train_crypto": "合成の暗号資産の価格で、gmo_cryptoのBTCを学習する"},
#   "処理": ["学習する"],
#   "引数": {"db": "保存先のファイル", "root": "模型の保存先"},
#   "戻り値": {"record": "最初の方式の試行の内容"}
# }
def train_crypto(db, root):
    with Store(db) as store:
        return run_train(store, root, symbol="BTC", source="gmo_crypto")[0]


def test_crypto_training_needs_no_bitflyer_records(tmp_path):
    db = tmp_path / "crypto.sqlite3"
    make_crypto_db(db)
    delete_rows(db, "bars", "source='bitflyer'")
    delete_rows(db, "quotes", "source='bitflyer'")
    record = train_crypto(db, tmp_path / "models")
    assert record["status"] == "ok", record.get("reason")
    _, meta = load_model(tmp_path / "models", record["version"])
    assert meta["input"]["source"] == "gmo_crypto"
    assert set(meta["input"]["spread_tables"]) == {"BTC", "ETH"}
    assert record["input_missing_spread_hours"] == {"BTC": [], "ETH": []}


def test_missing_input_quote_hours_are_recorded(fx_db, tmp_path):
    with Store(fx_db) as store:
        # 日本時間9時の気配がない対象の銘柄と、気配がない他の銘柄
        store.insert_quotes(hourly_quotes("gmo_fx", "USD_JPY", START_MS, "0.02")[1:])
        record = run_train(store, tmp_path / "models")[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["input_missing_spread_hours"] == {"USD_JPY": [9], "EUR_JPY": list(range(24))}
    _, meta = load_model(tmp_path / "models", record["version"])
    tables = meta["input"]["spread_tables"]
    assert set(tables) == {"USD_JPY"}
    assert len(tables["USD_JPY"]) == 23


def test_predict_prefers_fresh_quotes_over_stale_trades(tmp_path):
    db, models = tmp_path / "crypto.sqlite3", tmp_path / "models"
    make_crypto_db(db)
    record = train_crypto(db, models)
    assert record["status"] == "ok", record.get("reason")
    with Store(db) as store:
        shifts = {"bid": -0.05, "ask": 0.05}
        store.upsert_bars(price_bars("gmo_crypto", "ETH", mid_prices(4), shifts))
    # 約定の足は1日前で止まり、気配の足は現在まである
    delete_rows(
        db,
        "bars",
        "source='gmo_crypto' AND price_type='trade' AND start_ms>=?",
        (END_MS - DAY_MS,),
    )
    with Store(db) as store:
        prediction = predict_latest(store, models, record["version"], END_MS)
        series = load_series(store, "gmo_crypto", "BTC", 0, END_MS, prefer_quotes=True)
        other = load_series(store, "gmo_crypto", "ETH", 0, END_MS, prefer_quotes=True)
    assert prediction is not None
    assert prediction.ts_ms == END_MS
    # 特徴のスプレッドは、保存した表ではなく気配の足の差
    features = build_features(series, step_min=5, others={"ETH": other})
    bundle, _ = load_model(models, record["version"])
    x = features.matrix[features.ts_ms == END_MS]
    assert prediction.expected == pytest.approx(float(bundle.range.predict(x)[1][0]))
    up = float(bundle.direction.probability_up(x)[0])
    assert prediction.confidence == pytest.approx(max(up, 1 - up))


BOUNDARY_KEY = "holdout_start:USD_JPY:15"


# {
#   "責務": {
#     "test_old_data_does_not_create_the_boundary": "古いデータの学習が境目を作らないことを確かめる"
#   },
#   "処理": ["15日後の時刻で学習して、失敗の理由と境目がないことを調べる"],
#   "引数": {"fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_old_data_does_not_create_the_boundary(fx_db, tmp_path):
    with Store(fx_db) as store:
        [record] = run_train(store, tmp_path / "models", now_ms=END_MS + 15 * DAY_MS)
        assert_one_failure(store, "gmo_fx")
        assert store.load_checkpoint(BOUNDARY_KEY) is None
    assert record["status"] == "failed"
    assert "holdout_boundary" not in record
    assert not (tmp_path / "models").exists()


# {
#   "責務": {
#     "test_boundary_creation_is_recorded_and_old_data_uses_it":
#       "境目の作成が記録され、古いデータは保存した境目を使うことを確かめる"
#   },
#   "処理": ["新しいデータで学習し、次に古いデータとして学習して比べる"],
#   "引数": {"fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_boundary_creation_is_recorded_and_old_data_uses_it(fx_db, tmp_path):
    with Store(fx_db) as store:
        first = run_train(store, tmp_path / "models")[0]
        second = run_train(store, tmp_path / "models", now_ms=END_MS + 15 * DAY_MS)[0]
    assert first["holdout_boundary"] == {"previous_ms": None, "start_ms": HOLDOUT_MS}
    assert second["status"] == "ok", second.get("reason")
    assert second["periods"]["holdout_start_ms"] == HOLDOUT_MS
    # 動かしていない場合は、項目を増やさない
    assert "holdout_boundary" not in second


# {
#   "責務": {
#     "test_only_new_data_moves_an_old_boundary":
#       "新しいデータだけが古い境目を進め、記録することを確かめる"
#   },
#   "処理": ["古い境目を保存する", "古いデータと新しいデータで順に学習する"],
#   "引数": {"fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_only_new_data_moves_an_old_boundary(fx_db, tmp_path):
    old = HOLDOUT_MS - 31 * DAY_MS
    with Store(fx_db) as store:
        store.save_checkpoint(BOUNDARY_KEY, {"start_ms": old})
        [stale] = run_train(store, tmp_path / "models", now_ms=END_MS + 15 * DAY_MS)
        # 古いデータは境目を動かさないので、開発の期間が足りずに失敗する
        assert stale["status"] == "failed"
        assert "特徴を作れる" in stale["reason"]
        assert "holdout_boundary" not in stale
        assert store.load_checkpoint(BOUNDARY_KEY) == {"start_ms": old}
        fresh = run_train(store, tmp_path / "models")[0]
        assert store.load_checkpoint(BOUNDARY_KEY) == {"start_ms": HOLDOUT_MS}
    assert fresh["status"] == "ok", fresh.get("reason")
    assert fresh["holdout_boundary"] == {"previous_ms": old, "start_ms": HOLDOUT_MS}
    assert fresh["periods"]["holdout_start_ms"] == HOLDOUT_MS


# {
#   "責務": {
#     "test_unsaved_training_record_is_kept":
#       "保存できない学習の試行の内容が例外に残ることを確かめる"
#   },
#   "処理": ["記録を失敗させて学習し、例外の内容を調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先",
#     "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具",
#     "symbol": "銘柄",
#     "status": "記録の状態"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(("symbol", "status"), [("USD_JPY", "ok"), ("GBP_JPY", "failed")])
def test_unsaved_training_record_is_kept(fx_db, tmp_path, monkeypatch, symbol, status):
    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"self": "差し替え先の対象", "record": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(self, record):
        raise OSError("database is locked")

    monkeypatch.setattr(Store, "save_trial", fail)
    with Store(fx_db) as store, pytest.raises(ResultNotSaved, match="database is locked") as got:
        run_train(store, tmp_path / "models", symbol=symbol)
    records = got.value.records
    assert len(records) == (len(DECISIONS) if status == "ok" else 1)
    for record in records:
        assert record["kind"] == "train"
        assert record["status"] == status
        assert record["elapsed_seconds"] >= 0
    if status == "ok":
        for record in records:
            assert (tmp_path / "models" / record["version"] / "meta.json").is_file()
            assert record["version"] in str(got.value)
        assert records[0]["results"]["trades"]["count"] > 0
    else:
        assert "足がありません" in records[0]["reason"]


# {
#   "責務": {
#     "check_decision_results": "成績の日ごとの値、採用の基準、費用の項目が成り立つことを確かめる"
#   },
#   "処理": [
#     "市場が開いた日が、検証の行の取引日であることを調べる",
#     "採用が基準の結果と同じことを調べる",
#     "費用の割合が、スプレッドと手数料から求めた値に近いことを調べる"
#   ],
#   "引数": {"record": "学習の試行の内容"},
#   "戻り値": []
# }
def check_decision_results(record):
    results = record["results"]
    periods = record["periods"]
    daily = results["daily"]
    # 検証の行の取引日。日本時間7時(UTCの22時)で区切る
    first_day = (periods["test_first_ms"] + 2 * 3_600_000) // DAY_MS
    last_day = (periods["test_last_ms"] + 2 * 3_600_000) // DAY_MS
    days = [day for day, _ in daily["daily"]]
    assert days[0] >= first_day
    assert days[-1] <= last_day + 1
    assert daily["days"] == len(days) >= 2
    assert daily["thin_days"] >= 0
    assert daily["total"] == pytest.approx(results["trades"]["total_pnl_rate"])
    assert sum(value for _, value in daily["daily"]) == pytest.approx(daily["total"])
    criteria = results["criteria"]
    assert set(criteria) == {
        "interval_low_positive",
        "win_days",
        # 取引した日の割合の下限(2026-12-01に追加。勝ちの日は取引した日で数える)
        "traded_days",
        "beats_baseline",
        "interval_low_corrected",
        "beats_random",
        "positive_segments",
        "segment_loss",
        "no_concentration",
        "adopted",
    }
    assert results["guard"]["trial_count"] >= 1
    assert record["adopted"] is criteria["adopted"]
    assert criteria["beats_baseline"] is (
        results["trades"]["total_pnl_rate"] > results["baseline"]["total_pnl_rate"]
    )
    assert criteria["win_days"] is (daily["win_day_ratio"] >= 0.8)
    assert results["trades"]["count"] <= results["signals_beyond_cost"] <= results["rows"]
    # 費用 = スプレッド0.02 × (1 + 2 × 0.5) + 2 × 0.00002 × 価格(約150)
    assert results["mean_cost_rate"] == pytest.approx((0.04 + 0.00004 * 150) / 150, rel=0.02)


# {
#   "責務": {
#     "test_trials_per_method_and_decision": "手法と方式の組ごとに版と試行を残すことを確かめる"
#   },
#   "処理": ["2手法で学習する", "版と試行の数と、各版を読み込めることを調べる"],
#   "引数": {"fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_trials_per_method_and_decision(fx_db, tmp_path):
    with Store(fx_db) as store:
        records = run_train(store, tmp_path / "models", methods=["logistic", "boosting"])
        saved = store.trials()
    assert len(records) == len(saved) == 6
    assert [comparable(item) for item in saved] == [comparable(item) for item in records]
    assert [(item["method"], item["decision"]) for item in records] == [
        (method, decision) for method in ("logistic", "boosting") for decision in DECISIONS
    ]
    assert len(list((tmp_path / "models").iterdir())) == 6
    for record in records:
        assert record["status"] == "ok", record.get("reason")
        check_decision_results(record)
        bundle, meta = load_model(tmp_path / "models", record["version"])
        assert (meta["method"], meta["decision"]) == (record["method"], record["decision"])
        assert bundle.direction.kind == bundle.move.kind == record["method"]
    # 値幅の模型は全部の手法で共有するので、値幅に入った割合は同じ
    assert len({item["results"]["range_coverage"] for item in records}) == 1


# {
#   "責務": {
#     "test_ensemble_trains_all_members_once":
#       "平均の組み合わせが5手法を1回ずつ学習することを確かめる"
#   },
#   "処理": ["向きと大きさの学習を数えて、ensembleだけで学習する"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_ensemble_trains_all_members_once(fx_db, tmp_path, monkeypatch):
    direction_kinds, move_kinds, range_calls = [], [], []
    real_direction, real_move, real_range = DirectionModel.fit, MoveModel.fit, RangeModel.fit

    # {
    #   "責務": {"direction_fit": "種類を残して、元の学習を呼ぶ"},
    #   "処理": ["種類を残す", "元の学習を呼ぶ"],
    #   "引数": {"self": "模型", "args": "学習の引数"},
    #   "戻り値": []
    # }
    def direction_fit(self, *args, **named):
        direction_kinds.append(self.kind)
        real_direction(self, *args, **named)

    # {
    #   "責務": {"move_fit": "種類を残して、元の学習を呼ぶ"},
    #   "処理": ["種類を残す", "元の学習を呼ぶ"],
    #   "引数": {"self": "模型", "args": "学習の引数"},
    #   "戻り値": []
    # }
    def move_fit(self, *args, **named):
        move_kinds.append(self.kind)
        real_move(self, *args, **named)

    # {
    #   "責務": {"range_fit": "呼び出しを数えて、元の学習を呼ぶ"},
    #   "処理": ["数える", "元の学習を呼ぶ"],
    #   "引数": {"self": "模型", "args": "学習の引数"},
    #   "戻り値": []
    # }
    def range_fit(self, *args, **named):
        range_calls.append(1)
        real_range(self, *args, **named)

    monkeypatch.setattr(DirectionModel, "fit", direction_fit)
    monkeypatch.setattr(MoveModel, "fit", move_fit)
    monkeypatch.setattr(RangeModel, "fit", range_fit)
    with Store(fx_db) as store:
        records = run_train(store, tmp_path / "models", methods=["ensemble"])
    assert [item["decision"] for item in records] == list(DECISIONS)
    record = records[0]
    assert record["status"] == "ok", record.get("reason")
    assert record["folds_skipped"] == 0
    fits = record["folds"] + 1
    assert len(direction_kinds) == len(move_kinds) == len(BASE_METHODS) * fits
    assert sorted(set(direction_kinds)) == sorted(BASE_METHODS)
    assert all(direction_kinds.count(kind) == fits for kind in BASE_METHODS)
    # 値幅の模型は、分割ごとと最終の1回ずつ
    assert len(range_calls) == fits
    bundle, meta = load_model(tmp_path / "models", record["version"])
    assert meta["method"] == "ensemble"
    assert isinstance(bundle.direction, EnsembleDirection)
    assert [member.kind for member in bundle.direction.members] == list(BASE_METHODS)
    assert [member.kind for member in bundle.move.members] == list(BASE_METHODS)


# {
#   "責務": {
#     "test_signals_before_a_change_are_kept":
#       "検証の期間の途中より後の足を変えても、それより前の合図が変わらないことを確かめる"
#   },
#   "処理": [
#     "学習の取得元の対象の足を、最後の検証の期間の途中から書き換える",
#     "書き換えの前と後で学習し、書き換えより前の予測の時刻の合図を比べる"
#   ],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_signals_before_a_change_are_kept(fx_db, tmp_path, monkeypatch):
    change_ms = HOLDOUT_MS - DAY_MS // 2
    signals = []
    real = evaluate.simulate

    # {
    #   "責務": {"spy": "合図の予測の時刻と向きを残して、元の関数を呼ぶ"},
    #   "処理": ["合図を時刻にして残す", "元の関数を呼ぶ"],
    #   "引数": {"series": "足", "signals": "合図", "kwargs": "条件"},
    #   "戻り値": {"trades": "取引"}
    # }
    def spy(series, signals_in, **kwargs):
        signals_in = list(signals_in)
        signals.append([(int(series.ts_ms[i]) + MINUTE_MS, side) for i, side in signals_in if side])
        return real(series, signals_in, **kwargs)

    monkeypatch.setattr(evaluate, "simulate", spy)
    with Store(fx_db) as store:
        before = run_train(store, tmp_path / "before")
        shifts = {"bid": -FX_SPREAD / 2, "ask": FX_SPREAD / 2}
        store.upsert_bars(price_bars("fxcm", "USD_JPY", mid_prices(1), shifts, change_ms))
        after = run_train(store, tmp_path / "after")
    assert all(item["status"] == "ok" for item in before + after)
    first, second = signals[: len(signals) // 2], signals[len(signals) // 2 :]
    # 模型と多数決の合図が交互に並ぶ。模型の合図は方式の数だけある
    assert len(first) == len(second) == 2 * len(DECISIONS)
    for old, new in zip(first, second, strict=True):
        kept = [item for item in old if item[0] <= change_ms]
        assert kept
        assert [item for item in new if item[0] <= change_ms] == kept
    assert first != second


# {
#   "責務": {"test_wide_spread_blocks_entries": "費用が値動きより大きいと建てないことを確かめる"},
#   "処理": ["買値と売値の差を値動きより大きくした足で学習し、取引と採用を調べる"],
#   "引数": {"tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_wide_spread_blocks_entries(tmp_path):
    db = tmp_path / "wide.sqlite3"
    make_fx_db(db, spread=2.0)
    with Store(db) as store:
        records = run_train(store, tmp_path / "models")
    assert len(records) == len(DECISIONS)
    for record in records:
        assert record["status"] == "ok", record.get("reason")
        results = record["results"]
        assert results["signals_beyond_cost"] == 0
        assert results["trades"]["count"] == 0
        assert results["daily"]["days"] >= 2
        assert results["daily"]["win_day_ratio"] == 0
        assert results["criteria"]["adopted"] is False
        assert record["adopted"] is False
        # 多数決は費用を見ずに建てるので、取引がある
        assert results["baseline"]["count"] > 0


# {
#   "責務": {
#     "test_direction_training_includes_small_moves":
#       "向きの学習がスプレッド以下の0でない変化を含むことを確かめる"
#   },
#   "処理": ["向きと大きさの学習の引数を残して学習し、向きが変化の符号であることを調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_direction_training_includes_small_moves(fx_db, tmp_path, monkeypatch):
    directions, changes = [], []
    real_direction, real_move = DirectionModel.fit, MoveModel.fit

    # {
    #   "責務": {"direction_fit": "学習と補正の向きを残して、元の学習を呼ぶ"},
    #   "処理": ["向きを残す", "元の学習を呼ぶ"],
    #   "引数": {
    #     "self": "模型", "x": "学習の特徴", "direction": "学習の向き",
    #     "x_calibrate": "補正の特徴", "direction_calibrate": "補正の向き"
    #   },
    #   "戻り値": []
    # }
    def direction_fit(self, x, direction, x_calibrate, direction_calibrate, *rest, **named):
        directions.append((direction.copy(), direction_calibrate.copy()))
        real_direction(self, x, direction, x_calibrate, direction_calibrate, *rest, **named)

    # {
    #   "責務": {"move_fit": "学習の変化を残して、元の学習を呼ぶ"},
    #   "処理": ["変化を残す", "元の学習を呼ぶ"],
    #   "引数": {"self": "模型", "x": "学習の特徴", "change": "学習の変化"},
    #   "戻り値": []
    # }
    def move_fit(self, x, change, *rest, **named):
        changes.append(change.copy())
        real_move(self, x, change, *rest, **named)

    monkeypatch.setattr(DirectionModel, "fit", direction_fit)
    monkeypatch.setattr(MoveModel, "fit", move_fit)
    with Store(fx_db) as store:
        [record, *_] = run_train(store, tmp_path / "models")
    assert record["status"] == "ok", record.get("reason")
    assert len(directions) == len(changes) == record["folds"] + 1
    for (direction, direction_calibrate), change in zip(directions, changes, strict=True):
        assert np.isfinite(change).all()
        assert np.array_equal(direction, np.sign(change))
        assert set(np.unique(direction_calibrate).tolist()) <= {-1.0, 0.0, 1.0}
        # スプレッド以下の小さな変化も、0でない向きとして学習する
        assert ((np.abs(change) <= FX_SPREAD) & (direction != 0)).any()


# {
#   "責務": {
#     "test_skipped_fold_is_skipped_for_all_methods":
#       "1つの手法が学習できない分割を、全部の手法で飛ばすことを確かめる"
#   },
#   "処理": ["最初の分割でboostingの学習を失敗させる", "全部の組の行と飛ばした数を調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "trained_once": "飛ばさない学習の結果",
#     "tmp_path": "テストの一時フォルダ", "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_skipped_fold_is_skipped_for_all_methods(fx_db, trained_once, tmp_path, monkeypatch):
    real = DirectionModel.fit
    failed = []

    # {
    #   "責務": {"fit": "最初のboostingの学習だけを失敗させる"},
    #   "処理": ["最初のboostingなら例外を出す", "他は元の学習を呼ぶ"],
    #   "引数": {"self": "模型", "args": "学習の引数"},
    #   "戻り値": [],
    #   "エラー": {"NotEnoughData": "最初のboostingの学習"}
    # }
    def fit(self, *args, **named):
        if self.kind == "boosting" and not failed:
            failed.append(1)
            raise NotEnoughData("テストで失敗させた分割")
        real(self, *args, **named)

    monkeypatch.setattr(DirectionModel, "fit", fit)
    messages = []
    with Store(fx_db) as store:
        records = run_train(
            store,
            tmp_path / "models",
            methods=["logistic", "boosting"],
            progress=messages.append,
        )
    assert len(records) == 6
    assert all(item["status"] == "ok" for item in records)
    assert {item["folds_skipped"] for item in records} == {1}
    assert any("飛ばしました" in message for message in messages)
    # 全部の組が、同じ行で比べられる
    assert len({item["results"]["rows"] for item in records}) == 1
    assert len({item["periods"]["test_first_ms"] for item in records}) == 1
    assert records[0]["results"]["rows"] < trained_once.record["results"]["rows"]


# {
#   "責務": {"test_unsaved_records_are_kept": "保存できなかった試行を全部例外に残すことを確かめる"},
#   "処理": ["2件目からの記録を失敗させて学習し、例外と保存した試行を調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_unsaved_records_are_kept(fx_db, tmp_path, monkeypatch):
    real = Store.save_trial

    # {
    #   "責務": {"save": "1件目だけを記録し、2件目から失敗する"},
    #   "処理": ["記録が0件なら元の記録を呼ぶ", "それ以外は例外を出す"],
    #   "引数": {"self": "保存先", "record": "試行の内容"},
    #   "戻り値": {"id": "試行の番号"},
    #   "エラー": {"OSError": "2件目から"}
    # }
    def save(self, record):
        if self.trials():
            raise OSError("database is locked")
        return real(self, record)

    monkeypatch.setattr(Store, "save_trial", save)
    with Store(fx_db) as store, pytest.raises(ResultNotSaved, match="database is locked") as got:
        run_train(store, tmp_path / "models")
    with Store(fx_db) as store:
        saved = store.trials()
    unsaved = got.value.records
    assert [item["decision"] for item in saved] == ["direction_size"]
    assert [item["decision"] for item in unsaved] == ["change", "agree"]
    for record in unsaved:
        assert record["status"] == "ok"
        assert record["version"] in str(got.value)
        assert (tmp_path / "models" / record["version"] / "meta.json").is_file()


# {
#   "責務": {"rows_in_day": "指定の取引日の中の、予測の時刻の並びを作る"},
#   "処理": ["取引日の始まり(前の日のUTC22時)から、間隔ごとの時刻を並べる"],
#   "引数": {"day": "取引日の番号", "count": "行の数", "step_min": "予測の間隔(分)"},
#   "戻り値": {"ts_ms": "予測の時刻の配列"}
# }
def rows_in_day(day, count, step_min):
    start = day * DAY_MS - 2 * 3_600_000
    return start + np.arange(count, dtype=np.int64) * step_min * MINUTE_MS


@pytest.mark.parametrize(("step_min", "needed"), [(5, 72), (15, 24), (7, 52)])
def test_thin_days_are_not_open_days(step_min, needed):
    assert evaluate._OPEN_DAY_MIN == 360
    ts = np.concatenate(
        [
            rows_in_day(100, needed, step_min),
            rows_in_day(101, needed - 1, step_min),
            rows_in_day(102, 1, step_min),
            rows_in_day(103, 2, step_min),
        ]
    )
    # 決済日が取引日102の取引と、評価の行がない取引日104の取引
    trades = [
        Trade(0, int(rows_in_day(day, 1, step_min)[0]), 1, 1.0, 1.0, pnl, "time")
        for day, pnl in ((102, 0.01), (104, -0.02))
    ]
    daily = evaluate._daily_results(trades, ts, step_min)
    assert daily["daily"] == [[100, 0.0], [102, 0.01], [104, -0.02]]
    assert daily["days"] == 3
    assert daily["win_day_ratio"] == pytest.approx(1 / 3)
    # 決済日として数えた日は、数えなかった日に含めない
    assert daily["thin_days"] == 2


def test_open_day_minutes_can_be_replaced(monkeypatch):
    monkeypatch.setattr(evaluate, "_OPEN_DAY_MIN", 5)
    daily = evaluate._daily_results([], rows_in_day(100, 1, 5), 5)
    assert (daily["days"], daily["thin_days"]) == (1, 0)
    monkeypatch.setattr(evaluate, "_OPEN_DAY_MIN", 10)
    daily = evaluate._daily_results([], rows_in_day(100, 1, 5), 5)
    assert (daily["days"], daily["thin_days"], daily["win_day_ratio"]) == (0, 1, None)


# {
#   "責務": {
#     "test_training_and_final_check_use_the_same_open_days":
#       "学習の検証と最終確認が、同じ定義で開いた日を数えることを確かめる"
#   },
#   "処理": [
#     "どの取引日も足りない大きさに定数を置き換え、取引をなくして、学習と最終確認をする",
#     "開いた日がなく、行がある取引日を数えなかった日にすることを調べる"
#   ],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_training_and_final_check_use_the_same_open_days(fx_db, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "_OPEN_DAY_MIN", 2 * 1440)
    monkeypatch.setattr(evaluate, "simulate", lambda *args, **kwargs: [])
    with Store(fx_db) as store:
        record = run_train(store, tmp_path / "models")[0]
        checked = final_check(
            store, tmp_path / "models", record["version"], now_ms=END_MS, fx_holidays=()
        )
    for result in (record, checked):
        assert result["status"] == "ok", result.get("reason")
        daily = result["results"]["daily"]
        assert daily["thin_days"] >= 2
        assert (daily["days"], daily["daily"], daily["win_day_ratio"]) == (0, [], None)


# {
#   "責務": {
#     "test_signals_are_saved_per_version":
#       "手法と方式の組ごとの版に、模擬の売買に使った向きが保存されることを確かめる"
#   },
#   "処理": [
#     "模擬の売買の合図を残して、2手法で学習する",
#     "版ごとの保存した向きを、その組の模型の合図と比べる",
#     "向きが、期待値の大きさが費用を超える行の符号と同じことを調べる"
#   ],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_signals_are_saved_per_version(fx_db, tmp_path, monkeypatch):
    calls = []
    real = evaluate.simulate

    # {
    #   "責務": {"spy": "合図の予測の時刻と向きを残して、元の関数を呼ぶ"},
    #   "処理": ["向きがある合図を時刻にして残す", "元の関数を呼ぶ"],
    #   "引数": {"series": "足", "signals": "合図", "kwargs": "条件"},
    #   "戻り値": {"trades": "取引"}
    # }
    def spy(series, signals, **kwargs):
        signals = list(signals)
        calls.append([(int(series.ts_ms[i]) + MINUTE_MS, side) for i, side in signals if side])
        return real(series, signals, **kwargs)

    monkeypatch.setattr(evaluate, "simulate", spy)
    root = tmp_path / "models"
    with Store(fx_db) as store:
        records = run_train(store, root, methods=["logistic", "boosting"])
    assert [item["status"] for item in records] == ["ok"] * 6, records[0].get("reason")
    # 組ごとに、模型の合図と多数決の合図の順に呼ばれる
    assert len(calls) == 2 * len(records)
    saved = []
    for record, expected in zip(records, calls[::2], strict=True):
        arrays = load_signals(root, record["version"])
        assert set(arrays) == set("ts_ms direction ev cost stop_width atr hour vote weight".split())
        assert {len(values) for values in arrays.values()} == {record["results"]["rows"]}
        direction, ev, cost = arrays["direction"], arrays["ev"], arrays["cost"]
        assert direction.dtype == np.int8
        assert set(direction.tolist()) <= {-1, 0, 1}
        entered = direction != 0
        assert expected
        times = zip(arrays["ts_ms"][entered].tolist(), direction[entered].tolist(), strict=True)
        assert list(times) == expected
        assert int(entered.sum()) == record["results"]["signals_beyond_cost"]
        # 多数決の向きは、多数決の模擬の売買に渡した合図と同じ
        vote = arrays["vote"]
        assert vote.dtype == np.int8
        assert set(vote.tolist()) <= {-1, 0, 1}
        voted = vote != 0
        times = zip(arrays["ts_ms"][voted].tolist(), vote[voted].tolist(), strict=True)
        assert list(times) == calls[2 * len(saved) + 1]
        assert np.array_equal(direction, np.where(np.abs(ev) > cost, np.sign(ev), 0))
        _, meta = load_model(root, record["version"])
        assert meta["signals"] is True
        periods = record["periods"]
        assert meta["test_period"] == {
            "start_ms": periods["test_first_ms"],
            "end_ms": periods["test_last_ms"],
        }
        saved.append(arrays)
    # 手法と方式ごとに、違う期待値を保存する。市場の値は全部の版で同じ
    assert len({arrays["ev"].tobytes() for arrays in saved}) == len(saved)
    for name in ("ts_ms", "cost", "stop_width", "atr", "hour", "vote"):
        assert len({arrays[name].tobytes() for arrays in saved}) == 1, name


# {
#   "責務": {
#     "test_signal_times_match_features":
#       "保存した時刻が検証の行の予測の時刻で、他の値もその時刻の値であることを確かめる"
#   },
#   "処理": [
#     "テストの側で独立に作った特徴の検証の行と、時刻を比べる",
#     "時、損切りの幅、ATR、費用を、足から独立に求めて比べる"
#   ],
#   "引数": {"trained": "学習の結果の写し"},
#   "戻り値": []
# }
def test_signal_times_match_features(trained):
    series, features, _ = fx_features(trained.db)
    # 検証の2日の期間の、特徴がある全部の行。正解の有無では選ばない
    wanted = np.flatnonzero(
        (features.ts_ms >= HOLDOUT_MS - 2 * DAY_MS) & (features.ts_ms < HOLDOUT_MS - EMBARGO_MS)
    )
    positions = features.index[wanted]
    jst = timezone(timedelta(hours=9))
    hours = [datetime.fromtimestamp(ts / 1000, jst).hour for ts in features.ts_ms[wanted].tolist()]
    widths = stop_widths(series, 15, 2.0)[positions]
    for record in trained.records:
        arrays = load_signals(trained.models, record["version"])
        ts_ms = arrays["ts_ms"]
        assert ts_ms.dtype == np.int64
        assert np.array_equal(ts_ms, features.ts_ms[wanted])
        assert ts_ms.max() < HOLDOUT_MS
        # 予測の時刻は、予測で使う最後の足の終わり
        assert np.array_equal(series.ts_ms[positions] + MINUTE_MS, ts_ms)
        assert arrays["hour"].tolist() == hours
        assert np.array_equal(arrays["vote"], vote_signals(features)[wanted])
        assert np.array_equal(arrays["stop_width"], widths, equal_nan=True)
        assert np.array_equal(arrays["atr"], widths / 2.0, equal_nan=True)
        np.testing.assert_allclose(arrays["cost"], 0.04 + 0.00004 * series.close[positions])
        _, meta = load_model(trained.models, record["version"])
        assert meta["test_period"] == {"start_ms": int(ts_ms[0]), "end_ms": int(ts_ms[-1])}


# {
#   "責務": {
#     "test_failure_while_saving_signals_is_a_failed_training":
#       "合図を保存できない場合は、学習の失敗にして版の名前を残すことを確かめる"
#   },
#   "処理": ["合図の保存を失敗させて学習し、試行と版を調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ",
#     "monkeypatch": "差し替えの道具"
#   },
#   "戻り値": []
# }
def test_failure_while_saving_signals_is_a_failed_training(fx_db, tmp_path, monkeypatch):
    # {
    #   "責務": {"fail": "合図の保存を失敗させる"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "テストで受け取る値"},
    #   "戻り値": [],
    #   "エラー": {"OSError": "常に"}
    # }
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(evaluate, "save_signals", fail)
    root = tmp_path / "models"
    with Store(fx_db) as store:
        [record] = run_train(store, root)
        saved = assert_one_failure(store, "disk full")
    assert record["status"] == "failed"
    # 模型を保存した版の名前は残す
    assert saved["versions"] == [path.name for path in root.iterdir()]


# 8日の合成データで、1日の空きを挟んでも分割できる日数。予測の間隔は、特徴の準備が短い15分にする
def eod_config():
    return small_config(
        train_days=2,
        calibrate_days=2,
        test_days=2,
        holdout_days=1,
        step_minutes={1440: 15},
    )


# {
#   "責務": {"EodTrained": "当日の終わりまでの学習の結果と、学習と予測に使った行の時刻を保持する"},
#   "フィールド": {
#     "db": "保存先のファイル", "record": "最初の方式の試行の内容",
#     "signals": "最初の方式の版の合図",
#     "fits": "学習ごとの(学習の行の時刻, 補正の行の時刻)",
#     "predictions": "検証の分割ごとの、検証の行の時刻"
#   }
# }
@dataclass(frozen=True, eq=False)
class EodTrained:
    db: Path
    record: dict
    signals: dict
    fits: list
    predictions: list


# {
#   "責務": {"eod_trained": "合成の価格で、当日の終わりまでの時間幅を1回だけ学習する"},
#   "処理": ["学習と予測の呼び出しの行の時刻を残しながら学習する", "版の合図を読む"],
#   "引数": {"fx_template": "共有の保存先", "tmp_path_factory": "一時フォルダの作成"},
#   "戻り値": {"trained": "学習の結果。テストは書き換えない"}
# }
@pytest.fixture(scope="module")
def eod_trained(fx_template, tmp_path_factory):
    root = tmp_path_factory.mktemp("eod")
    db, saved = root / "fx.sqlite3", root / "models"
    shutil.copy(fx_template, db)
    fits, predictions = [], []
    real_fit, real_predict = evaluate._fit, evaluate._predict

    # {
    #   "責務": {"fit": "学習と補正の行の時刻を残して、元の学習を呼ぶ"},
    #   "処理": ["時刻を残す", "元の学習を呼ぶ"],
    #   "引数": {
    #     "features": "特徴", "labels": "正解", "methods": "手法", "train_rows": "学習の行",
    #     "calibrate_rows": "補正の行", "args": "残りの引数"
    #   },
    #   "戻り値": {"bundles": "元の関数の戻り値"}
    # }
    def fit(features, labels, methods, train_rows, calibrate_rows, *args, **kwargs):
        fits.append((features.ts_ms[train_rows], features.ts_ms[calibrate_rows]))
        return real_fit(features, labels, methods, train_rows, calibrate_rows, *args)

    # {
    #   "責務": {"predict": "検証の行の時刻を残して、元の予測を呼ぶ"},
    #   "処理": ["時刻を残す", "元の予測を呼ぶ"],
    #   "引数": {"bundle": "模型", "features": "特徴", "rows": "行", "args": "残りの引数"},
    #   "戻り値": {"predicted": "元の関数の戻り値"}
    # }
    def predict(bundle, features, rows, *args):
        predictions.append(features.ts_ms[rows])
        return real_predict(bundle, features, rows, *args)

    with light_models(), pytest.MonkeyPatch.context() as patch, Store(db) as store:
        patch.setattr(evaluate, "_fit", fit)
        patch.setattr(evaluate, "_predict", predict)
        record = run_train(store, saved, config=eod_config(), horizon_min=1440)[0]
    assert record["status"] == "ok", record.get("reason")
    return EodTrained(db, record, load_signals(saved, record["version"]), fits, predictions)


def test_train_eod_saves_signals(eod_trained):
    ts_ms = eod_trained.signals["ts_ms"]
    assert len(ts_ms) > 20
    assert prediction_window(ts_ms, 1440).all()
    # 検証の期間の、窓の中の全部の予測の時刻
    periods = eod_trained.record["periods"]
    every = np.arange(periods["test_first_ms"], periods["test_last_ms"] + 1, 15 * MINUTE_MS)
    assert np.array_equal(ts_ms, every[prediction_window(every, 1440)])
    assert 0 < len(ts_ms) < len(every)


def test_eod_embargo(eod_trained):
    holdout_ms = eod_trained.record["periods"]["holdout_start_ms"]
    fits, predictions = eod_trained.fits, eod_trained.predictions
    # 検証の分割の学習と、最終の学習
    assert len(fits) == len(predictions) + 1
    for train_ts, calibrate_ts in fits:
        assert len(train_ts) and len(calibrate_ts)
        assert label_end_ms(train_ts, 1440).max() <= calibrate_ts[0]
    for (_, calibrate_ts), test_ts in zip(fits[:-1], predictions, strict=True):
        assert label_end_ms(calibrate_ts, 1440).max() <= test_ts[0]
    assert label_end_ms(fits[-1][1], 1440).max() <= holdout_ms


def test_eod_stop_uses_240_bars(eod_trained):
    holdout_ms = eod_trained.record["periods"]["holdout_start_ms"]
    with Store(eod_trained.db) as store:
        series = load_series(store, "fxcm", "USD_JPY", 0, holdout_ms)
    ts_ms = eod_trained.signals["ts_ms"]
    bars = resample(series, 240)
    widths = 2.0 * atr(bars.high, bars.low, bars.close, 14)
    # 予測の時刻までに終わった、最後の240分の足
    count = np.searchsorted(bars.ts_ms + 240 * MINUTE_MS, ts_ms, "right")
    expected = np.where(count > 0, widths[np.maximum(count - 1, 0)], np.nan)
    assert np.isfinite(expected).any()
    assert np.array_equal(eod_trained.signals["stop_width"], expected, equal_nan=True)


def test_excluded_ignores_times_outside_the_window(eod_trained):
    holdout_ms = eod_trained.record["periods"]["holdout_start_ms"]
    # 正解が境目に届かないように、1442分を空ける
    limit_ms = holdout_ms - 1442 * MINUTE_MS
    with Store(eod_trained.db) as store:
        series = load_series(store, "fxcm", "USD_JPY", 0, holdout_ms)
        other = load_series(store, "fxcm", "EUR_JPY", 0, holdout_ms)
    features = build_features(series, step_min=15, others={"EUR_JPY": other})
    ends = series.ts_ms + MINUTE_MS
    times = ends[(ends < limit_ms) & (ends % (15 * MINUTE_MS) == 0)]
    window = times[prediction_window(times, 1440)]
    rows = features.ts_ms[(features.ts_ms < limit_ms) & prediction_window(features.ts_ms, 1440)]
    excluded = eod_trained.record["excluded"]
    assert excluded["prediction_times"] == len(window) < len(times)
    assert excluded["feature_rows"] == len(rows)
    assert excluded["no_features"] == len(window) - len(rows)


# {
#   "責務": {
#     "test_feature_groups_reach_the_version_and_the_final_check":
#       "設定の特徴の群が、学習、版、予測、最終確認で同じ列になることを確かめる"
#   },
#   "処理": ["群を指定して学習し、版の情報、予測、最終確認の列を調べる"],
#   "引数": {"fx_db": "合成のFXの足の保存先", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_feature_groups_reach_the_version_and_the_final_check(fx_db, tmp_path):
    groups = ("session", "events")
    names = list(feature_names(["EUR_JPY"], groups))
    root = tmp_path / "models"
    with Store(fx_db) as store:
        record = run_train(store, root, config=small_config(feature_groups=groups))[0]
        assert record["status"] == "ok", record.get("reason")
        _, meta = load_model(root, record["version"])
        prediction = predict_latest(store, root, record["version"], END_MS)
        checked = final_check(store, root, record["version"], now_ms=END_MS, fx_holidays=())
    assert "nfp_day" in names
    for item in (record, meta, checked):
        assert item["features"] == names
        assert item["feature_groups"] == list(groups)
    assert prediction is not None


# 1日後の学習のテストの、足を作る日数。START_MS(水曜の日本時間9時)から数える
DAY_DB_DAYS = 44
DAY_END_MS = START_MS + DAY_DB_DAYS * DAY_MS


# {
#   "責務": {"fx_closed": "合成のFXの足を置かない週末かを判定する"},
#   "処理": ["市場が開いている時刻の決まりと反対の値を返す"],
#   "引数": {"ts_ms": "足の開始"},
#   "戻り値": {"closed": "週末ならTrue"}
# }
def fx_closed(ts_ms):
    return not is_open("gmo_fx", ts_ms, ())


# {
#   "責務": {"make_day_db": "週末の欠けがある、6週間の合成のFXの足の保存先を作る"},
#   "処理": [
#     "24時間でも値が変わる周期の波に、種から作る小さな揺れを足す",
#     "市場が開いている分だけ、2つの取得元の買値と売値の足を保存する"
#   ],
#   "引数": {"path": "SQLiteの場所"},
#   "戻り値": [],
#   "副作用": {"ファイル": "保存先を作る"}
# }
def make_day_db(path):
    minutes = np.arange(DAY_DB_DAYS * 1440)
    opened = ~np.array([fx_closed(START_MS + int(minute) * MINUTE_MS) for minute in minutes])
    half = FX_SPREAD / 2
    with Store(path) as store:
        for seed, symbol in ((1, "USD_JPY"), (2, "EUR_JPY")):
            noise = np.random.default_rng(seed).normal(0.0, 0.01, len(minutes))
            mid = 150.0 + 0.5 * np.sin(2 * np.pi * minutes / 2100 + seed) + noise
            for source in ("fxcm", "gmo_fx"):
                bars = price_bars(source, symbol, mid, {"bid": -half, "ask": half})
                store.upsert_bars([bar for bar in bars if not fx_closed(bar.start_ms)])
    assert 0 < opened.sum() < len(minutes)


# {
#   "責務": {"DayTrained": "1日後の学習の結果と、学習と予測に使った行の時刻を保持する"},
#   "フィールド": {
#     "db": "保存先のファイル", "models": "模型の保存先", "record": "最初の方式の試行の内容",
#     "signals": "最初の方式の版の合図",
#     "fits": "学習ごとの(学習の行の時刻, 補正の行の時刻)",
#     "predictions": "検証の分割ごとの、検証の行の時刻"
#   }
# }
@dataclass(frozen=True, eq=False)
class DayTrained:
    db: Path
    models: Path
    record: dict
    signals: dict
    fits: list
    predictions: list


# {
#   "責務": {"day_trained": "合成の価格で、1日後の時間幅を1回だけ学習する"},
#   "処理": ["学習と予測の呼び出しの行の時刻を残しながら学習する", "版の合図を読む"],
#   "引数": {"tmp_path_factory": "一時フォルダの作成"},
#   "戻り値": {"trained": "学習の結果。テストは書き換えない"}
# }
@pytest.fixture(scope="module")
def day_trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("day")
    db, saved = root / "fx.sqlite3", root / "models"
    make_day_db(db)
    config = small_config(
        train_days=7,
        calibrate_days=7,
        test_days=7,
        holdout_days=14,
        step_minutes={11440: 60},
    )
    fits, predictions = [], []
    real_fit, real_predict = evaluate._fit, evaluate._predict

    # {
    #   "責務": {"fit": "学習と補正の行の時刻を残して、元の学習を呼ぶ"},
    #   "処理": ["時刻を残す", "元の学習を呼ぶ"],
    #   "引数": {
    #     "features": "特徴", "labels": "正解", "methods": "手法", "train_rows": "学習の行",
    #     "calibrate_rows": "補正の行", "args": "残りの引数"
    #   },
    #   "戻り値": {"bundles": "元の関数の戻り値"}
    # }
    def fit(features, labels, methods, train_rows, calibrate_rows, *args, **kwargs):
        fits.append((features.ts_ms[train_rows], features.ts_ms[calibrate_rows]))
        return real_fit(features, labels, methods, train_rows, calibrate_rows, *args)

    # {
    #   "責務": {"predict": "検証の行の時刻を残して、元の予測を呼ぶ"},
    #   "処理": ["時刻を残す", "元の予測を呼ぶ"],
    #   "引数": {"bundle": "模型", "features": "特徴", "rows": "行", "args": "残りの引数"},
    #   "戻り値": {"predicted": "元の関数の戻り値"}
    # }
    def predict(bundle, features, rows, *args):
        predictions.append(features.ts_ms[rows])
        return real_predict(bundle, features, rows, *args)

    with light_models(), pytest.MonkeyPatch.context() as patch, Store(db) as store:
        patch.setattr(evaluate, "_fit", fit)
        patch.setattr(evaluate, "_predict", predict)
        record = run_train(store, saved, config=config, horizon_min=11440, now_ms=DAY_END_MS)[0]
    assert record["status"] == "ok", record.get("reason")
    signals = load_signals(saved, record["version"])
    return DayTrained(db, saved, record, signals, fits, predictions)


# 週末をまたぐ境目でも、学習の正解の終わりは次の区間の最初の時刻以前になる
def test_day_embargo_weekend(day_trained):
    holdout_ms = day_trained.record["periods"]["holdout_start_ms"]
    fits, predictions = day_trained.fits, day_trained.predictions

    # {
    #   "責務": {"end": "行の時刻の正解の終わりの、最も後の時刻を返す"},
    #   "処理": ["FXの1日後の正解の終わりの最大を求める"],
    #   "引数": {"ts_ms": "予測の時刻"},
    #   "戻り値": {"end_ms": "時刻"}
    # }
    def end(ts_ms):
        return label_end_ms(ts_ms, 11440, market="fx").max()

    assert len(fits) == len(predictions) + 1 > 1
    for train_ts, calibrate_ts in fits:
        assert len(train_ts) and len(calibrate_ts)
        assert end(train_ts) <= calibrate_ts[0]
    for (_, calibrate_ts), test_ts in zip(fits[:-1], predictions, strict=True):
        assert end(calibrate_ts) <= test_ts[0]
    assert end(fits[-1][1]) <= holdout_ms
    # 学習の区間は週末をはさみ、土曜3時30分に決済する金曜の行を含む
    train_ts = np.concatenate([train for train, _ in fits])
    friday = label_end_ms(train_ts, 11440, market="fx") - train_ts < 1440 * MINUTE_MS
    assert friday.any()
    # 空ける分は、持つ最長の1440分と約定の遅れの1分と1分
    limit_ms = holdout_ms - 1442 * MINUTE_MS
    assert fits[-1][1][-1] < limit_ms
    assert fits[-1][1][-1] >= limit_ms - 60 * MINUTE_MS
    assert day_trained.record["excluded"]["feature_rows"] > 0


# 学習の合図の行は1日後の窓の中で、損切りの幅は240分の足のATRに倍率と√6を掛けた値
def test_day_stop_scale(day_trained):
    holdout_ms = day_trained.record["periods"]["holdout_start_ms"]
    with Store(day_trained.db) as store:
        series = load_series(store, "fxcm", "USD_JPY", 0, holdout_ms)
    ts_ms = day_trained.signals["ts_ms"]
    assert len(ts_ms) > 20
    assert prediction_window(ts_ms, 11440, market="fx").all()
    assert (ts_ms % (60 * MINUTE_MS) == 0).all()
    bars = resample(series, 240)
    widths = 2.0 * atr(bars.high, bars.low, bars.close, 14) * math.sqrt(6)
    count = np.searchsorted(bars.ts_ms + 240 * MINUTE_MS, ts_ms, "right")
    expected = np.where(count > 0, widths[np.maximum(count - 1, 0)], np.nan)
    assert np.isfinite(expected).any()
    np.testing.assert_allclose(day_trained.signals["stop_width"], expected, rtol=1e-12)
    np.testing.assert_allclose(day_trained.signals["atr"], expected / 2.0, rtol=1e-12)
    assert load_model(day_trained.models, day_trained.record["version"])[1]["horizon_min"] == 11440


# 1日後の版は、予測と最終確認でも同じ時刻の決まりと損切りの幅を使う
def test_day_version_predicts_and_is_checked(day_trained, tmp_path, monkeypatch):
    db, saved = tmp_path / "fx.sqlite3", tmp_path / "models"
    shutil.copy(day_trained.db, db)
    shutil.copytree(day_trained.models, saved)
    version = day_trained.record["version"]
    scored = []
    real = evaluate._score

    # {
    #   "責務": {"score": "評価区間を残して、元の成績の計算を呼ぶ"},
    #   "処理": ["残して呼ぶ"],
    #   "引数": {"data": "評価区間"},
    #   "戻り値": {"results": "成績"}
    # }
    def score(data):
        scored.append(data)
        return real(data)

    monkeypatch.setattr(evaluate, "_score", score)
    carried = []
    real_simulate = evaluate.simulate

    # {
    #   "責務": {"simulate": "持ち越しの費用の条件と取引を残して、元の模擬の売買を呼ぶ"},
    #   "処理": ["呼んで残す"],
    #   "引数": {"series": "足", "signals": "合図", "kwargs": "条件"},
    #   "戻り値": {"trades": "取引"}
    # }
    def simulate(series, signals, **kwargs):
        trades = real_simulate(series, signals, **kwargs)
        carried.append((kwargs["carry"], trades))
        return trades

    monkeypatch.setattr(evaluate, "simulate", simulate)
    with Store(db) as store:
        # 2026-04-16(木)の日本時間9時
        now_ms = START_MS + 43 * DAY_MS
        prediction = predict_latest(store, saved, version, now_ms)
        checked = final_check(store, saved, version, now_ms=DAY_END_MS, fx_holidays=())
        series = load_series(store, "gmo_fx", "USD_JPY", 0, DAY_END_MS)
    assert prediction.ts_ms == now_ms
    assert checked["status"] == "ok", checked.get("reason")
    assert checked["horizon_min"] == 11440
    (data,) = scored
    assert (data.market, data.horizon_min) == ("fx", 11440)
    assert prediction_window(data.ts_ms, 11440, market="fx").all()
    first = int(np.searchsorted(series.ts_ms, data.segment.ts_ms[0]))
    expected = stop_widths(series, 240, 2.0)[first:] * math.sqrt(6)
    np.testing.assert_allclose(data.stop[-1440:], expected[-1440:], rtol=1e-12)
    # 学習と最終確認は、版の入力の銘柄の持ち越しの費用を引き、未確認の印を残す
    costs = load_predict_config(REAL_CONFIG).portfolio.carry.instrument("gmo_fx", "USD_JPY")
    assert data.carry == costs
    assert len(carried) == 2
    for found, trades in carried:
        assert found == costs
        assert any(len(trade.day_parts) >= 2 for trade in trades)
    assert checked["results"]["carry_verified"] is False
    assert day_trained.record["results"]["carry_verified"] is False


# 持ち越しの費用は1日後の版だけに使い、費用の設定がない以前の版は引かない
def test_carry_of_a_version():
    config = load_predict_config(REAL_CONFIG)
    saved = asdict(config.portfolio.carry)
    expected = config.portfolio.carry.instrument("gmo_fx", "EUR_USD")
    assert evaluate.instrument_carry(saved, 11440, "gmo_fx", "EUR_USD") == expected
    assert evaluate.instrument_carry(saved, 1440, "gmo_fx", "EUR_USD") is None
    assert evaluate.instrument_carry(None, 11440, "gmo_fx", "EUR_USD") is None


# 分けた損益だけが入る取引日は、数えなかった日にしない
def test_thin_days_exclude_days_with_split_results():
    day_ms = 86_400_000
    ts_ms = np.array([0, day_ms, 2 * day_ms], dtype=np.int64)
    first = evaluate._trading_day(0)
    parts = ((first, 0.1), (first + 1, 0.2))
    split = Trade(0, day_ms, 1, 1.0, 1.0, 0.3, "horizon", parts)
    daily = evaluate._daily_results([split], ts_ms, 60)
    assert daily["daily"] == [[first, 0.1], [first + 1, 0.2]]
    assert daily["thin_days"] == 1
