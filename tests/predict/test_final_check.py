import sqlite3
from datetime import UTC, datetime

import numpy as np
import pytest
from pipeline_data import (
    DAY_MS,
    END_MS,
    HOLDOUT_MS,
    delete_rows,
    make_crypto_db,
    small_config,
)

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict import evaluate
from fx_trader.predict.evaluate import (
    FinalCheckRejected,
    ResultNotSaved,
    final_check,
    stop_widths,
    train,
)
from fx_trader.predict.features import HISTORY_MS, build_features
from fx_trader.predict.models import DirectionModel
from fx_trader.predict.registry import load_model, save_model
from fx_trader.predict.series import load_series
from fx_trader.predict.sessions import prediction_window, stop_basis_min
from fx_trader.predict.trials import HoldoutUsed, holdout_start
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")


# {
#   "責務": {"holdout_uses": "最終確認の期間の使用の記録を読む"},
#   "処理": ["表を全部読む"],
#   "引数": {"db": "保存先のファイル"},
#   "戻り値": {"rows": "(版, 市場, 時間幅, 開始, 終了)の一覧"}
# }
def holdout_uses(db):
    connection = sqlite3.connect(db)
    try:
        return connection.execute(
            "SELECT version, symbol, horizon_min, period_start_ms, period_end_ms FROM holdout_uses"
        ).fetchall()
    finally:
        connection.close()


# {
#   "責務": {"copy_database": "保存先の内容を別のファイルに写す"},
#   "処理": ["SQLiteの写しの機能で全部写す"],
#   "引数": {"source": "写す元", "target": "写す先"},
#   "戻り値": [],
#   "副作用": {"ファイル": "写す先を上書きする"}
# }
def copy_database(source, target):
    first, second = sqlite3.connect(source), sqlite3.connect(target)
    try:
        first.backup(second)
    finally:
        first.close()
        second.close()


# {
#   "責務": {"check": "最終確認を実行する"},
#   "処理": ["保存先を開いて呼ぶ"],
#   "引数": {"trained": "学習の結果", "version": "版。Noneは学習した版", "holidays": "FXの休日"},
#   "戻り値": {"record": "試行の内容"}
# }
def check(trained, version=None, holidays=()):
    with Store(trained.db) as store:
        return final_check(
            store,
            trained.models,
            version or trained.record["version"],
            now_ms=END_MS,
            fx_holidays=holidays,
        )


# {
#   "責務": {"assert_nothing_recorded": "期間の使用も試行も増えていないことを確かめる"},
#   "処理": ["使用の記録と試行の種類を調べる"],
#   "引数": {"db": "保存先のファイル"},
#   "戻り値": []
# }
def assert_nothing_recorded(db):
    assert holdout_uses(db) == []
    with Store(db) as store:
        assert {item["kind"] for item in store.trials()} == {"train"}


# {
#   "責務": {"forbid_scoring": "模擬の売買が呼ばれたら失敗にする"},
#   "処理": ["simulateを差し替える"],
#   "引数": {"monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def forbid_scoring(monkeypatch):
    # {
    #   "責務": {"fail": "呼ばれたことを失敗にする"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "使わない", "kwargs": "使わない"},
    #   "戻り値": [],
    #   "エラー": {"AssertionError": "常に"}
    # }
    def fail(*args, **kwargs):
        raise AssertionError("成績を計算しました")

    monkeypatch.setattr(evaluate, "simulate", fail)


# {
#   "責務": {
#     "test_final_check_scores_only_holdout_and_records_once":
#       "最終確認が残した期間だけを採点し、使用の記録の後に結果を記録することを確かめる"
#   },
#   "処理": ["模擬の売買と記録の時点の使用の件数を調べる", "期間と結果を調べる"],
#   "引数": {"trained": "学習の結果の写し", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_final_check_scores_only_holdout_and_records_once(trained, monkeypatch):
    folder = trained.models / trained.record["version"]
    files = {path.name: path.read_bytes() for path in folder.iterdir()}
    segments = []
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
        # 成績の計算は、期間の使用を記録する前に済ませる
        assert holdout_uses(trained.db) == []
        segments.append((series, signals, kwargs))
        return real(series, signals, **kwargs)

    monkeypatch.setattr(evaluate, "simulate", spy)
    saved_after_use = []
    real_save = Store.save_trial

    # {
    #   "責務": {"save": "記録の時点の使用の件数を残して、元の記録をする"},
    #   "処理": ["使用の件数を残す", "記録する"],
    #   "引数": {"self": "保存先", "record": "試行の内容"},
    #   "戻り値": {"id": "試行の番号"}
    # }
    def save(self, record):
        saved_after_use.append(len(holdout_uses(trained.db)))
        return real_save(self, record)

    monkeypatch.setattr(Store, "save_trial", save)
    record = check(trained)
    assert saved_after_use == [1]
    assert record["status"] == "ok", record.get("reason")
    assert record["kind"] == "final_check"
    assert record["version"] == trained.record["version"]
    assert record["quote_coverage"] == 1.0
    assert record["input"]["source"] == "gmo_fx"

    with Store(trained.db) as store:
        series = load_series(store, "gmo_fx", "USD_JPY", 0, END_MS)
        other = load_series(store, "gmo_fx", "EUR_JPY", 0, END_MS)
        saved = store.trials()
    features = build_features(series, step_min=5, others={"EUR_JPY": other})
    held = features.ts_ms[features.ts_ms >= HOLDOUT_MS]
    assert holdout_uses(trained.db) == [
        (record["version"], "USD_JPY", 15, int(held[0]), int(held[-1]) + 1)
    ]
    assert record["periods"]["start_ms"] == held[0]
    assert record["periods"]["end_ms"] == held[-1] + 1
    results = record["results"]
    assert results["rows"] == len(held)
    assert results["trades"]["count"] > 0
    assert results["baseline"]["count"] > 0
    assert results["trades"]["daily_interval"] is not None
    assert "ratio" in results["no_change"]
    assert [item["kind"] for item in saved] == ["train"] * 3 + ["final_check"]
    assert saved[-1]["results"] == results
    # 版の方式で合図を作り、採用の基準を記録する
    assert record["decision"] == trained.record["decision"] == "direction_size"
    assert record["method"] == "logistic"
    assert record["criteria"] == results["criteria"]
    assert set(record["criteria"]) == {
        "interval_low_positive",
        "win_days",
        # 版の設定に取引した日の割合の下限があるので、その条件も記録する(2026-12-01に追加)
        "traded_days",
        "beats_baseline",
        "interval_low_corrected",
        "beats_random",
        "positive_segments",
        "segment_loss",
        "no_concentration",
        "adopted",
    }
    assert results["guard"]["trial_count"] == 3
    assert "beats_baseline" not in record
    assert results["daily"]["days"] >= 2
    assert results["daily"]["total"] == pytest.approx(results["trades"]["total_pnl_rate"])
    assert results["signals_beyond_cost"] > 0
    assert len(segments) == 2
    segment, signals, kwargs = segments[0]
    assert segment.ts_ms[0] + MINUTE_MS == held[0]
    assert kwargs["costs"].fee_rate == 0.00002
    assert all(segment.ts_ms[i] + MINUTE_MS >= HOLDOUT_MS for i, _ in signals)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == files


# {
#   "責務": {"test_final_check_once": "同じ版の2回目の最終確認を断ることを確かめる"},
#   "処理": ["2回実行して、記録が増えないことを調べる"],
#   "引数": {"trained": "学習の結果の写し"},
#   "戻り値": []
# }
def test_final_check_once(trained):
    assert check(trained)["status"] == "ok"
    with pytest.raises(HoldoutUsed):
        check(trained)
    assert len(holdout_uses(trained.db)) == 1
    with Store(trained.db) as store:
        assert [item["kind"] for item in store.trials()].count("final_check") == 1


@pytest.mark.parametrize(
    ("where", "values", "text"),
    [
        # 最終確認の期間の1.4%の分で、売値だけがない
        (
            "source='gmo_fx' AND price_type='ask' AND start_ms>=? AND start_ms<?",
            (HOLDOUT_MS + DAY_MS // 2, HOLDOUT_MS + DAY_MS // 2 + 40 * MINUTE_MS),
            "99%",
        ),
        (
            "source='gmo_fx' AND price_type='bid' AND start_ms>=?",
            (HOLDOUT_MS - DAY_MS,),
            "行がありません",
        ),
        # 最終確認の期間が、日数の9割に届かない
        ("source='gmo_fx' AND start_ms>=?", (HOLDOUT_MS + int(1.7 * DAY_MS),), "短"),
        ("source='gmo_fx' AND start_ms>=?", (HOLDOUT_MS - MINUTE_MS,), "行がありません"),
    ],
)
def test_final_check_needs_both_prices(trained, monkeypatch, where, values, text):
    delete_rows(trained.db, "bars", where, values)
    forbid_scoring(monkeypatch)
    with pytest.raises(FinalCheckRejected, match=text):
        check(trained)
    assert_nothing_recorded(trained.db)


def test_rejected_check_leaves_period_unused(trained, tmp_path):
    backup = tmp_path / "backup.sqlite3"
    copy_database(trained.db, backup)
    delete_rows(
        trained.db,
        "bars",
        "source='gmo_fx' AND price_type='ask' AND start_ms>=?",
        (HOLDOUT_MS + DAY_MS,),
    )
    with pytest.raises(FinalCheckRejected):
        check(trained)
    assert_nothing_recorded(trained.db)
    # 足がそろった後は、同じ版で確認できる
    copy_database(backup, trained.db)
    assert check(trained)["status"] == "ok"
    assert len(holdout_uses(trained.db)) == 1


def test_small_gap_is_accepted(trained):
    # 欠けが1%未満なら確認する
    delete_rows(
        trained.db,
        "bars",
        "source='gmo_fx' AND price_type='ask' AND start_ms>=? AND start_ms<?",
        (HOLDOUT_MS + DAY_MS // 2, HOLDOUT_MS + DAY_MS // 2 + 10 * MINUTE_MS),
    )
    record = check(trained)
    assert record["status"] == "ok"
    assert 0.99 <= record["quote_coverage"] < 1


@pytest.mark.parametrize("version", ["none", "../x"])
def test_unknown_version_is_rejected(trained, version):
    with pytest.raises(FinalCheckRejected):
        check(trained, version)
    assert_nothing_recorded(trained.db)


def test_prediction_failure_does_not_use_period(trained, monkeypatch):
    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"self": "差し替え先の対象", "x": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(self, x):
        raise ValueError("broken model")

    monkeypatch.setattr(DirectionModel, "probability_up", fail)
    with pytest.raises(FinalCheckRejected, match="broken model"):
        check(trained)
    assert_nothing_recorded(trained.db)


# {
#   "責務": {
#     "test_scoring_failure_does_not_use_period": "成績の計算の失敗で期間を使わないことを確かめる"
#   },
#   "処理": ["模擬の売買を失敗させて、記録がないことを調べる", "直した後に確認できることを調べる"],
#   "引数": {"trained": "学習の結果の写し", "monkeypatch": "差し替えの道具", "error": "起こす例外"},
#   "戻り値": []
# }
@pytest.mark.parametrize("error", [RuntimeError("scoring broke"), KeyboardInterrupt()])
def test_scoring_failure_does_not_use_period(trained, monkeypatch, error):
    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "テストで受け取る値", "kwargs": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(*args, **kwargs):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(evaluate, "simulate", fail)
        if isinstance(error, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                check(trained)
        else:
            with pytest.raises(FinalCheckRejected, match="scoring broke"):
                check(trained)
    assert_nothing_recorded(trained.db)
    # 期間は使っていないので、直した後に同じ版で確認できる
    assert check(trained)["status"] == "ok"
    assert len(holdout_uses(trained.db)) == 1


# {
#   "責務": {
#     "test_failed_claim_records_and_returns_nothing":
#       "使用の記録に失敗した場合は、成績を記録も返却もしないことを確かめる"
#   },
#   "処理": ["使用の記録を失敗させて、例外と記録を調べる"],
#   "引数": {"trained": "学習の結果の写し", "monkeypatch": "差し替えの道具", "error": "起こす例外"},
#   "戻り値": []
# }
@pytest.mark.parametrize("error", [HoldoutUsed("refused"), OSError("database is locked")])
def test_failed_claim_records_and_returns_nothing(trained, monkeypatch, error):
    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(*args):
        raise error

    monkeypatch.setattr(evaluate, "use_holdout", fail)
    with pytest.raises(type(error)) as caught:
        check(trained)
    assert caught.value is error
    assert_nothing_recorded(trained.db)


def test_crypto_final_check_needs_recorded_quotes(tmp_path, monkeypatch):
    db, models = tmp_path / "crypto.sqlite3", tmp_path / "models"
    make_crypto_db(db)
    with Store(db) as store:
        trained = train(
            store,
            small_config(),
            models,
            symbol="BTC",
            horizon_min=15,
            source="gmo_crypto",
            methods=["logistic"],
            now_ms=END_MS,
            progress=lambda message: None,
        )[0]
    assert trained["status"] == "ok", trained.get("reason")
    # 約定の足はそろっていても、買値と売値の足がなければ拒否する
    backup = tmp_path / "backup.sqlite3"
    copy_database(db, backup)
    for side, since in (("ask", HOLDOUT_MS + DAY_MS), ("bid", 0), ("ask", 0)):
        where = "source='gmo_crypto' AND price_type=? AND start_ms>=?"
        delete_rows(db, "bars", where, (side, since))
        with Store(db) as store, pytest.raises(FinalCheckRejected, match="買値と売値"):
            final_check(store, models, trained["version"], now_ms=END_MS, fx_holidays=())
        assert holdout_uses(db) == []
        copy_database(backup, db)
    segments = []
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
        segments.append((series, kwargs))
        return real(series, signals, **kwargs)

    monkeypatch.setattr(evaluate, "simulate", spy)
    with Store(db) as store:
        record = final_check(store, models, trained["version"], now_ms=END_MS, fx_holidays=())
    assert record["status"] == "ok", record.get("reason")
    segment, kwargs = segments[0]
    # 仮定の表の0.02ではなく、買値と売値の足の差を使う
    np.testing.assert_allclose(segment.spread, 0.06)
    assert kwargs["costs"].fee_rate == 0.0005
    assert holdout_uses(db)[0][1] == "BTC_JPY"


def test_unsaved_result_is_still_returned(trained, monkeypatch):
    # {
    #   "責務": {"fail": "呼ばれたら失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"self": "差し替え先の対象", "record": "テストで受け取る値"},
    #   "戻り値": []
    # }
    def fail(self, record):
        raise OSError("database is locked")

    monkeypatch.setattr(Store, "save_trial", fail)
    with pytest.raises(ResultNotSaved, match="database is locked") as caught:
        check(trained)
    # 期間は使い済みになるので、結果は例外に残る
    [record] = caught.value.records
    assert record["results"]["trades"]["count"] > 0
    assert len(holdout_uses(trained.db)) == 1


@pytest.mark.parametrize(
    ("where", "since", "until", "texts"),
    [
        # 最終確認の最初の4分の1は、何も記録されていない
        ("source='gmo_fx'", 0.0, 0.25, ("開いている分", "USD_JPY", "EUR_JPY")),
        # 他の銘柄だけが途中で止まっている
        ("source='gmo_fx' AND symbol='EUR_JPY'", 0.25, 2.1, ("採点", "EUR_JPY")),
        # 他の銘柄の途中が欠けていて、採点できる行が少ない
        ("source='gmo_fx' AND symbol='EUR_JPY'", 0.1, 1.85, ("50%", "EUR_JPY")),
    ],
)
def test_final_check_rejects_small_samples(trained, monkeypatch, where, since, until, texts):
    delete_rows(
        trained.db,
        "bars",
        f"{where} AND start_ms>=? AND start_ms<?",
        (HOLDOUT_MS + int(since * DAY_MS), HOLDOUT_MS + int(until * DAY_MS)),
    )
    forbid_scoring(monkeypatch)
    with pytest.raises(FinalCheckRejected) as caught:
        check(trained)
    message = str(caught.value)
    for text in texts:
        assert text in message
    # 足りない銘柄だけを挙げる
    if "USD_JPY" not in texts:
        assert "USD_JPY" not in message
    assert_nothing_recorded(trained.db)


def test_closed_market_is_not_required(trained):
    # 日本時間の3月11日(UTCの3月10日15時から1日)は、どの銘柄も足がない
    closed = to_ms(datetime(2026, 3, 10, 15, tzinfo=UTC))
    delete_rows(
        trained.db,
        "bars",
        "source='gmo_fx' AND start_ms>=? AND start_ms<?",
        (closed, closed + DAY_MS),
    )
    with pytest.raises(FinalCheckRejected, match="開いている分"):
        check(trained)
    assert_nothing_recorded(trained.db)
    record = check(trained, holidays=("03-11",))
    assert record["status"] == "ok", record.get("reason")
    assert record["open_minute_coverage"] == 1.0
    assert 0.5 <= record["scored_share"] <= 1


# {
#   "責務": {
#     "test_moved_boundary_rejects_the_old_version":
#       "境目が進んだ後は、古い版の最終確認を断ることを確かめる"
#   },
#   "処理": ["境目を進める", "確認して、再学習の案内と記録がないことを調べる"],
#   "引数": {"trained": "学習の結果の写し"},
#   "戻り値": []
# }
def test_moved_boundary_rejects_the_old_version(trained):
    # 使用の記録がないので、31日より新しいデータで境目が進む
    later = HOLDOUT_MS + 31 * DAY_MS
    with Store(trained.db) as store:
        moved = holdout_start(
            store,
            "USD_JPY",
            15,
            first_ts_ms=0,
            last_ts_ms=later + 2 * DAY_MS,
            holdout_days=2,
            development_days=0,
            now_ms=later + 2 * DAY_MS,
        )
    assert moved == later
    with pytest.raises(HoldoutUsed, match="再学習"):
        check(trained)
    assert_nothing_recorded(trained.db)


# {
#   "責務": {
#     "test_prepare_check_keeps_only_window_rows":
#       "長い時間幅の最終確認の準備は、窓の中の行だけを使い、窓の外を欠けに数えないことを確かめる"
#   },
#   "処理": [
#     "学習した版の模型を、時間幅と最終確認の日数を変えた版として保存し直す",
#     "準備だけを実行して、行、件数、割合、損切りの幅を調べる"
#   ],
#   "引数": {"trained": "学習の結果の写し", "horizon_min": "長い時間幅"},
#   "戻り値": []
# }
@pytest.mark.parametrize("horizon_min", [240, 1440])
def test_prepare_check_keeps_only_window_rows(trained, horizon_min):
    bundle, meta = load_model(trained.models, trained.record["version"])
    # 8日の合成データでは長い正解の行が最後まで届かないので、必要な期間を1日にする
    meta = meta | {"horizon_min": horizon_min, "config": meta["config"] | {"holdout_days": 1}}
    version = save_model(trained.models, bundle, meta)
    with Store(trained.db) as store:
        record, evaluation = evaluate._prepare_check(store, trained.models, version, END_MS, ())
        series = load_series(
            store, "gmo_fx", "USD_JPY", HOLDOUT_MS - HISTORY_MS, END_MS, prefer_quotes=True
        )
    assert prediction_window(evaluation.ts_ms, horizon_min).all()
    step_ms = meta["step_min"] * MINUTE_MS
    ends = series.ts_ms + MINUTE_MS
    times = ends[(ends >= HOLDOUT_MS) & (ends % step_ms == 0)]
    wanted = times[prediction_window(times, horizon_min)]
    assert 0 < len(wanted) < len(times)
    assert np.array_equal(evaluation.ts_ms, wanted)
    assert record["excluded"]["prediction_times"] == len(wanted)
    assert record["excluded"]["no_features"] == 0
    # 窓の外の時刻を分母に入れると、7割前後になる
    assert record["scored_share"] > 0.85
    widths = stop_widths(series, stop_basis_min(horizon_min), meta["config"]["atr_multiple"])
    assert np.isfinite(evaluation.stop).any()
    assert np.array_equal(evaluation.stop, widths[-len(evaluation.stop) :], equal_nan=True)
