import csv
import importlib.util
from datetime import date
from pathlib import Path

import pytest
from pipeline_data import END_MS, HOLDOUT_MS, make_fx_db, small_config
from predict_helpers import Trained

from fx_trader.modes.criteria import HOLDOUT_FIRST_DAY, day_of_date
from fx_trader.modes.market_days import market_open_days
from fx_trader.modes.promotion_ledger import PromotionLedger, design_of
from fx_trader.modes.rules import day_of
from fx_trader.predict.evaluate import train
from fx_trader.predict.registry import load_meta
from fx_trader.runtime import version_series
from fx_trader.storage import Store
from fx_trader.trading.risk import RiskConfig

pytestmark = pytest.mark.usefixtures("light_training")

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ops"
# 合成の価格より後の日
LATER_DAY = day_of_date(date(2026, 6, 1))


# {
#   "責務": {"build": "学習した版の日次の列を、指定の保存先の価格で作る"},
#   "処理": ["版の情報を読み、保存先を読み取り専用で開いて列を作る"],
#   "引数": {
#     "trained": "学習の結果",
#     "db": "価格の保存先",
#     "today": "今日の取引日の番号"
#   },
#   "戻り値": {"result": "列の作成の結果"}
# }
def build(trained, db=None, today=LATER_DAY):
    meta = load_meta(trained.models, trained.record["version"])
    with Store.read_only(db or trained.db) as store:
        return version_series.build_series(
            store,
            meta,
            predict_config=small_config(),
            risk=RiskConfig(min_confidence=0.51),
            fx_holidays=(),
            today=today,
        )


# {
#   "責務": {"result": "モジュールで1回だけ作る、元の価格の列を返す"},
#   "処理": ["列を作る"],
#   "引数": {"trained_once": "学習の結果"},
#   "戻り値": {"result": "列の作成の結果"}
# }
@pytest.fixture(scope="module")
def result(trained_once):
    from predict_helpers import light_models

    with light_models():
        return build(trained_once)


# {
#   "責務": {
#     "test_rows_cover_open_days_and_match_trades": "開いた日を含み、各日の円は取引の合計"
#   },
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {"result": "pytestのfixture"},
#   "戻り値": []
# }
def test_rows_cover_open_days_and_match_trades(result):
    days = [day for day, _ in result.rows]
    assert result.trades, result.reasons
    assert days == sorted(set(days))
    open_days = market_open_days({"USD_JPY": "gmo_fx"}, ())("USD_JPY", days[0], days[-1])
    assert set(open_days) <= set(days)
    assert days[-1] <= day_of(HOLDOUT_MS)
    for day, yen in result.rows:
        booked = sum(trade.yen for trade in result.trades if trade.day == day)
        assert yen == pytest.approx(booked)


# {
#   "責務": {
#     "test_trade_yen_matches_virtual_account": "円は両方の手数料を引いた値"
#   },
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {"result": "pytestのfixture"},
#   "戻り値": []
# }
def test_trade_yen_matches_virtual_account(result):
    fee = small_config().fee_rates["gmo_fx"]
    for trade in result.trades:
        gross = trade.side * (trade.exit_price - trade.entry_price) * trade.units
        fees = fee * (trade.entry_price + trade.exit_price) * trade.units
        assert trade.yen == pytest.approx(gross - fees)


# {
#   "責務": {"test_one_position_at_a_time": "建玉は同時に1つまでになる"},
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {"result": "pytestのfixture"},
#   "戻り値": []
# }
def test_one_position_at_a_time(result):
    for before, after in zip(result.trades, result.trades[1:], strict=False):
        assert after.entry_ms >= before.exit_ms


# {
#   "責務": {
#     "test_rewriting_future_keeps_past_rows": "未来を書き換えても過去は不変"
#   },
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {
#     "trained_once": "pytestのfixture",
#     "result": "pytestのfixture",
#     "tmp_path": "pytestのfixture"
#   },
#   "戻り値": []
# }
def test_rewriting_future_keeps_past_rows(trained_once, result, tmp_path):
    altered_from = HOLDOUT_MS - 6 * 3_600_000
    altered = tmp_path / "altered.sqlite3"
    make_fx_db(altered, alter_from_ms=altered_from)
    changed = build(trained_once, altered)
    # 書き換える時刻より前に決済した取引と、それより前の日の行は変わらない
    before = [trade for trade in result.trades if trade.exit_ms <= altered_from]
    assert before
    assert [trade for trade in changed.trades if trade.exit_ms <= altered_from] == before
    first_touched = day_of(altered_from)
    assert [row for row in changed.rows if row[0] < first_touched] == [
        row for row in result.rows if row[0] < first_touched
    ]
    assert changed.trades != result.trades


# {
#   "責務": {
#     "test_today_cuts_the_data": "今日の始め以降の価格は使わず、列に入らない"
#   },
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {
#     "trained_once": "pytestのfixture",
#     "tmp_path": "pytestのfixture"
#   },
#   "戻り値": []
# }
def test_today_cuts_the_data(trained_once, tmp_path):
    today = day_of(HOLDOUT_MS)
    original = build(trained_once, today=today)
    altered = tmp_path / "altered.sqlite3"
    make_fx_db(altered, alter_from_ms=version_series.day_start_ms(today))
    assert build(trained_once, altered, today=today).rows == original.rows
    assert original.rows[-1][0] < today


# {
#   "責務": {
#     "test_cutoff_never_reaches_reserved_days": "終わりの時刻は保留期間に入らない"
#   },
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_cutoff_never_reaches_reserved_days():
    later = day_of_date(date(2027, 1, 1))
    cutoff = version_series.cutoff_ms({"holdout_start": 2**62}, later)
    assert day_of(cutoff) == HOLDOUT_FIRST_DAY
    assert day_of(cutoff - 1) == HOLDOUT_FIRST_DAY - 1


# {
#   "責務": {"test_day_horizon_is_refused": "1日後の時間幅の版は断る"},
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {"trained_once": "pytestのfixture"},
#   "戻り値": []
# }
def test_day_horizon_is_refused(trained_once):
    meta = load_meta(trained_once.models, trained_once.record["version"]) | {"horizon_min": 11440}
    with (
        Store.read_only(trained_once.db) as store,
        pytest.raises(ValueError, match="対応していません"),
    ):
        version_series.build_series(
            store,
            meta,
            predict_config=small_config(),
            risk=RiskConfig(),
            fx_holidays=(),
            today=LATER_DAY,
        )


# {
#   "責務": {
#     "test_series_is_accepted_by_the_ledger": "版IDは台帳と一致し、書いたCSVを台帳が受け付ける"
#   },
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {
#     "trained_once": "pytestのfixture",
#     "result": "pytestのfixture",
#     "tmp_path": "pytestのfixture"
#   },
#   "戻り値": []
# }
def test_series_is_accepted_by_the_ledger(trained_once, result, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "promotion_register", SCRIPTS / "promotion_register.py"
    )
    register = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(register)
    path = tmp_path / "series.csv"
    version_series.write_csv(path, result.rows)
    with path.open(encoding="utf-8", newline="") as file:
        assert next(csv.reader(file)) == ["date", "yen"]
    meta = load_meta(trained_once.models, trained_once.record["version"])
    ledger = PromotionLedger(tmp_path / "ledger.jsonl")
    assert ledger.register_version("USD_JPY", design_of(meta)) == result.version
    ledger.register_series("USD_JPY", result.version, register.read_series(path), LATER_DAY)
    with pytest.raises(FileExistsError):
        version_series.write_csv(path, result.rows)


# {
#   "責務": {
#     "test_pooled_version_is_rebuilt_with_the_same_features": "まとめ学習の版も作れる"
#   },
#   "処理": ["列か補助の値を作って確かめる"],
#   "引数": {
#     "fx_db": "pytestのfixture",
#     "tmp_path": "pytestのfixture"
#   },
#   "戻り値": []
# }
def test_pooled_version_is_rebuilt_with_the_same_features(fx_db, tmp_path):
    with Store(fx_db) as store:
        records = train(
            store,
            small_config(pool_symbols=True),
            tmp_path / "models",
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic"],
            now_ms=END_MS,
            progress=lambda message: None,
        )
    pooled = Trained(fx_db, tmp_path / "models", records)
    meta = load_meta(pooled.models, pooled.record["version"])
    assert meta["others"] == []
    before = len(store_trials(pooled.db))
    assert build(pooled).rows
    # 列を作っても、試行の記録は増えない
    assert len(store_trials(pooled.db)) == before


# {
#   "責務": {"store_trials": "保存先の試行の記録を返す"},
#   "処理": ["読み取り専用で開いて読む"],
#   "引数": {"db": "保存先のファイル"},
#   "戻り値": {"trials": "試行の記録の一覧"}
# }
def store_trials(db):
    with Store.read_only(db) as store:
        return store.trials()


# {
#   "責務": {"test_old_version_keys": "後から足した項目が無い古い版も、既定値で補って同じ列になる"},
#   "処理": ["同じ版を、古い版の項目を消した版と全部ある版で列を作り、行が同じことを確かめる"],
#   "引数": {"trained_once": "学習の結果"},
#   "戻り値": []
# }
def test_version_without_label_barrier_builds_like_zero(trained_once):
    from predict_helpers import light_models

    trained = trained_once
    with light_models():
        expected = build(trained)
        meta = load_meta(trained.models, trained.record["version"])
        for key in OLD_VERSION_MISSING_KEYS:
            meta["config"].pop(key, None)
        with Store.read_only(trained.db) as store:
            actual = version_series.build_series(
                store,
                meta,
                predict_config=small_config(),
                risk=RiskConfig(min_confidence=0.51),
                fx_holidays=(),
                today=LATER_DAY,
            )
    assert actual.rows == expected.rows


# 実際の古い版(AUD_JPY 1440m)が持っていなかった項目。
# spread_percentile と calibration は、項目が無い版の学習時の値(90、isotonic)が既定と違うため、
# ここには入れず、test_keyless_version_builds_like_explicit_old_values で別に確かめる
OLD_VERSION_MISSING_KEYS = (
    "carry",
    "adopt_min_traded_day_ratio",
    "model_profile",
    "direction_floor_spreads",
    "event_blackout_min",
    "event_calendar",
    "event_kinds",
    "label_barrier",
    "pool_symbols",
)


# {
#   "責務": {
#     "test_keyless_defaults": "項目が無い古い版は、足された時の挙動(isotonic、90%)で補う"
#   },
#   "処理": ["項目を消した版の保存設定を作り、補われた値が学習時の値と一致することを確かめる"],
#   "引数": {"meta": "版の情報(テストで作る)"},
#   "戻り値": []
# }
def test_keyless_version_uses_the_method_it_was_trained_with():
    meta = {"config": {"delay_min": 0}}
    saved = version_series._saved_config(meta)
    assert saved["calibration"] == "isotonic"
    assert saved["spread_percentile"] == 90
    # 読込の既定は変えない(新しい版の既定は predict_config_defaults のまま)
    assert version_series.predict_config_defaults()["calibration"] == "platt"
    assert version_series.predict_config_defaults()["spread_percentile"] == 50


# {
#   "責務": {
#     "test_saved_values_are_kept": "保存に入っている値は、補いで上書きしない"
#   },
#   "処理": ["保存に値がある版で、その値がそのまま残ることを確かめる"],
#   "引数": {"meta": "版の情報(テストで作る)"},
#   "戻り値": []
# }
def test_saved_values_are_kept():
    meta = {"config": {"calibration": "platt", "spread_percentile": 50}}
    saved = version_series._saved_config(meta)
    assert saved["calibration"] == "platt"
    assert saved["spread_percentile"] == 50
    assert meta["config"] == {"calibration": "platt", "spread_percentile": 50}


# {
#   "責務": {
#     "test_keyless_builds_same": "項目を消した古い版は、isotonicと90%を明示した版と同じ列になる"
#   },
#   "処理": [
#     "同じ学習の版で、項目を消した版と、isotonicと90%を明示した版の列を作る",
#     "行が一致することを確かめる"
#   ],
#   "引数": {"trained_once": "学習の結果"},
#   "戻り値": []
# }
def test_keyless_version_builds_like_explicit_old_values(trained_once):
    from predict_helpers import light_models

    trained = trained_once
    with light_models():
        explicit = load_meta(trained.models, trained.record["version"])
        explicit["config"]["calibration"] = "isotonic"
        explicit["config"]["spread_percentile"] = 90
        keyless = load_meta(trained.models, trained.record["version"])
        keyless["config"].pop("calibration", None)
        keyless["config"].pop("spread_percentile", None)
        results = []
        for meta in (explicit, keyless):
            with Store.read_only(trained.db) as store:
                results.append(
                    version_series.build_series(
                        store,
                        meta,
                        predict_config=small_config(),
                        risk=RiskConfig(min_confidence=0.51),
                        fx_holidays=(),
                        today=LATER_DAY,
                    )
                )
    assert results[1].rows == results[0].rows
