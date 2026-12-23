import csv
import importlib.util
from dataclasses import replace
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
#   "責務": {"trading_config": "合成の価格で建玉が出るように、数量の単位を1にした設定を返す"},
#   "処理": ["学習の設定の数量の単位を、取引先の全銘柄で1にする"],
#   "引数": {},
#   "戻り値": {"config": "予測の設定"}
# }
def trading_config():
    config = small_config()
    return replace(config, portfolio=replace(config.portfolio, lot_sizes={"gmo_fx": {"*": 1.0}}))


# {
#   "責務": {"build": "学習した版の日次の列を、指定の保存先の価格で作る"},
#   "処理": ["版の情報を読み、保存先を読み取り専用で開いて列を作る"],
#   "引数": {"trained": "学習の結果", "db": "価格の保存先", "today": "今日の取引日の番号"},
#   "戻り値": {"result": "列の作成の結果"}
# }
def build(trained, db=None, today=LATER_DAY):
    meta = load_meta(trained.models, trained.record["version"])
    with Store.read_only(db or trained.db) as store:
        return version_series.build_series(
            store,
            meta,
            predict_config=trading_config(),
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


def test_trade_yen_matches_virtual_account(result):
    fee = small_config().fee_rates["gmo_fx"]
    for trade in result.trades:
        gross = trade.side * (trade.exit_price - trade.entry_price) * trade.units
        fees = fee * (trade.entry_price + trade.exit_price) * trade.units
        assert trade.yen == pytest.approx(gross - fees)


def test_one_position_at_a_time(result):
    for before, after in zip(result.trades, result.trades[1:], strict=False):
        assert after.entry_ms >= before.exit_ms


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


def test_today_cuts_the_data(trained_once, tmp_path):
    today = day_of(HOLDOUT_MS)
    original = build(trained_once, today=today)
    altered = tmp_path / "altered.sqlite3"
    make_fx_db(altered, alter_from_ms=version_series.day_start_ms(today))
    assert build(trained_once, altered, today=today).rows == original.rows
    assert original.rows[-1][0] < today


def test_cutoff_never_reaches_reserved_days():
    later = day_of_date(date(2027, 1, 1))
    cutoff = version_series.cutoff_ms({"holdout_start": 2**62}, later)
    assert day_of(cutoff) == HOLDOUT_FIRST_DAY
    assert day_of(cutoff - 1) == HOLDOUT_FIRST_DAY - 1


def test_day_horizon_is_refused(trained_once):
    meta = load_meta(trained_once.models, trained_once.record["version"]) | {"horizon_min": 11440}
    with (
        Store.read_only(trained_once.db) as store,
        pytest.raises(ValueError, match="対応していません"),
    ):
        version_series.build_series(
            store,
            meta,
            predict_config=trading_config(),
            risk=RiskConfig(),
            fx_holidays=(),
            today=LATER_DAY,
        )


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


def test_pooled_version_is_rebuilt_with_the_same_features(trained_once, tmp_path):
    with Store(trained_once.db) as store:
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
    pooled = Trained(trained_once.db, tmp_path / "models", records)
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
