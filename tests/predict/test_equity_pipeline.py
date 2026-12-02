from dataclasses import replace

import numpy as np
import pytest
from equity_data import (
    END_MS,
    NOW_MS,
    data_config,
    equity_bars,
    equity_config,
    exchanges,
    make_equity_db,
    usd_jpy_bars,
)
from predict_helpers import light_models

from fx_trader.config import QualityStandard
from fx_trader.models import MINUTE_MS
from fx_trader.predict.evaluate import _quality_mark, train
from fx_trader.predict.portfolio import (
    candidates,
    equity_eligibility,
    load_prices,
    run_portfolio,
)
from fx_trader.predict.registry import load_meta, load_signals, predict_latest
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")


def run_train(store, root, symbol, config=None, **changes):
    arguments = {
        "symbol": symbol,
        "horizon_min": 15,
        "source": "yahoo",
        "methods": ["logistic"],
        "now_ms": NOW_MS,
        "progress": lambda message: None,
        "data_config": data_config(),
    }
    return train(store, config or equity_config(), root, **(arguments | changes))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("equity")
    db = folder / "equity.sqlite3"
    make_equity_db(db)
    root = folder / "models"
    # モジュール単位の部品は、関数単位のlight_trainingより先に作られるので、ここで軽くする
    with light_models(), Store(db) as store:
        records = {name: run_train(store, root, name) for name in ("SPY", "NVDA")}
    return db, root, records


def test_training_runs_on_synthetic_equity_bars(trained):
    _, root, records = trained
    for items in records.values():
        assert [item["status"] for item in items] == ["ok"] * 3, items[0].get("reason")
        for item in items:
            # 取得元はyahoo、費用と規則は市場の取引先名で決まる
            assert item["source"] == "yahoo"
            assert item["trading_venue"] == "yahoo_us"
            assert item["input"]["source"] == "yahoo"
            # 日数は設定の取得元別の値になる
            assert item["config"]["train_days"] == 6
            results = item["results"]
            assert results["rows"] > 0 and results["labelled_rows"] > 0
            meta = load_meta(root, item["version"])
            assert meta["trading_venue"] == "yahoo_us" and meta["signals"] is True
            arrays = load_signals(root, item["version"])
            assert len(arrays["ts_ms"]) > 0
            # 合図の時刻は、市場が開いていて、全決済(引けの10分前)の前
            us = exchanges()["us"]
            assert us.is_open(arrays["ts_ms"]).all()


def test_quality_mark_is_not_reference_when_the_standard_is_met(trained):
    _, _, records = trained
    quality = records["SPY"][0]["quality"]
    assert quality["required_days"] == 20 and quality["max_missing_ratio"] == 0.03
    assert quality["eligible"] is True and quality["reference"] is False
    assert records["SPY"][0]["reference"] is False


def test_history_below_the_standard_trains_as_reference(tmp_path):
    db = tmp_path / "short.sqlite3"
    make_equity_db(db)
    # 36日分の足は、基準を60日にすれば届かない。学習は続け、参考の印を残す
    strict = replace(data_config(), quality={"yahoo": QualityStandard(60, 0.03)})
    with Store(db) as store:
        records = run_train(store, tmp_path / "models", "SPY", data_config=strict)
    assert [item["status"] for item in records] == ["ok"] * 3, records[0].get("reason")
    for item in records:
        assert item["reference"] is True
        assert item["quality"]["eligible"] is False and item["quality"]["required_days"] == 60
        assert any("期間が足りません" in text for text in item["quality"]["reasons"])
        assert load_meta(tmp_path / "models", item["version"])["reference"] is True


def test_missing_bars_above_the_limit_mark_reference_and_looser_limit_does_not(tmp_path):
    db = tmp_path / "gaps.sqlite3"
    bars = equity_bars("SPY", exchanges()["us"], 20.0, 1)
    # 10本に1本の足がない
    kept = [bar for number, bar in enumerate(bars) if number % 10]
    with Store(db) as store:
        store.upsert_bars(kept)
        found = _quality_mark(store, data_config(), exchanges(), "yahoo", "SPY", NOW_MS)
        loose = replace(data_config(), quality={"yahoo": QualityStandard(20, 0.2)})
        passed = _quality_mark(store, loose, exchanges(), "yahoo", "SPY", NOW_MS)
        none = _quality_mark(store, None, exchanges(), "yahoo", "SPY", NOW_MS)
    assert found["reference"] is True and found["missing_ratio"] == pytest.approx(0.1, abs=0.01)
    assert any("欠けが" in text for text in found["reasons"])
    assert passed["reference"] is False
    assert none is None


def test_equity_horizon_below_the_floor_is_refused(tmp_path):
    db = tmp_path / "floor.sqlite3"
    make_equity_db(db)
    config = equity_config()
    config = replace(
        config, horizons=(5, *config.horizons), step_minutes={5: 5, **config.step_minutes}
    )
    with Store(db) as store:
        records = run_train(store, tmp_path / "models", "SPY", config, horizon_min=5)
    assert records[0]["status"] == "failed"
    assert "15分以上" in records[0]["reason"]


def test_predict_latest_uses_the_equity_rule(trained):
    db, root, records = trained
    version = records["SPY"][0]["version"]
    with Store(db) as store:
        # 取引所がなければ、株式の版は予測できない
        with pytest.raises(ValueError, match="取引所"):
            predict_latest(store, root, version, END_MS - 3 * 3_600_000)
        # 金曜の午後の時刻は、予測の行がある場合も窓の外の場合もある。例外にならない
        predict_latest(store, root, version, END_MS - 3 * 3_600_000, exchanges())


def test_candidates_carry_the_equity_rule_and_venue(trained):
    db, root, _ = trained
    with Store(db) as store:
        found = candidates(store, root, "yahoo", exchanges=exchanges())
        rejected = []
        assert candidates(store, root, "yahoo", rejected=rejected) == []
    assert len(found) == 6 and len(rejected) == 6
    assert "取引所" in rejected[0]["reason"]
    for item in found:
        assert item.trade_venue == "yahoo_us" and item.rule.exchange is not None
        assert item.reference is False


def prices_of(store, found, config):
    first = min(int(item.signals["ts_ms"].min()) for item in found)
    split = max(item.holdout_ms for item in found) - 1
    assert first < split
    return load_prices(store, found, config, split_ms=split)


def test_expensive_stock_is_excluded_but_statistics_remain(trained):
    db, root, records = trained
    config = equity_config()
    with Store(db) as store:
        found = candidates(store, root, "yahoo", exchanges=exchanges())
        prices = prices_of(store, found, config)
        by_symbol = {}
        for item in found:
            by_symbol.setdefault(item.symbol, equity_eligibility(item, prices, config))
        # 約20ドルのSPYは、1株が約3000円で、予算に収まる。約1500ドルのNVDAは、1株が約22万円
        assert by_symbol["SPY"].eligible and by_symbol["SPY"].units >= config.min_units
        assert not by_symbol["NVDA"].eligible and by_symbol["NVDA"].reason == "budget"
        # 学習の統計は、除外された銘柄でも残っている
        assert all(item["results"]["rows"] > 0 for item in records["NVDA"])
        record = run_portfolio(
            store, root, config, "yahoo", NOW_MS, progress=lambda _: None, exchanges=exchanges()
        )
    rows = {(row["symbol"], row["status"]) for row in record["candidates"]}
    assert ("NVDA", "excluded") in rows
    assert not any(symbol == "NVDA" and status != "excluded" for symbol, status in rows)
    excluded = [row for row in record["candidates"] if row["status"] == "excluded"]
    assert {row["reason"] for row in excluded} == {"除外(理由: 予算)"}
    assert all(row["exclusion"] == "budget" for row in excluded)
    # 安い銘柄は、除外されずに組み合わせの候補に進む
    assert ("SPY", "excluded") not in rows


def test_eligibility_returns_when_the_price_falls(trained):
    db, root, _ = trained
    config = equity_config()
    with Store(db) as store:
        found = [
            item
            for item in candidates(store, root, "yahoo", exchanges=exchanges())
            if item.symbol == "NVDA"
        ]
        prices = prices_of(store, found, config)
    item = found[0]
    assert not equity_eligibility(item, prices, config).eligible
    # 価格と損切りの幅と費用が、1/60になれば、1単位が予算に収まり、単位数も足りる
    scale = 1 / 60
    cheap_prices = {
        key: replace(series, close=series.close * scale, open=series.open * scale)
        if key.startswith("yahoo:")
        else series
        for key, series in prices.items()
    }
    signals = {
        name: (value * scale if name in ("stop_width", "cost") else value)
        for name, value in item.signals.items()
    }
    cheap = replace(item, signals=signals)
    result = equity_eligibility(cheap, cheap_prices, config)
    assert result.eligible and result.units >= config.min_units
    # 予算が小さければ、同じ価格でも外れる
    small = replace(config, portfolio=replace(config.portfolio, budget_yen=10_000))
    assert not equity_eligibility(cheap, cheap_prices, small).eligible


def test_fx_conversion_uses_gmo_fx_usd_jpy(trained):
    db, root, _ = trained
    config = equity_config()
    with Store(db) as store:
        found = candidates(store, root, "yahoo", exchanges=exchanges())
        prices = prices_of(store, found, config)
    assert "gmo_fx:USD_JPY" in prices
    spy = next(item for item in found if item.symbol == "SPY")
    result = equity_eligibility(spy, prices, config)
    # 1株は約20ドル×約150円。為替の価格を使うので、3000円に近い
    assert result.unit_margin_yen == pytest.approx(20 * 150, rel=0.05)
    # 費用は、米国株の手数料に為替費用を足した割合
    from fx_trader.predict.config import one_way_cost_rate

    assert one_way_cost_rate(config, "yahoo_us") == pytest.approx(0.00495 + 0.0017)


def test_usd_jpy_bars_cover_all_minutes():
    bars = usd_jpy_bars(END_MS - 10 * MINUTE_MS, END_MS)
    assert len(bars) == 20 and np.isfinite([float(bar.close) for bar in bars]).all()


def test_japanese_stock_with_a_lunch_break_trains_and_signals_avoid_it(tmp_path):
    db = tmp_path / "jp.sqlite3"
    jpx = exchanges()["jpx"]
    with Store(db) as store:
        store.upsert_bars(equity_bars("1306.T", jpx, 150.0, 3))
        found = {
            horizon: run_train(store, tmp_path / "models", "1306.T", horizon_min=horizon)
            for horizon in (15, 60, 1440)
        }
    for horizon, records in found.items():
        assert [item["status"] for item in records] == ["ok"] * 3, records[0].get("reason")
        # 時間幅60分と当日の終わりは、取得元別の間隔(5分)で予想する
        assert records[0]["trading_venue"] == "yahoo_jp"
        assert load_meta(tmp_path / "models", records[0]["version"])["step_min"] == 5
        assert records[0]["config"]["step_minutes"][str(horizon)] == 5
        arrays = load_signals(tmp_path / "models", records[0]["version"])
        # 合図の時刻は予測の時刻(足の終わり)。次の足が始まる時刻に、市場が開いている
        assert jpx.is_open(arrays["ts_ms"]).all()


def test_stock_horizon_of_240_minutes_has_no_prediction_times(tmp_path):
    db = tmp_path / "jp240.sqlite3"
    with Store(db) as store:
        store.upsert_bars(equity_bars("1306.T", exchanges()["jpx"], 150.0, 3))
        records = run_train(store, tmp_path / "models", "1306.T", horizon_min=240)
    # 立会が短く、特徴がそろう午後の時刻には、4時間が残らない。失敗として記録される
    assert records[0]["status"] == "failed"
    assert "特徴を作れる予測の時刻がありません" in records[0]["reason"]
    assert records[0]["reference"] is False
