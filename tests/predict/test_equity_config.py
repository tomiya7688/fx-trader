import re
from pathlib import Path

import pytest

from fx_trader.config import ConfigError, QualityStandard, load_config, quality_standard
from fx_trader.equities import trading_venue
from fx_trader.predict.config import (
    load_predict_config,
    one_way_cost_rate,
    periods_for,
    rate_of,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "config" / "default.toml"
PREDICT = ROOT / "config" / "predict.toml"


def test_quality_standard_is_per_source():
    config = load_config(DEFAULT)
    # 株式の1分足は、貯まった日数が20日以上、欠けは3%まで。FXと暗号資産は全体の基準
    assert quality_standard(config, "yahoo") == QualityStandard(20, 0.03)
    assert quality_standard(config, "gmo_fx") == QualityStandard(730, 0.01)
    assert quality_standard(config, "gmo_crypto") == QualityStandard(730, 0.01)


@pytest.mark.parametrize(
    "line",
    [
        "quality = { yahoo = { required_days = 0, max_missing_ratio = 0.03 } }",
        "quality = { yahoo = { required_days = 20, max_missing_ratio = 1.5 } }",
        "quality = { yahoo = { required_days = 20 } }",
        "quality = 5",
    ],
)
def test_bad_quality_tables_are_refused(tmp_path, line):
    text = re.sub(
        r"^quality = .*$", lambda _: line, DEFAULT.read_text(encoding="utf-8"), flags=re.M
    )
    path = tmp_path / "default.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_quality_table_is_optional(tmp_path):
    text = re.sub(r"^quality = .*$", "", DEFAULT.read_text(encoding="utf-8"), flags=re.M)
    path = tmp_path / "default.toml"
    path.write_text(text, encoding="utf-8")
    assert load_config(path).quality == {}


def test_predict_config_has_equity_tables():
    config = load_predict_config(PREDICT)
    assert config.min_units == 3
    assert config.assumed_spread_rates == {
        "yahoo_jp": 0.0003,
        "yahoo_us": 0.0002,
        "gmo_crypto": 0.0001,
    }
    assert config.periods["yahoo"] == {
        "train_days": 8,
        "calibrate_days": 2,
        "test_days": 3,
        "holdout_days": 5,
    }
    assert config.source_step_minutes["yahoo"] == {60: 5, 240: 5, 1440: 5}
    # 株式の間隔は、全部5分以上
    assert min(config.source_step_minutes["yahoo"].values()) >= 5


def test_periods_for_overrides_only_the_named_source():
    config = load_predict_config(PREDICT)
    assert periods_for(config, "gmo_fx") is config
    yahoo = periods_for(config, "yahoo")
    assert (yahoo.train_days, yahoo.calibrate_days, yahoo.test_days, yahoo.holdout_days) == (
        8,
        2,
        3,
        5,
    )
    # 取得元の表にない時間幅(1日後の11440)は、元の間隔のまま
    assert yahoo.step_minutes == {15: 5, 60: 5, 240: 5, 1440: 5, 11440: 60}
    # 元の設定は変わらない
    assert config.step_minutes[60] == 15 and config.train_days == 365


def write_predict(tmp_path, old, new):
    text = PREDICT.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("train_days = 8", "train_days = 0"),
        ("calibrate_days = 2\n", ""),
        ("yahoo_jp = 0.0003", "yahoo_jp = 1.5"),
        ('"60" = 5', '"60" = 0'),
        ('"60" = 5', '"sixty" = 5'),
        ("min_units = 3", "min_units = 0"),
    ],
)
def test_bad_equity_tables_are_refused(tmp_path, old, new):
    with pytest.raises(ConfigError):
        load_predict_config(write_predict(tmp_path, old, new))


def test_cost_rate_adds_the_fx_conversion_for_us_stocks_only():
    config = load_predict_config(PREDICT)
    assert one_way_cost_rate(config, "yahoo_jp") == pytest.approx(0.0005)
    assert one_way_cost_rate(config, "yahoo_us") == pytest.approx(0.00495 + 0.0017)
    assert one_way_cost_rate(config, "gmo_fx") == config.fee_rates["gmo_fx"]
    assert rate_of({"a": 0.1}, None, "a") == 0.1
    assert rate_of({"a": 0.1}, {"a": 0.2}, "a") == pytest.approx(0.3)


def test_trading_venue_maps_yahoo_symbols_to_the_market_venue():
    assert trading_venue("yahoo", "7203.T") == "yahoo_jp"
    assert trading_venue("yahoo", "SPY") == "yahoo_us"
    assert trading_venue("gmo_fx", "USD_JPY") == "gmo_fx"
    assert trading_venue("gmo_crypto", "BTC") == "gmo_crypto"
