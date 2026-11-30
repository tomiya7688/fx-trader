import re
from pathlib import Path

import pytest

from fx_trader.config import ConfigError
from fx_trader.predict.config import load_predict_config

REAL = Path(__file__).resolve().parents[2] / "config" / "predict.toml"


def test_default_values():
    config = load_predict_config(REAL)
    assert config.horizons == (15, 60, 240, 1440)
    assert config.step_minutes == {15: 5, 60: 15, 240: 30, 1440: 60}
    assert config.threshold == 0.55
    assert not hasattr(config, "entry_confidence")
    assert config.delay_min == 1
    assert config.atr_multiple == 2.0
    assert config.slippage_spreads == 0.5
    assert config.fee_rates == {
        "gmo_fx": 0.00002,
        "fxcm": 0.00002,
        "histdata": 0.00002,
        "gmo_crypto": 0.0005,
        "bitflyer": 0.0015,
        "yahoo_jp": 0.0005,
        "yahoo_us": 0.00495,
    }
    assert config.train_days == 365
    assert config.calibrate_days == 30
    assert config.test_days == 30
    assert config.holdout_days == 90
    assert config.adopt_win_day_ratio == 0.8
    assert config.feature_groups == ("trend", "levels", "round", "session", "events")
    assert config.groups == (
        ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD"),
        ("BTC", "ETH"),
        ("BTC_JPY", "ETH_JPY"),
    )


def test_portfolio_values():
    portfolio = load_predict_config(REAL).portfolio
    assert portfolio.budget_yen == 100000
    assert (portfolio.trade_risk_share, portfolio.open_risk_share) == (0.02, 0.06)
    assert (portfolio.symbol_share, portfolio.group_share) == (0.4, 0.6)
    assert portfolio.daily_loss_share == 0.1
    assert portfolio.limit_minutes == 5
    assert portfolio.take_profit_atr == (0.0, 1.5, 3.0)
    assert portfolio.hour_min_trades == 20
    assert portfolio.select_share == 0.667
    assert (portfolio.max_candidates, portfolio.max_selected) == (40, 20)
    # 暗号資産のグループは取引先で決めるので、設定にはFXの組だけを置く
    assert portfolio.money_groups == (("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"),)
    assert portfolio.confirm_min_days == 60
    assert (portfolio.kelly_fraction, portfolio.kelly_shrink_trades) == (0.25, 100)
    assert portfolio.lot_sizes["gmo_fx"] == {"*": 100}
    assert portfolio.lot_sizes["gmo_crypto"]["BTC"] == 0.00001
    assert portfolio.lot_sizes["bitflyer"]["FX_BTC_JPY"] == 0.001
    assert portfolio.research_budget_yen == 1000000
    assert portfolio.research_leverage == {"fx": 3, "crypto_margin": 2, "crypto_spot": 1}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("horizons = [15, 60, 240, 1440]", "horizons = []"),
        ("horizons = [15, 60, 240, 1440]", "horizons = [15, 15]"),
        ("horizons = [15, 60, 240, 1440]", "horizons = [15, 60, 240, 30]"),
        ('"60" = 15', '"60" = 0'),
        ('"60" = 15', '"x" = 15'),
        ("threshold = 0.55", "threshold = 0.4"),
        ("threshold = 0.55", "threshold = nan"),
        # 建てる自信の下限は使わなくなったので、知らない項目になる
        ("threshold = 0.55", "threshold = 0.55\nentry_confidence = 0.58"),
        ("delay_min = 1", "delay_min = -1"),
        ("delay_min = 1", "delay_min = 1.5"),
        ("atr_multiple = 2.0", "atr_multiple = inf"),
        ("atr_multiple = 2.0", "atr_multiple = 0"),
        ("slippage_spreads = 0.5", "slippage_spreads = -0.1"),
        ("bitflyer = 0.0015", "bitflyer = 1.0"),
        ("bitflyer = 0.0015", 'bitflyer = "x"'),
        ("train_days = 365", "train_days = 0"),
        ("holdout_days = 90", "holdout_days = true"),
        ("holdout_days = 90", ""),
        ("holdout_days = 90", "holdout_days = 90\nunknown = 1"),
        ("holdout_days = 90", "holdout_days = ="),
        ("adopt_win_day_ratio = 0.8", "adopt_win_day_ratio = 0"),
        ("adopt_win_day_ratio = 0.8", "adopt_win_day_ratio = -0.1"),
        ("adopt_win_day_ratio = 0.8", "adopt_win_day_ratio = 1.01"),
        ("adopt_win_day_ratio = 0.8", "adopt_win_day_ratio = nan"),
        ("adopt_win_day_ratio = 0.8", "adopt_win_day_ratio = true"),
        ("adopt_win_day_ratio = 0.8", 'adopt_win_day_ratio = "x"'),
        ("adopt_win_day_ratio = 0.8", ""),
        ('["BTC", "ETH"],', "[],"),
        ('["BTC", "ETH"],', '["BTC", ""],'),
        ('["BTC", "ETH"],', '["BTC", 1],'),
        ('["BTC", "ETH"],', '"BTC",'),
        ('["BTC", "ETH"],', '["BTC", "BTC"],'),
        ('["BTC", "ETH"],', '["BTC", "USD_JPY"],'),
        ("budget_yen = 100000", "budget_yen = 0"),
        ("trade_risk_share = 0.02", "trade_risk_share = 1.5"),
        ("open_risk_share = 0.06", "open_risk_share = 0"),
        ("limit_minutes = 5", "limit_minutes = 0"),
        ("take_profit_atr = [0, 1.5, 3.0]", "take_profit_atr = []"),
        ("take_profit_atr = [0, 1.5, 3.0]", "take_profit_atr = [0, -1.5]"),
        ("take_profit_atr = [0, 1.5, 3.0]", "take_profit_atr = [0, 0.0]"),
        ("hour_min_trades = 20", "hour_min_trades = 2.5"),
        ("select_share = 0.667", "select_share = 1"),
        ("max_candidates = 40", "max_candidates = 0"),
        ("max_candidates = 40", ""),
        ("max_selected = 20", "max_selected = 1.5"),
        ("confirm_min_days = 60", "confirm_min_days = 0"),
        ("confirm_min_days = 60", "confirm_min_days = 1.5"),
        ("confirm_min_days = 60", ""),
        ("kelly_fraction = 0.25", "kelly_fraction = 0"),
        ("kelly_shrink_trades = 100", "kelly_shrink_trades = -1"),
        ("research_budget_yen = 1000000", "research_budget_yen = -1"),
        ("crypto_spot = 1", "crypto_spot = 0.5"),
        ("crypto_spot = 1", ""),
        ('gmo_fx = { "*" = 100 }', 'gmo_fx = { "*" = 0 }'),
        ('["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"],', '["USD_JPY", "USD_JPY"],'),
        ("group_share = 0.6", "group_share = 0.6\nunknown = 1"),
    ],
)
def test_rejects_bad_values(tmp_path, old, new):
    text = REAL.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_predict_config(path)


def test_win_day_ratio_allows_one(tmp_path):
    text = REAL.read_text(encoding="utf-8")
    assert "adopt_win_day_ratio = 0.8" in text
    path = tmp_path / "predict.toml"
    path.write_text(
        text.replace("adopt_win_day_ratio = 0.8", "adopt_win_day_ratio = 1"), encoding="utf-8"
    )
    ratio = load_predict_config(path).adopt_win_day_ratio
    assert ratio == 1.0
    assert type(ratio) is float


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_predict_config(tmp_path / "none.toml")


def test_config_points_to_the_current_design():
    first = REAL.read_text(encoding="utf-8").splitlines()[0]
    root = REAL.parents[1]
    names = re.findall(r"docs/[A-Za-z0-9_/.-]+[.]md", first)
    assert names == [
        "docs/features/prediction-entry.md",
        "docs/plans/2026-11-28-prediction-entry.md",
    ]
    assert all((root / name).is_file() for name in names)
    assert "未承認" not in first


def write_horizons(tmp_path, horizons, steps):
    text = REAL.read_text(encoding="utf-8")
    start, end = text.index("horizons = ["), text.index("threshold = ")
    text = text[:start] + f"horizons = {horizons}\n" + text[end:]
    start, end = text.index("[step_minutes]"), text.index("# 取得元ごとの、1回の約定")
    table = "".join(f'"{key}" = {value}\n' for key, value in steps.items())
    text = text[:start] + f"[step_minutes]\n{table}\n" + text[end:]
    path = tmp_path / "predict.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("horizon", [1201, 1439, 1441])
def test_config_rejects_long_horizon(tmp_path, horizon):
    path = write_horizons(tmp_path, [15, horizon], {15: 5, horizon: 30})
    with pytest.raises(ConfigError, match="horizons"):
        load_predict_config(path)


def test_config_accepts_longest_horizons(tmp_path):
    path = write_horizons(tmp_path, [1, 1200, 1440], {1: 1, 1200: 30, 1440: 60})
    assert load_predict_config(path).horizons == (1, 1200, 1440)


def test_feature_groups_may_be_empty_or_omitted(tmp_path):
    text = REAL.read_text(encoding="utf-8")
    old = 'feature_groups = ["trend", "levels", "round", "session", "events"]'
    assert old in text
    for replaced in ("feature_groups = []", ""):
        path = tmp_path / "predict.toml"
        path.write_text(text.replace(old, replaced), encoding="utf-8")
        assert load_predict_config(path).feature_groups == ()


@pytest.mark.parametrize("value", ['["nope"]', '["trend", "trend"]', '"trend"', "[1]"])
def test_rejects_bad_feature_groups(tmp_path, value):
    text = REAL.read_text(encoding="utf-8")
    old = 'feature_groups = ["trend", "levels", "round", "session", "events"]'
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, f"feature_groups = {value}"), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_predict_config(path)


def test_equity_costs_lots_and_sessions():
    from fx_trader.predict.config import one_way_cost_rate
    from fx_trader.predict.portfolio import lot_for

    config = load_predict_config(REAL)
    assert config.fee_rates["yahoo_jp"] == 0.0005
    assert config.fee_rates["yahoo_us"] == 0.00495
    # 為替費用は米国株だけ。片道の費用は手数料に足す
    assert config.fx_conversion_rates == {"yahoo_us": 0.0017}
    assert one_way_cost_rate(config, "yahoo_jp") == 0.0005
    assert one_way_cost_rate(config, "yahoo_us") == pytest.approx(0.00665)
    assert one_way_cost_rate(config, "gmo_fx") == 0.00002
    # 日本株は100株、米国株は1株
    assert lot_for(config, "yahoo_jp", "7203.T") == 100
    assert lot_for(config, "yahoo_us", "SPY") == 1
    assert set(config.sessions) == {"yahoo_jp", "yahoo_us"}
    assert config.sessions["yahoo_jp"] == {
        "no_entry_open_min": 5,
        "close_all_before_close_min": 10,
        "eod_min_remaining_min": 60,
    }


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("eod_min_remaining_min = 60  # 当日の終わりまでの予想に必要な、全決済までの分", ""),
        ("[sessions.yahoo_jp]", "[sessions.gmo_fx]"),
        ("close_all_before_close_min = 10", "close_all_before_close_min = 0"),
        ("no_entry_open_min = 5", "no_entry_open_min = -1"),
        ("yahoo_us = 0.0017", "yahoo_us = 1.5"),
        ("yahoo_us = 0.0017", "gmo_x = 0.0017"),
    ],
)
def test_rejects_bad_equity_values(tmp_path, old, new):
    text = REAL.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_predict_config(path)


def test_edge_margin_default_override_and_reject(tmp_path):
    text = REAL.read_text(encoding="utf-8")
    assert load_predict_config(REAL).edge_margin == 1.0
    old = "edge_margin = 1.0"
    assert old in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, ""), encoding="utf-8")
    assert load_predict_config(path).edge_margin == 1.0
    path.write_text(text.replace(old, "edge_margin = 2.5"), encoding="utf-8")
    assert load_predict_config(path).edge_margin == 2.5
    for bad in ("0.5", "-1", '"x"'):
        path.write_text(text.replace(old, f"edge_margin = {bad}"), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_predict_config(path)
