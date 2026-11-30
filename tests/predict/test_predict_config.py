import re
from pathlib import Path

import pytest

from fx_trader.config import ConfigError
from fx_trader.predict.config import OrchestrationConfig, load_predict_config

REAL = Path(__file__).resolve().parents[2] / "config" / "predict.toml"
GROUPS = 'feature_groups = ["trend", "levels", "round", "events"]'


# {
#   "責務": {"test_default_values": "実際の設定ファイルの値を確かめる"},
#   "処理": ["読み込んで値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_default_values():
    config = load_predict_config(REAL)
    assert config.horizons == (15, 60, 240, 1440, 11440)
    assert config.step_minutes == {15: 5, 60: 15, 240: 30, 1440: 60, 11440: 60}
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
    assert config.feature_groups == ("trend", "levels", "round", "events")
    assert config.groups == (
        ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD"),
        ("BTC", "ETH"),
        ("BTC_JPY", "ETH_JPY"),
    )


def test_orchestration_values():
    values = load_predict_config(REAL).orchestration
    assert values == OrchestrationConfig()
    assert (values.half_life_days, values.shrink_rows, values.min_expert_rows) == (20.0, 100, 30)
    assert (values.adx_trend, values.vol_days, values.refit_days) == (25.0, 20, 7)
    assert (values.indicator_bins, values.history_days, values.pbo_max) == (5, 100, 0.5)
    assert (values.learned_min_rows, values.ridge_alpha, values.meta_min_rows) == (500, 10.0, 300)
    assert values.meta_thresholds == (0.5, 0.55, 0.6)
    assert (values.tier_edges, values.tier_z) == ((1.0, 1.5, 2.0, 3.0), 1.645)
    assert (values.max_tier_backtest, values.pbo_blocks, values.pbo_min_days) == (4, 16, 64)
    assert (values.max_cells, values.time_limit_minutes) == (20_000_000, 240)
    assert (values.min_effective_rows, values.std_floor_r) == (10, 0.25)
    assert values.cot_path == "data/external/cot.csv"
    assert values.cot_delays == (
        ("2013-10-01", "2013-11-05", "2013-11-12"),
        ("2018-12-18", "2019-03-05", "2019-03-12"),
        ("2023-01-31", "2023-03-14", "2023-03-28"),
        ("2025-09-30", "2025-12-16", "2025-12-30"),
    )
    assert values.cot_max_age_days == 21
    assert values.rating_timeframe_min == {15: 5, 60: 15, 240: 60, 1440: 60, 11440: 60}
    assert (values.analog_source, values.analog_window) == ("fxcm", 40)
    assert (values.analog_neighbors, values.analog_library_step_min) == (100, 30)
    assert values.extra_experts == ("analog", "rating", "cot")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("half_life_days = 20", "half_life_days = 0"),
        ("min_effective_rows = 10", "min_effective_rows = 0"),
        ("std_floor_r = 0.25", "std_floor_r = 0"),
        ("shrink_rows = 100", "shrink_rows = -1"),
        ("min_expert_rows = 30", "min_expert_rows = 0"),
        ("adx_trend = 25", "adx_trend = -1"),
        ("vol_days = 20", "vol_days = 0"),
        ("refit_days = 7", "refit_days = 0.5"),
        ("indicator_bins = 5", "indicator_bins = 1"),
        ("history_days = 100", "history_days = -1"),
        ("pbo_max = 0.5", "pbo_max = 1.5"),
        ("learned_min_rows = 500", "learned_min_rows = 0"),
        ("ridge_alpha = 10", "ridge_alpha = 0"),
        ("meta_min_rows = 300", "meta_min_rows = 0"),
        ("meta_thresholds = [0.5, 0.55, 0.6]", "meta_thresholds = []"),
        ("meta_thresholds = [0.5, 0.55, 0.6]", "meta_thresholds = [0.6, 0.5]"),
        ("meta_thresholds = [0.5, 0.55, 0.6]", "meta_thresholds = [1.0]"),
        ("tier_edges = [1.0, 1.5, 2.0, 3.0]", "tier_edges = [1.0, 1.0]"),
        ("tier_edges = [1.0, 1.5, 2.0, 3.0]", "tier_edges = [0.0, 1.0]"),
        ("tier_z = 1.645", "tier_z = 0"),
        ("max_tier_backtest = 4", "max_tier_backtest = 3"),
        ("pbo_blocks = 16", "pbo_blocks = 15"),
        ("pbo_min_days = 64", "pbo_min_days = 8"),
        ("max_cells = 20000000", "max_cells = 0"),
        ("time_limit_minutes = 240", "time_limit_minutes = 0"),
        ("time_limit_minutes = 240", "unknown = 240"),
        ("time_limit_minutes = 240", ""),
        ("[orchestration]", "[orchestration_other]"),
        ('cot_path = "data/external/cot.csv"', 'cot_path = ""'),
        ('cot_path = "data/external/cot.csv"', "cot_path = 1"),
        ('cot_path = "data/external/cot.csv"', ""),
        ('["2013-10-01", "2013-11-05", "2013-11-12"]', '["2013-10-01", "2013-11-05"]'),
        ('["2013-10-01", "2013-11-05", "2013-11-12"]', '"2013-10-01"'),
        ('"2013-11-12"', '"2013-13-12"'),
        ('"2013-11-12"', '"20131112"'),
        ('"2013-11-12"', "2013-11-12"),
        ('"2013-10-01"', '"2013-12-01"'),
        ("cot_max_age_days = 21", "cot_max_age_days = 0"),
        ("cot_max_age_days = 21", "cot_max_age_days = 1.5"),
        ("cot_max_age_days = 21", ""),
        ('analog_source = "fxcm"', 'analog_source = ""'),
        ('analog_source = "fxcm"', "analog_source = 1"),
        ('analog_source = "fxcm"', ""),
        ("analog_window = 40", "analog_window = 1"),
        ("analog_window = 40", "analog_window = 40.5"),
        ("analog_window = 40", ""),
        ("analog_neighbors = 100", "analog_neighbors = 0"),
        ("analog_neighbors = 100", ""),
        ("analog_library_step_min = 30", "analog_library_step_min = 0"),
        ("analog_library_step_min = 30", ""),
        # 240の行は、足の長さの表だけが60
        ('"240" = 60', '"240" = 0'),
        ('"240" = 60', '"240" = 5.5'),
        ('"240" = 60', '"0" = 60'),
        ('"240" = 60', '"0240" = 60'),
        ('"240" = 60', "slow = 60"),
        ("[orchestration.rating_timeframe_min]", "[orchestration.other]"),
        ('extra_experts = ["analog", "rating", "cot"]', 'extra_experts = ["analog", "news"]'),
        ('extra_experts = ["analog", "rating", "cot"]', 'extra_experts = ["rating", "rating"]'),
        ('extra_experts = ["analog", "rating", "cot"]', 'extra_experts = "rating"'),
        ('extra_experts = ["analog", "rating", "cot"]', "extra_experts = [1]"),
        ('extra_experts = ["analog", "rating", "cot"]', ""),
    ],
)
def test_rejects_bad_orchestration_values(tmp_path, old, new):
    text = REAL.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_predict_config(path)


# {
#   "責務": {
#     "test_rejects_empty_rating_timeframes":
#       "足の長さの表が空か表でない設定を断ることを確認する"
#   },
#   "処理": ["表の中身を消すか値に置き換えて、読み込みが失敗することを調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "replacement": "表の代わりの内容"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "replacement",
    ["[orchestration.rating_timeframe_min]" + chr(10), "rating_timeframe_min = 5" + chr(10)],
)
def test_rejects_empty_rating_timeframes(tmp_path, replacement):
    text = REAL.read_text(encoding="utf-8")
    head, found, _ = text.partition("[orchestration.rating_timeframe_min]")
    # 足の長さの表は、設定の最後に置く
    assert found
    path = tmp_path / "predict.toml"
    path.write_text(head + replacement, encoding="utf-8")
    with pytest.raises(ConfigError, match="rating_timeframe_min"):
        load_predict_config(path)


# {
#   "責務": {"test_research_leverage_only_tier_steps": "研究の倍率を段階の値に限ることを確認する"},
#   "処理": ["段階にない値と、確認が必要な8倍を設定して、読み込みが失敗することを調べる"],
#   "引数": {"old": "置き換える行", "new": "新しい行"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("fx = 2", "fx = 3"),
        ("fx = 2", "fx = 8"),
        ("fx = 2", "fx = 2.5"),
        ("fx = 2", "fx = 25"),
        ("crypto_margin = 2", "crypto_margin = 4"),
        ("crypto_margin = 2", "crypto_margin = 1.5"),
        ("crypto_spot = 1", "crypto_spot = 2"),
    ],
)
def test_research_leverage_only_tier_steps(tmp_path, old, new):
    text = REAL.read_text(encoding="utf-8")
    assert text.count(f"\n{old}\n") == 1
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(f"\n{old}\n", f"\n{new}\n"), encoding="utf-8")
    with pytest.raises(ConfigError, match="research_leverage"):
        load_predict_config(path)


# {
#   "責務": {
#     "test_research_leverage_accepts_tier_steps": "段階の値の研究の倍率を読み込めることを確認する"
#   },
#   "処理": ["値を置き換えて読み込む"],
#   "引数": {
#     "tmp_path": "テストの入力",
#     "old": "テストの入力",
#     "new": "テストの入力",
#     "name": "テストの入力",
#     "value": "テストの入力"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("old", "new", "name", "value"),
    [
        ("fx = 2", "fx = 1", "fx", 1),
        ("fx = 2", "fx = 4", "fx", 4),
        ("crypto_margin = 2", "crypto_margin = 1", "crypto_margin", 1),
    ],
)
def test_research_leverage_accepts_tier_steps(tmp_path, old, new, name, value):
    text = REAL.read_text(encoding="utf-8")
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(f"\n{old}\n", f"\n{new}\n"), encoding="utf-8")
    assert load_predict_config(path).portfolio.research_leverage[name] == value


def test_portfolio_values():
    portfolio = load_predict_config(REAL).portfolio
    assert portfolio.budget_yen == 100000
    assert (portfolio.trade_risk_share, portfolio.open_risk_share) == (0.02, 0.06)
    assert (portfolio.symbol_share, portfolio.group_share) == (0.4, 0.6)
    assert portfolio.daily_loss_share == 0.1
    assert portfolio.limit_minutes == 5
    assert portfolio.take_profit_atr == (0.0, 1.5, 3.0)
    assert portfolio.trail_start_atr == (1.0, 2.0)
    assert portfolio.trail_gap_atr == (0.5, 1.0)
    assert portfolio.position_mode == "symbol"
    carry = portfolio.carry
    assert (carry.verified, carry.triple_weekday) == (False, 3)
    assert carry.pay_rate["USD_JPY"] == {"buy": 0.0, "sell": 0.0003}
    assert carry.pay_rate["EUR_USD"] == {"buy": 0.0003, "sell": 0.0}
    assert carry.pay_rate["crypto_margin"] == {"buy": 0.0004, "sell": 0.0004}
    assert carry.pay_rate["crypto_spot"] == {"buy": 0.0, "sell": 0.0}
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
    assert portfolio.research_leverage == {"fx": 2, "crypto_margin": 2, "crypto_spot": 1}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("horizons = [15, 60, 240, 1440, 11440]", "horizons = []"),
        ("horizons = [15, 60, 240, 1440, 11440]", "horizons = [15, 15]"),
        ("horizons = [15, 60, 240, 1440, 11440]", "horizons = [15, 60, 240, 30]"),
        # 次の行まで指定して、予測の間隔の表の行にする
        ('"60" = 15\n"240" = 30', '"60" = 0\n"240" = 30'),
        ('"60" = 15\n"240" = 30', '"x" = 15\n"240" = 30'),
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
        ("trail_start_atr = [1.0, 2.0]", "trail_start_atr = []"),
        ("trail_start_atr = [1.0, 2.0]", "trail_start_atr = [-1.0]"),
        ("trail_start_atr = [1.0, 2.0]", "trail_start_atr = [1.0, 1]"),
        ("trail_gap_atr = [0.5, 1.0]", "trail_gap_atr = [0.0]"),
        ("trail_gap_atr = [0.5, 1.0]", ""),
        ('position_mode = "symbol"', 'position_mode = "version"'),
        ('position_mode = "symbol"', "position_mode = 1"),
        ('position_mode = "symbol"', ""),
        ("verified = false", ""),
        ("verified = false", 'verified = "no"'),
        ("triple_weekday = 3", "triple_weekday = 7"),
        ("triple_weekday = 3", "triple_weekday = 3.0"),
        ("triple_weekday = 3", "triple_weekday = 3" + chr(10) + "unknown = 1"),
        ('"*" = { buy = 0.0003, sell = 0.0003 }', ""),
        ("crypto_margin = { buy = 0.0004, sell = 0.0004 }", ""),
        ("crypto_spot = { buy = 0.0, sell = 0.0 }", ""),
        ("crypto_spot = { buy = 0.0, sell = 0.0 }", "crypto_spot = { buy = 0.0 }"),
        ("crypto_spot = { buy = 0.0, sell = 0.0 }", "crypto_spot = 0.0"),
        ("crypto_spot = { buy = 0.0, sell = 0.0 }", "crypto_spot = { buy = -0.1, sell = 0 }"),
        ("crypto_spot = { buy = 0.0, sell = 0.0 }", "crypto_spot = { buy = 1.0, sell = 0 }"),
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
        (GROUPS, ""),
        (GROUPS, 'feature_groups = "trend"'),
        (GROUPS, 'feature_groups = ["unknown"]'),
        (GROUPS, 'feature_groups = ["trend", "trend"]'),
        (GROUPS, "feature_groups = [1]"),
        (GROUPS, 'feature_groups = [["trend"]]'),
    ],
)
def test_rejects_bad_values(tmp_path, old, new):
    text = REAL.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_predict_config(path)


# {
#   "責務": {
#     "test_feature_groups_can_be_chosen":
#       "特徴の群は空にでき、列を作る順に並ぶことを確かめる"
#   },
#   "処理": ["設定の群を書き換えて読み込む"],
#   "引数": {"tmp_path": "一時フォルダ", "value": "設定に書く値", "expected": "期待する群"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("value", "expected"),
    [("[]", ()), ('["events", "trend"]', ("trend", "events"))],
)
def test_feature_groups_can_be_chosen(tmp_path, value, expected):
    text = REAL.read_text(encoding="utf-8")
    assert GROUPS in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(GROUPS, f"feature_groups = {value}"), encoding="utf-8")
    assert load_predict_config(path).feature_groups == expected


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


# 群を足さない場合は空の一覧を書く。項目の省略は失敗にする(test_rejects_bad_values)
def test_feature_groups_may_be_empty(tmp_path):
    text = REAL.read_text(encoding="utf-8")
    old = GROUPS
    assert old in text
    path = tmp_path / "predict.toml"
    path.write_text(text.replace(old, "feature_groups = []"), encoding="utf-8")
    assert load_predict_config(path).feature_groups == ()


@pytest.mark.parametrize("value", ['["nope"]', '["trend", "trend"]', '"trend"', "[1]"])
def test_rejects_bad_feature_groups(tmp_path, value):
    text = REAL.read_text(encoding="utf-8")
    old = GROUPS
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


# 1日後の11440は受け付け、近い値の1441や11441は誤りにする
def test_config_day_horizon(tmp_path):
    path = write_horizons(tmp_path, [15, 11440], {15: 5, 11440: 60})
    assert load_predict_config(path).horizons == (15, 11440)
    for horizon in (1441, 10000, 11439, 11441):
        path = write_horizons(tmp_path, [15, horizon], {15: 5, horizon: 60})
        with pytest.raises(ConfigError, match="horizons"):
            load_predict_config(path)


def test_position_mode_horizon_is_accepted(tmp_path):
    text = REAL.read_text(encoding="utf-8")
    path = tmp_path / "predict.toml"
    changed = text.replace('position_mode = "symbol"', 'position_mode = "horizon"')
    assert changed != text
    path.write_text(changed, encoding="utf-8")
    assert load_predict_config(path).portfolio.position_mode == "horizon"


# {
#   "責務": {"test_accepts_empty_extra_experts": "追加の予想役を空にできることを確認する"},
#   "処理": ["空の一覧と、1つだけの一覧を読む"],
#   "引数": {"tmp_path": "一時フォルダ", "text": "置き換える行", "expected": "読んだ値"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("text", "expected"),
    [("extra_experts = []", ()), ('extra_experts = ["cot"]', ("cot",))],
)
def test_accepts_empty_extra_experts(tmp_path, text, expected):
    path = tmp_path / "predict.toml"
    path.write_text(
        REAL.read_text(encoding="utf-8").replace(
            'extra_experts = ["analog", "rating", "cot"]', text
        ),
        encoding="utf-8",
    )
    assert load_predict_config(path).orchestration.extra_experts == expected
