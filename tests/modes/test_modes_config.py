from pathlib import Path

import pytest

from fx_trader.config import ConfigError
from fx_trader.modes.config import (
    ModesConfig,
    load_modes_config,
    reason_group,
    resume_requirement,
)
from fx_trader.trading.risk import RiskConfig


def test_defaults_follow_the_design_values():
    config = ModesConfig()
    assert config.g1_loss_yen == 100_000
    assert config.g2_loss_share == 0.10
    assert (config.g3_days, config.g4_days, config.g4_loss_yen) == (3, 2, 30_000)
    assert config.g5_loss_share == 0.05
    assert (config.g6_min_count, config.g6_accuracy) == (10, 0.45)
    assert (config.g7_profit_yen, config.g8_profit_share) == (500_000, 0.30)
    assert (config.s1_window, config.s1_accuracy) == (30, 0.45)
    assert (config.s2_window, config.s2_profit_factor) == (30, 0.9)
    assert (config.s3_min_count, config.s3_accuracy) == (10, 0.40)
    assert (config.promote_days, config.promote_trades) == (20, 200)
    assert config.min_profit_factor == 1.2
    assert config.max_drawdown_share == 0.20
    assert config.order_confirmed is False


def test_from_risk_takes_budget_loss_share_and_confidence():
    risk = RiskConfig(budget_yen=200_000.0, daily_loss_share=0.2, min_confidence=0.6)
    config = ModesConfig.from_risk(risk)
    assert (config.budget_yen, config.g2_loss_share, config.min_confidence) == (200_000.0, 0.2, 0.6)


@pytest.mark.parametrize(
    "changes",
    [
        {"budget_yen": 0},
        {"g2_loss_share": 0},
        {"g3_days": 0},
        {"g6_accuracy": 1.5},
        {"min_confidence": 0.5},
        {"price_gap_s": 0},
        {"max_drawdown_share": 0},
        {"resume": {"excess_profit": (0, 30)}},
    ],
)
def test_out_of_range_values_are_rejected(changes):
    with pytest.raises(ConfigError):
        ModesConfig(**changes)


def test_every_rule_belongs_to_one_reason_group():
    groups = {
        "G7": "excess_profit",
        "G8": "excess_profit",
        "G6": "accuracy",
        "S1": "accuracy",
        "S3": "accuracy",
        "G1": "big_loss",
        "G2": "big_loss",
        "G3": "loss_streak",
        "G4": "loss_streak",
        "G5": "loss_streak",
        "S2": "pnl",
    }
    assert {code: reason_group(code) for code in groups} == groups
    with pytest.raises(KeyError):
        reason_group("G9")


def test_resume_requirement_uses_the_longer_of_overlapping_reasons():
    config = ModesConfig()
    assert resume_requirement(config, ["G7"]) == (3, 30)
    assert resume_requirement(config, ["G6"]) == (10, 100)
    assert resume_requirement(config, ["G1"]) == (10, 100)
    # loss_streak は、日勝率のWilson下限(day_win)でも判定するので、日数は10(旧20)
    assert resume_requirement(config, ["G3"]) == (10, 100)
    assert resume_requirement(config, ["S2"]) == (20, 200)
    # 日数と件数は、それぞれ長いほうを使う
    assert resume_requirement(config, ["G7", "G1"]) == (10, 100)
    assert resume_requirement(config, ["G7", "G1", "S2"]) == (20, 200)
    # 理由がなければ昇格と同じ
    assert resume_requirement(config, []) == (20, 200)


def test_load_reads_toml_and_rejects_unknown_keys(tmp_path):
    path = tmp_path / "modes.toml"
    path.write_text(
        "[modes]\ng1_loss_yen = 50000\norder_confirmed = true\n"
        "[modes.resume]\nexcess_profit = [2, 20]\n",
        encoding="utf-8",
    )
    config = load_modes_config(path)
    assert config.g1_loss_yen == 50_000 and config.order_confirmed is True
    assert config.resume["excess_profit"] == (2, 20)
    assert config.resume["pnl"] == (20, 200)
    path.write_text("[modes]\nunknown = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_modes_config(path)
    with pytest.raises(ConfigError):
        load_modes_config(tmp_path / "missing.toml")


def test_the_shipped_config_file_equals_the_defaults():
    path = Path(__file__).parent.parent.parent / "config" / "modes.toml"
    assert load_modes_config(path) == ModesConfig()
