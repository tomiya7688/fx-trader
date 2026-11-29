from pathlib import Path

import pytest

from fx_trader.config import ConfigError
from fx_trader.runtime.accounts import (
    AccountSpec,
    default_accounts,
    load_accounts_config,
)
from fx_trader.trading.risk import RiskConfig

SHIPPED = Path(__file__).parent.parent.parent / "config" / "accounts.toml"


def write(tmp_path, text):
    path = tmp_path / "accounts.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_default_is_one_main_account_with_the_budget_as_its_cash():
    (only,) = default_accounts()
    assert (only.account_id, only.policy, only.initial_cash, only.versions) == (
        "main",
        "model",
        None,
        (),
    )
    base = RiskConfig(budget_yen=123_000.0)
    assert only.risk_config(base) == base


def test_the_shipped_file_reads_as_the_default_single_main_account():
    assert load_accounts_config(SHIPPED) == default_accounts()


def test_accounts_are_read_in_file_order_with_their_cash_policy_and_risk(tmp_path):
    path = write(
        tmp_path,
        "[[account]]\nid = 'main'\ninitial_cash = 100000\n\n"
        "[[account]]\nid = 'trend-01'\npolicy = 'external'\ninitial_cash = 50000.5\n"
        "versions = ['v-a']\n[account.risk]\ntrade_risk_share = 0.01\n",
    )
    first, second = load_accounts_config(path)
    assert (first.account_id, first.initial_cash) == ("main", 100000)
    assert (second.account_id, second.policy, second.versions) == (
        "trend-01",
        "external",
        ("v-a",),
    )
    risk = second.risk_config(RiskConfig())
    assert risk.budget_yen == 50000.5 and risk.trade_risk_share == 0.01
    assert risk.open_risk_share == RiskConfig().open_risk_share


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[[account]]\nid = 'Bad Id'\n",
        "[[account]]\ninitial_cash = 1\n",
        "[[account]]\nid = 'a'\ninitial_cash = 0\n",
        "[[account]]\nid = 'a'\ninitial_cash = -5\n",
        "[[account]]\nid = 'a'\npolicy = 'magic'\n",
        "[[account]]\nid = 'a'\nunknown = 1\n",
        "[[account]]\nid = 'a'\n[account.risk]\nbudget_yen = 5\n",
        "[[account]]\nid = 'a'\n[account.risk]\ntrade_risk_share = 5\n",
        "[[account]]\nid = 'a'\n[[account]]\nid = 'a'\n",
        "[[account]]\nid = 'a'\nversions = 'v'\n",
    ],
)
def test_a_malformed_accounts_file_is_rejected(tmp_path, text):
    with pytest.raises(ConfigError):
        load_accounts_config(write(tmp_path, text))


def test_a_missing_file_is_rejected(tmp_path):
    with pytest.raises(ConfigError):
        load_accounts_config(tmp_path / "missing.toml")


def test_a_spec_checks_its_own_values():
    for bad in (
        {"account_id": ""},
        {"initial_cash": float("nan")},
        {"initial_cash": float("inf")},
        {"policy": "x"},
        {"risk": {"nope": 1.0}},
    ):
        with pytest.raises(ConfigError):
            AccountSpec(**bad)


EXAMPLE = Path(__file__).parent.parent.parent / "config" / "accounts.example.toml"


def test_a_generated_strategy_account_reads_its_name_seed_and_settings(tmp_path):
    path = write(
        tmp_path,
        "[[account]]\nid = 'random-01'\npolicy = 'external'\nstrategy = 'random'\nseed = 7\n"
        "[account.strategy_settings]\nrandom_rate = 0.25\nstep_min = 30\n",
    )
    (spec,) = load_accounts_config(path)
    assert (spec.policy, spec.strategy, spec.seed) == ("external", "random", 7)
    assert dict(spec.strategy_settings) == {"random_rate": 0.25, "step_min": 30}
    # 戦略を書かない口座は、今まで通り(戦略は呼ぶ側が渡す)
    plain = AccountSpec("a", policy="external")
    assert (plain.strategy, plain.seed, dict(plain.strategy_settings)) == (None, 0, {})


@pytest.mark.parametrize(
    "text",
    [
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'nope'\n",
        # 方針modelの口座に戦略は書けない
        "[[account]]\nid = 'a'\nstrategy = 'random'\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\nseed = -1\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\nseed = 1.5\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\nseed = true\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\n"
        "[account.strategy_settings]\nnope = 1\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\n"
        "[account.strategy_settings]\nrandom_rate = 'x'\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\n"
        "[account.strategy_settings]\nrandom_rate = 1.5\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\n"
        "[account.strategy_settings]\nstep_min = 0\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 5\n",
        "[[account]]\nid = 'a'\npolicy = 'external'\nstrategy = 'random'\nstrategy_settings = 1\n",
    ],
)
def test_a_malformed_strategy_account_is_rejected(tmp_path, text):
    with pytest.raises(ConfigError):
        load_accounts_config(write(tmp_path, text))


def test_the_example_file_has_main_and_three_generated_accounts():
    specs = load_accounts_config(EXAMPLE)
    assert [item.account_id for item in specs] == ["main", "random-01", "trend-01", "reversal-01"]
    assert [item.policy for item in specs] == ["model", "external", "external", "external"]
    assert [item.strategy for item in specs] == [None, "random", "ma_cross", "rsi_reversal"]
    # 乱数売買の種は、口座に書いて固定してある
    assert "seed" in EXAMPLE.read_text(encoding="utf-8")


def test_the_shipped_file_documents_the_strategy_keys():
    text = SHIPPED.read_text(encoding="utf-8")
    for word in ("strategy", "seed", "strategy_settings", "accounts.example.toml"):
        assert word in text
