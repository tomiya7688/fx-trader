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
