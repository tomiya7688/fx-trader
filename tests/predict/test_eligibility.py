import pytest

from fx_trader.predict.eligibility import (
    BUDGET,
    GRANULARITY,
    RISK,
    exclusion_text,
    judge,
)
from fx_trader.trading.risk import RiskConfig, SizeInput, size_order

# 基準予算10万円、1銘柄の上限40%(4万円)、1回の損失の上限2%(2000円)
BASE = {
    "budget_yen": 100_000.0,
    "symbol_share": 0.4,
    "trade_risk_share": 0.02,
    "leverage": 1.0,
    "min_units": 3,
}


def judged(**changes):
    values = {
        "price_yen": 1_000.0,
        "stop_width_yen": 5.0,
        "cost_yen": 1.0,
        "lot": 1.0,
    }
    return judge(**(BASE | values | changes))


def test_affordable_stock_is_eligible():
    result = judged()
    assert result.eligible and result.reason is None
    # 証拠金は4万円÷1000円で40単位、損失は2000円÷6円で333単位。小さい方
    assert result.units == 40
    assert result.unit_margin_yen == 1_000 and result.unit_loss_yen == 6


def test_one_unit_over_the_margin_limit_is_excluded_for_budget():
    result = judged(price_yen=50_000.0)
    assert not result.eligible and result.reason == BUDGET and result.units == 0
    # 日本株は100株が1単位。株価が400円までなら、4万円に収まる
    japan = {"lot": 100.0, "stop_width_yen": 0.1, "cost_yen": 0.0, "min_units": 1}
    assert judged(price_yen=401.0, **japan).reason == BUDGET
    assert judged(price_yen=399.0, **japan).eligible


def test_one_unit_over_the_loss_limit_is_excluded_for_risk():
    # 証拠金には収まる(1000円)が、1単位の損失が2500円で、1回の損失の上限2000円を超える
    result = judged(stop_width_yen=2_499.0, cost_yen=1.0)
    assert not result.eligible and result.reason == RISK and result.units == 0


def test_too_coarse_units_are_excluded_for_granularity():
    # 1単位1万5000円。4万円では2単位までで、最小の3単位に満たない
    result = judged(price_yen=15_000.0, stop_width_yen=10.0)
    assert not result.eligible and result.reason == GRANULARITY and result.units == 2
    # 最小の単位数を2にすれば適格になる
    assert judged(price_yen=15_000.0, stop_width_yen=10.0, min_units=2).eligible


def test_eligibility_changes_with_price_and_budget():
    expensive = judged(price_yen=20_000.0)
    assert not expensive.eligible
    # 株価が下がれば戻り、上がれば外れる
    assert judged(price_yen=5_000.0).eligible
    assert not judged(price_yen=5_000.0, budget_yen=20_000.0).eligible
    assert judged(price_yen=5_000.0, budget_yen=200_000.0).eligible


def test_invalid_inputs_are_refused():
    with pytest.raises(ValueError):
        judged(price_yen=0.0)
    with pytest.raises(ValueError):
        judged(cost_yen=-1.0)


def test_exclusion_text():
    assert exclusion_text(BUDGET) == "除外(理由: 予算)"
    assert exclusion_text(RISK) == "除外(理由: 1回の損失)"
    assert exclusion_text(GRANULARITY) == "除外(理由: 粒度)"


def sized(**changes):
    values = {
        "venue": "gmo_fx",
        "symbol": "USD_JPY",
        "price": 100.0,
        "stop_width": 1.0,
        "cost": 0.2,
        "rate": 1.0,
        "margin": 40_000.0,
        "leverage": 1.0,
        "lot": 1.0,
        "risk_base": 100_000.0,
        "open_risk_used": 0.0,
    }
    return SizeInput(**(values | changes))


def test_size_order_refuses_too_few_units_only_when_asked():
    config = RiskConfig()
    base = size_order(sized(), config)
    assert base.reason == "ok"
    # 既定は1単位。FXと暗号資産の数量は変わらない
    assert size_order(sized(min_units=1), config) == base
    units = base.units
    refused = size_order(sized(min_units=int(units) + 1), config)
    assert refused.units == 0 and refused.reason == "granularity"
    assert size_order(sized(min_units=int(units)), config) == base


def test_unchanged_fields_of_fx_sizes():
    # 株の区分を足しても、FXと暗号資産の区分とレバレッジは変わらない
    from fx_trader.predict.portfolio import _market_class

    assert _market_class("gmo_fx", "USD_JPY") == "fx"
    assert _market_class("gmo_crypto", "BTC") == "crypto_spot"
    assert _market_class("gmo_crypto", "BTC_JPY") == "crypto_margin"
    assert _market_class("bitflyer", "FX_BTC_JPY") == "crypto_margin"
    assert _market_class("yahoo_us", "SPY") == "equity"
    assert _market_class("yahoo_jp", "1321.T") == "equity"
