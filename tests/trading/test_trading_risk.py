import math
import random
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from fx_trader.config import ConfigError
from fx_trader.models import MINUTE_MS, Quote, to_ms
from fx_trader.predict.backtest import Costs
from fx_trader.trading.records import Position
from fx_trader.trading.risk import (
    AllocationCandidate,
    EntryInput,
    RiskConfig,
    SizeInput,
    allocate,
    allowed_leverages,
    daily_loss_reached,
    decide_entry,
    exit_reason,
    in_maintenance,
    risk_base,
    size_order,
    stop_price,
    stop_width,
    usable_margin,
)

JST = timezone(timedelta(hours=9))
COSTS = Costs(fee_rate=0.001, slippage_spreads=0.5)
CONFIG = RiskConfig()


def jst_ms(hour, minute=0, day=10):
    return to_ms(datetime(2024, 1, day, hour, minute, tzinfo=JST))


NOON = jst_ms(12)


def entry(**changes):
    values = {
        "symbol": "USD_JPY",
        "venue": "gmo_fx",
        "ts_ms": NOON,
        "direction": 1,
        "confidence": 0.60,
        "expected_move": 1.0,
        "price": 100.0,
        "spread": 0.0,
        "costs": Costs(0.0, 0.0),
        "spread_limit": 0.5,
        "open_symbols": frozenset(),
        "other_directions": (),
        "stopped": False,
    }
    return EntryInput(**(values | changes))


# 予算の意味


def test_usable_margin_subtracts_loss_and_margin_but_not_profit():
    assert usable_margin(CONFIG, 0.0, 0.0, 1_000_000.0) == 100_000.0
    # 当日の確定損失と建玉の証拠金を引く
    assert usable_margin(CONFIG, -10_000.0, 30_000.0, 1_000_000.0) == 60_000.0
    # 利益は足さない
    assert usable_margin(CONFIG, 50_000.0, 0.0, 1_000_000.0) == 100_000.0


def test_usable_margin_is_limited_by_broker_balance():
    assert usable_margin(CONFIG, 0.0, 0.0, 30_000.0) == 30_000.0


def test_usable_margin_is_zero_when_balance_unknown_or_exhausted():
    assert usable_margin(CONFIG, 0.0, 0.0, None) == 0.0
    assert usable_margin(CONFIG, 0.0, 0.0, math.nan) == 0.0
    assert usable_margin(CONFIG, -60_000.0, 40_000.0, 1_000_000.0) == 0.0
    assert usable_margin(CONFIG, -200_000.0, 0.0, 1_000_000.0) == 0.0


def test_risk_base_uses_smaller_of_budget_and_balance():
    assert risk_base(CONFIG, 1_000_000.0) == 100_000.0
    assert risk_base(CONFIG, 50_000.0) == 50_000.0
    assert risk_base(CONFIG, None) == 0.0


def test_config_rejects_out_of_range_values():
    for changes in (
        {"budget_yen": 0.0},
        {"trade_risk_share": 0.0},
        {"trade_risk_share": 1.5},
        {"open_risk_share": -0.1},
        {"symbol_share": math.nan},
        {"min_confidence": 0.4},
        {"atr_multiple": 0.0},
        {"max_leverage": 0.5},
        {"maintenance_buffer_min": -1},
    ):
        with pytest.raises(ConfigError):
            RiskConfig(**changes)


def test_config_defaults_follow_the_design():
    config = RiskConfig()
    assert config.budget_yen == 100_000.0
    assert (config.trade_risk_share, config.open_risk_share) == (0.02, 0.06)
    assert (config.symbol_share, config.group_share) == (0.4, 0.6)
    assert config.min_confidence == 0.58
    assert config.max_leverage == 1.0


# 取引するかどうか


def test_entry_allowed_when_all_conditions_hold():
    decision = decide_entry(entry(), CONFIG)
    assert decision.allowed and decision.reason == "ok"


def test_entry_refused_when_direction_is_none():
    assert decide_entry(entry(direction=0), CONFIG).reason == "direction"


def test_entry_confidence_boundary():
    assert decide_entry(entry(confidence=0.58), CONFIG).allowed
    assert decide_entry(entry(confidence=0.5799), CONFIG).reason == "confidence"


def test_entry_refused_when_expected_move_points_the_other_way():
    assert decide_entry(entry(expected_move=-1.0), CONFIG).reason == "ev_direction"
    assert decide_entry(entry(direction=-1, expected_move=1.0), CONFIG).reason == "ev_direction"
    assert decide_entry(entry(direction=-1, expected_move=-1.0), CONFIG).allowed


def test_entry_refused_when_expected_value_does_not_exceed_cost():
    costs = Costs(fee_rate=0.001, slippage_spreads=0.5)
    # 往復の費用は、スプレッド0.5×(1+1)＋2×0.001×100=1.2
    wide = {"spread": 0.5, "costs": costs, "spread_limit": 1.0}
    assert decide_entry(entry(expected_move=1.2, **wide), CONFIG).reason == "ev_cost"
    assert decide_entry(entry(expected_move=1.21, **wide), CONFIG).allowed


def test_entry_refused_when_spread_is_wide_or_unknown():
    assert decide_entry(entry(spread=0.5, spread_limit=0.5), CONFIG).reason == "spread"
    assert decide_entry(entry(spread=0.6, spread_limit=0.5), CONFIG).reason == "spread"
    assert decide_entry(entry(spread_limit=None), CONFIG).reason == "spread_unknown"


def test_entry_refused_in_no_entry_hours():
    assert decide_entry(entry(ts_ms=jst_ms(3, 0)), CONFIG).reason == "no_entry_time"
    assert decide_entry(entry(ts_ms=jst_ms(6, 59)), CONFIG).reason == "no_entry_time"
    assert decide_entry(entry(ts_ms=jst_ms(7, 0)), CONFIG).allowed


def test_entry_refused_during_maintenance_window_with_buffer():
    saturday = to_ms(datetime(2024, 1, 13, 10, 0, tzinfo=JST))
    assert decide_entry(entry(ts_ms=saturday), CONFIG).reason == "maintenance"
    before = to_ms(datetime(2024, 1, 13, 8, 55, tzinfo=JST))
    assert decide_entry(entry(ts_ms=before), CONFIG).reason == "maintenance"
    later = to_ms(datetime(2024, 1, 13, 11, 30, tzinfo=JST))
    assert decide_entry(entry(ts_ms=later), CONFIG).allowed


def test_entry_refused_when_stop_rule_applies():
    assert decide_entry(entry(stopped=True), CONFIG).reason == "stopped"


def test_entry_refused_when_symbol_already_has_a_position():
    decision = decide_entry(entry(open_symbols=frozenset({"USD_JPY"})), CONFIG)
    assert decision.reason == "open_position"
    assert decide_entry(entry(open_symbols=frozenset({"EUR_JPY"})), CONFIG).allowed


def test_entry_refused_when_other_horizon_disagrees():
    assert decide_entry(entry(other_directions=(1, -1)), CONFIG).reason == "opposite_horizon"
    assert decide_entry(entry(other_directions=(1, 0, 1)), CONFIG).allowed


def test_entry_refused_for_non_finite_inputs():
    assert decide_entry(entry(confidence=math.nan), CONFIG).reason == "invalid"
    assert decide_entry(entry(expected_move=math.inf), CONFIG).reason == "invalid"
    assert decide_entry(entry(price=0.0), CONFIG).reason == "invalid"


def test_maintenance_windows_by_venue():
    saturday = to_ms(datetime(2024, 1, 13, 9, 30, tzinfo=JST))
    assert in_maintenance("gmo_fx", saturday, 10)
    assert in_maintenance("gmo_crypto", saturday, 10)
    assert not in_maintenance("bitflyer", saturday, 10)
    # 土曜以外の9時30分は対象ではない
    assert not in_maintenance("gmo_fx", jst_ms(9, 30), 10)
    # bitFlyerは毎日4時から4時10分と前後
    assert in_maintenance("bitflyer", jst_ms(4, 5), 10)
    assert in_maintenance("bitflyer", jst_ms(3, 55), 10)
    assert in_maintenance("bitflyer", jst_ms(4, 19), 10)
    assert not in_maintenance("bitflyer", jst_ms(4, 20), 10)
    assert not in_maintenance("unknown", jst_ms(4, 5), 10)


# 配分


def candidates(*rows):
    return [AllocationCandidate(symbol, group, trust) for symbol, group, trust in rows]


def test_allocation_follows_rank_and_stays_within_usable_margin():
    rows = candidates(("A", "g1", 0.5), ("B", "g2", 0.9), ("C", "g3", 0.7))
    result = allocate(rows, CONFIG, 100_000.0)
    assert [item.symbol for item in result] == ["B", "C", "A"]
    margins = [item.margin for item in result]
    # 順位が高いほど多い(重みは3、2、1)
    assert margins[0] > margins[1] > margins[2]
    assert sum(margins) <= 100_000.0 + 1e-6


def test_allocation_caps_each_symbol_and_does_not_spend_everything():
    result = allocate(candidates(("A", "g1", 0.9)), CONFIG, 100_000.0)
    # 1銘柄は基準予算の40%まで。残りは使わずに残す
    assert result[0].margin == pytest.approx(40_000.0)


def test_allocation_caps_each_group():
    rows = candidates(("A", "yen", 0.9), ("B", "yen", 0.8), ("C", "yen", 0.7), ("D", "other", 0.1))
    result = allocate(rows, CONFIG, 100_000.0)
    by_group = {}
    for item in result:
        by_group[item.group] = by_group.get(item.group, 0.0) + item.margin
    assert by_group["yen"] <= 60_000.0 + 1e-6
    assert all(item.margin <= 40_000.0 + 1e-6 for item in result)


def test_allocation_counts_margin_already_in_use():
    rows = candidates(("A", "g1", 0.9), ("B", "g1", 0.8))
    result = allocate(
        rows,
        CONFIG,
        100_000.0,
        used_by_symbol={"A": 30_000.0},
        used_by_group={"g1": 50_000.0},
    )
    margins = {item.symbol: item.margin for item in result}
    # Aは銘柄の残り10,000円、グループの残りも10,000円
    assert margins["A"] <= 10_000.0 + 1e-6
    assert margins["A"] + margins["B"] <= 10_000.0 + 1e-6


def test_allocation_is_zero_without_usable_margin():
    rows = candidates(("A", "g1", 0.9))
    assert allocate(rows, CONFIG, 0.0)[0].margin == 0.0
    assert allocate(rows, CONFIG, -5.0)[0].margin == 0.0
    assert allocate([], CONFIG, 100_000.0) == []


def test_allocation_ignores_candidates_with_invalid_trust():
    rows = candidates(("A", "g1", math.nan), ("B", "g2", 0.5))
    assert [item.symbol for item in allocate(rows, CONFIG, 100_000.0)] == ["B"]


def test_allocation_never_exceeds_limits_for_random_inputs():
    rng = random.Random(1)
    for _ in range(200):
        count = rng.randint(1, 8)
        rows = candidates(*((f"S{i}", f"g{rng.randint(0, 2)}", rng.random()) for i in range(count)))
        usable = rng.uniform(0.0, 150_000.0)
        result = allocate(rows, CONFIG, usable)
        assert sum(item.margin for item in result) <= usable + 1e-6
        groups = {}
        for item in result:
            assert 0.0 <= item.margin <= 40_000.0 + 1e-6
            groups[item.group] = groups.get(item.group, 0.0) + item.margin
        assert all(total <= 60_000.0 + 1e-6 for total in groups.values())


# 損切りと注文数量


def test_stop_width_and_price():
    assert stop_width(0.5, CONFIG) == 1.0
    assert stop_price(100.0, 1, 1.0) == 99.0
    assert stop_price(100.0, -1, 1.0) == 101.0


def test_stop_is_none_for_invalid_inputs():
    assert stop_width(math.nan, CONFIG) is None
    assert stop_width(0.0, CONFIG) is None
    assert stop_width(-1.0, CONFIG) is None
    assert stop_price(100.0, 1, 150.0) is None
    assert stop_price(100.0, 0, 1.0) is None
    assert stop_price(math.nan, 1, 1.0) is None


def sizing(**changes):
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


def test_size_is_the_smaller_of_loss_limit_and_margin_limit():
    # 損失の上限2,000円÷(1.0+0.2)=1666.67、証拠金40,000×1÷100=400。小さい方
    result = size_order(sizing(), CONFIG)
    assert result.units == 400.0 and result.sized_by == "margin"
    assert result.reason == "ok"
    # 証拠金を増やすと、損失の上限で決まる(1666単位。最小数量1で切り下げ)
    result = size_order(sizing(margin=400_000.0), CONFIG)
    assert result.units == 1666.0 and result.sized_by == "loss"
    assert result.expected_loss == pytest.approx(1666.0 * 1.2)
    assert result.expected_loss <= 2_000.0


def test_size_uses_leverage_and_rejects_unsupported_steps():
    assert size_order(sizing(leverage=1.0), CONFIG).units == 400.0
    config = replace(CONFIG, max_leverage=8.0)
    assert size_order(sizing(leverage=4.0), config).units == 1600.0
    # 倍率は決めた段階だけ。中間の値と、使える上限を超える値は使えない
    assert size_order(sizing(leverage=3.0), config).reason == "leverage"
    assert size_order(sizing(leverage=16.0), config).reason == "leverage"
    # 実装までは1倍だけ
    assert size_order(sizing(leverage=2.0), CONFIG).reason == "leverage"


def test_allowed_leverage_steps_by_market():
    config = replace(CONFIG, max_leverage=8.0)
    assert allowed_leverages("gmo_fx", "USD_JPY", config) == (1.0, 2.0, 4.0, 8.0)
    assert allowed_leverages("gmo_crypto", "BTC_JPY", config) == (1.0, 2.0)
    assert allowed_leverages("gmo_crypto", "BTC", config) == (1.0,)
    assert allowed_leverages("bitflyer", "FX_BTC_JPY", config) == (1.0, 2.0)
    assert allowed_leverages("gmo_fx", "USD_JPY", CONFIG) == (1.0,)


def test_size_is_reduced_by_open_risk_in_use_and_refused_when_full():
    # 同時の損失の見込みの上限は6,000円。使用中が5,000円なら、残りは1,000円
    result = size_order(sizing(margin=400_000.0, open_risk_used=5_000.0), CONFIG)
    assert result.expected_loss <= 1_000.0
    full = size_order(sizing(margin=400_000.0, open_risk_used=6_000.0), CONFIG)
    assert full.units == 0.0 and full.reason == "open_risk"


def test_size_limits_scale_with_small_broker_balance():
    # 残高が基準予算より少なければ、損失の割合を残高に掛ける。上限は1,000円
    result = size_order(sizing(margin=400_000.0, risk_base=50_000.0), CONFIG)
    assert result.expected_loss <= 1_000.0


def test_size_rounds_down_to_lot_and_refuses_below_minimum():
    assert size_order(sizing(lot=100.0), CONFIG).units == 400.0
    assert size_order(sizing(lot=300.0), CONFIG).units == 300.0
    result = size_order(sizing(lot=500.0), CONFIG)
    assert result.units == 0.0 and result.reason == "lot"
    assert size_order(sizing(lot=None), CONFIG).reason == "no_lot"


def test_size_converts_to_yen_with_rate():
    # EUR/USD。1単位は価格×円の値円。損失は幅(1.0+0.2)×150円
    result = size_order(sizing(price=1.0, stop_width=0.01, cost=0.002, rate=150.0), CONFIG)
    assert result.expected_loss <= 2_000.0 + 1e-6
    assert result.margin <= 40_000.0 + 1e-6


def test_size_refuses_invalid_inputs():
    for changes in (
        {"price": 0.0},
        {"stop_width": 0.0},
        {"stop_width": math.nan},
        {"cost": -1.0},
        {"rate": 0.0},
        {"margin": 0.0},
        {"risk_base": 0.0},
    ):
        result = size_order(sizing(**changes), CONFIG)
        assert result.units == 0.0 and result.reason != "ok"


def test_size_never_exceeds_limits_for_random_inputs():
    rng = random.Random(2)
    for _ in range(500):
        item = sizing(
            price=rng.uniform(0.5, 500.0),
            stop_width=rng.uniform(0.001, 5.0),
            cost=rng.uniform(0.0, 1.0),
            rate=rng.choice([1.0, 150.0]),
            margin=rng.uniform(0.0, 80_000.0),
            lot=rng.choice([0.001, 1.0, 100.0]),
            risk_base=rng.uniform(1_000.0, 100_000.0),
            open_risk_used=rng.uniform(0.0, 7_000.0),
        )
        result = size_order(item, CONFIG)
        loss_cap = CONFIG.trade_risk_share * item.risk_base
        open_cap = CONFIG.open_risk_share * item.risk_base - item.open_risk_used
        assert result.expected_loss <= min(loss_cap, max(open_cap, 0.0)) * (1 + 1e-9) + 1e-9
        assert result.margin <= item.margin * (1 + 1e-9) + 1e-9


# 決済の条件


def position(side=1, entry_ms=NOON):
    return Position("p1", "USD_JPY", side, 100.0, 100.0, entry_ms, 1.0, 10_000.0)


def quote(bid, ask, ts=NOON + MINUTE_MS):
    return Quote("gmo_fx", "USD_JPY", ts, Decimal(str(bid)), Decimal(str(ask)))


def reason(side=1, bid=100.0, ask=100.5, now=NOON + MINUTE_MS, **changes):
    values = {"stop_price": 99.0, "horizon_min": 60}
    return exit_reason(position(side), quote(bid, ask), now, **(values | changes))


def test_exit_when_stop_price_is_reached():
    assert reason(bid=99.0) == "stop"
    assert reason(bid=99.5) is None
    # 売り建玉は売値(Ask)で判定する
    assert reason(side=-1, bid=100.0, ask=101.0, stop_price=101.0) == "stop"
    assert reason(side=-1, bid=100.0, ask=100.5, stop_price=101.0) is None


def test_exit_when_horizon_has_passed():
    assert reason(now=NOON + 60 * MINUTE_MS - 1) is None
    assert reason(now=NOON + 60 * MINUTE_MS) == "horizon"


def test_exit_at_close_all_time():
    entry_ms = jst_ms(3, 0, day=11) - 10 * MINUTE_MS
    held = position(entry_ms=entry_ms)
    args = {"stop_price": 90.0, "horizon_min": 600}
    before = jst_ms(3, 29, day=11)
    assert exit_reason(held, quote(100.0, 100.5), before, **args) is None
    assert exit_reason(held, quote(100.0, 100.5), jst_ms(3, 30, day=11), **args) == "close_all"


def test_exit_by_stop_rule_and_user():
    assert reason(stop_rule=True) == "stop_rule"
    assert reason(user=True) == "user"
    # 利用者の操作が優先される
    assert reason(stop_rule=True, user=True) == "user"


def test_emergency_suppresses_automatic_exits_but_not_user():
    assert reason(stop_rule=True, emergency=True) is None
    assert reason(bid=90.0, emergency=True) is None
    assert reason(now=NOON + 120 * MINUTE_MS, emergency=True) is None
    assert reason(user=True, emergency=True) == "user"


def test_exit_without_horizon_or_stop_is_none():
    assert reason(stop_price=None, horizon_min=None, now=NOON + 100 * MINUTE_MS) is None


def test_from_predict_config_copies_shared_values():
    from pathlib import Path

    from fx_trader.predict.config import load_predict_config

    root = Path(__file__).resolve().parents[2]
    config = RiskConfig.from_predict(load_predict_config(root / "config" / "predict.toml"))
    assert config.budget_yen == 100_000.0
    assert config.atr_multiple == 2.0
    assert config.group_share == 0.6
    assert config.min_confidence == 0.58


def test_check_edge_false_skips_only_the_confidence_and_expected_value_checks():
    weak = {"confidence": 0.5, "expected_move": 0.0}
    assert decide_entry(entry(**weak), CONFIG).reason == "confidence"
    assert decide_entry(entry(**weak, check_edge=False), CONFIG).allowed
    # 他の条件(スプレッド、停止、重複)は省かない
    assert decide_entry(entry(**weak, check_edge=False, stopped=True), CONFIG).reason == "stopped"
    assert decide_entry(entry(**weak, check_edge=False, spread=0.6), CONFIG).reason == "spread"
    held = frozenset({"USD_JPY"})
    result = decide_entry(entry(**weak, check_edge=False, open_symbols=held), CONFIG)
    assert result.reason == "open_position"
    assert decide_entry(entry(**weak, check_edge=False, direction=0), CONFIG).reason == "direction"


def test_weight_scales_units_within_limits_and_rounds_down():
    full = size_order(sizing(margin=400_000.0), CONFIG)
    assert full.units == 1666.0
    assert size_order(sizing(margin=400_000.0, weight=1.0), CONFIG) == full
    half = size_order(sizing(margin=400_000.0, weight=0.5), CONFIG)
    # 損失の上限で決めた1666.67単位の半分を、最小数量1で切り下げる
    assert half.units == 833.0 and half.sized_by == "loss"
    assert half.expected_loss == pytest.approx(833.0 * 1.2)
    # 1を超える重みは、上限で決めた数量を増やさない
    assert size_order(sizing(margin=400_000.0, weight=2.0), CONFIG).units == 1666.0
    # 最小数量の単位に切り下げる。満たなければ今までと同じ理由で建てない
    assert size_order(sizing(weight=0.5, lot=300.0), CONFIG).units == 0.0
    assert size_order(sizing(weight=0.5, lot=300.0), CONFIG).reason == "lot"
    assert size_order(sizing(lot=100.0, weight=0.74), CONFIG).units == 200.0


@pytest.mark.parametrize("weight", [0.0, -1.0, float("nan")])
def test_zero_or_invalid_weight_does_not_trade(weight):
    result = size_order(sizing(weight=weight), CONFIG)
    assert result.units == 0.0 and result.reason == "weight"


def test_daily_loss_reached_at_the_share_of_the_budget():
    # 基準予算100,000円の10%。確定損と含み損の合計で判定し、利益は含み損を打ち消す
    assert not daily_loss_reached(CONFIG, -9_999.0)
    assert daily_loss_reached(CONFIG, -10_000.0)
    assert daily_loss_reached(CONFIG, -6_000.0, -4_000.0)
    assert not daily_loss_reached(CONFIG, 5_000.0, -10_000.0)
    assert not daily_loss_reached(CONFIG, 50_000.0)


def test_daily_loss_reached_is_safe_for_non_finite_values():
    assert daily_loss_reached(CONFIG, math.nan)
    assert daily_loss_reached(CONFIG, 0.0, math.inf)
