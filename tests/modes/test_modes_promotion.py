from dataclasses import replace

from modes_data import (
    D0,
    SYMBOL,
    at,
    cfg,
    change,
    open_every_day,
    results,
    trade,
    winning_trades,
)

from fx_trader.modes.promotion import FrozenSeries, ModeData, evaluate_candidate
from fx_trader.modes.state import make_reason, restore

# 20取引日(D0+1からD0+20)がそろう「今」。D0の1時にモデルを固定した
NOW = at(D0 + 21, 3)
MODEL = change(at(D0, 1), "all", "evaluation", make_reason("model", ["v1|same"]))
REQUIREMENT = (20, 200)


def good_trades(days=range(D0 + 1, D0 + 21), **kwargs):
    # 1日に10件。20日で200件、合計+8,000円
    return winning_trades(days, **kwargs)


def data(trades=None, pairs=(), open_days=None):
    return ModeData(
        trades=good_trades() if trades is None else trades,
        pairs=list(pairs),
        open_days=open_days or open_every_day(),
    )


def check(trades=None, *, extra=(), pairs=(), config=None, floor=None, open_days=None, now=NOW):
    state = restore([MODEL, *extra])
    return evaluate_candidate(
        config or cfg(order_confirmed=True),
        state,
        SYMBOL,
        now,
        data(trades, pairs, open_days),
        REQUIREMENT,
        floor,
    )


def test_all_conditions_met_makes_a_candidate_with_stats():
    found = check()
    assert found.eligible is True
    assert all(found.checks.values())
    assert (found.start_day, found.end_day) == (D0 + 1, D0 + 20)
    assert (found.days, found.trades, found.total) == (20, 200, 8000.0)
    assert found.profit_factor == 3.0 and found.max_drawdown == 0.0
    low, high = found.interval
    assert low > 0 and high >= low


def test_fewer_than_twenty_open_days_is_not_enough():
    assert check(now=at(D0 + 20, 3)).checks["days"] is False
    # 閉じた日は数えない。20日のうち1日が閉じていれば19日
    closed = lambda symbol, first, last: [d for d in range(first, last + 1) if d != D0 + 5]  # noqa: E731
    found = check(open_days=closed)
    assert found.days == 19 and found.checks["days"] is False and found.eligible is False


def test_fewer_than_two_hundred_trades_is_not_enough():
    found = check(good_trades()[:-1])
    assert (found.trades, found.checks["trades"], found.eligible) == (199, False, False)


def test_total_must_be_strictly_positive():
    flat = [trade(D0 + 1 + i % 20, 100 if i % 2 else -100, seq=i) for i in range(200)]
    found = check(flat)
    assert found.total == 0 and found.checks["positive_total"] is False
    assert found.eligible is False


def test_profit_factor_needs_at_least_one_point_two_and_no_loss_is_fine():
    def with_pair(win):
        pair = [trade(D0 + 1, win, seq=0), trade(D0 + 1, -1000, seq=1)]
        return [*pair, *[trade(D0 + 2 + i % 19, 0, seq=i) for i in range(198)]]

    assert check(with_pair(1200)).checks["profit_factor"] is True
    assert check(with_pair(1199)).checks["profit_factor"] is False
    assert check(with_pair(1199)).eligible is False
    no_loss = [trade(D0 + 1 + i % 20, 1, seq=i) for i in range(200)]
    found = check(no_loss)
    assert found.profit_factor is None and found.checks["profit_factor"] is True
    assert found.eligible is True


def test_max_drawdown_must_stay_within_twenty_percent_of_the_budget():
    def with_drop(drop):
        fillers = [trade(D0 + 3 + i % 17, 0, seq=i) for i in range(198)]
        return [trade(D0 + 1, 40_000), trade(D0 + 2, -drop), *fillers]

    assert check(with_drop(20_000)).max_drawdown == 20_000.0
    assert check(with_drop(20_000)).checks["drawdown"] is True
    assert check(with_drop(20_001)).checks["drawdown"] is False
    assert check(with_drop(20_001)).eligible is False


def test_a_global_virtual_hit_in_the_period_blocks_but_one_before_the_period_does_not():
    inside = change(at(D0 + 7, 2), "all", "evaluation", make_reason("hit", ["G1"]))
    before = change(at(D0, 5), "all", "evaluation", make_reason("hit", ["G1"]))
    assert check(extra=[inside]).checks["no_global_hit"] is False
    assert check(extra=[inside]).eligible is False
    assert check(extra=[before]).checks["no_global_hit"] is True


def test_a_symbol_rule_that_applies_at_judgment_blocks():
    # 判定する最後の日(D0+20)のS3
    pairs = results(D0 + 20, 3, 7)
    found = check(pairs=pairs)
    assert found.checks["no_symbol_hit"] is False and found.eligible is False
    assert check(pairs=results(D0 + 20, 6, 4)).checks["no_symbol_hit"] is True


def test_order_confirmation_is_required_and_is_off_by_default():
    found = check(config=cfg())
    assert found.checks["order_confirmed"] is False and found.eligible is False
    assert check().checks["order_confirmed"] is True


def test_nothing_is_a_candidate_before_the_model_is_fixed():
    state = restore([])
    found = evaluate_candidate(
        cfg(order_confirmed=True), state, SYMBOL, NOW, data(), REQUIREMENT, None
    )
    assert found.checks["model_fixed"] is False and found.eligible is False
    assert found.start_day is None and found.trades == 0


def test_period_starts_the_day_after_the_latest_of_model_fix_and_evaluation_change():
    # 評価に変わった日(D0+10)の翌日から数える。D0+11からD0+20の10日と100件
    found = check(floor=at(D0 + 10, 4))
    assert found.start_day == D0 + 11
    assert (found.days, found.trades) == (10, 100)
    assert found.eligible is False
    # モデルの固定が後なら、そちらが起点
    later = change(at(D0 + 15, 1), "all", "evaluation", make_reason("model", ["v1|same"]))
    found = check(extra=[later], floor=at(D0 + 10, 4))
    assert found.start_day == D0 + 16


def test_the_day_of_the_fix_itself_and_today_are_not_counted():
    trades = good_trades(days=range(D0, D0 + 22))
    found = check(trades)
    assert (found.start_day, found.end_day) == (D0 + 1, D0 + 20)
    assert found.trades == 200


def test_only_virtual_trades_of_the_symbol_and_the_fixed_version_count():
    noise = good_trades(account="real") + good_trades(symbol="EUR_JPY")
    noise += good_trades(version="v0")
    found = check(good_trades() + noise)
    assert found.trades == 200 and found.total == 8000.0
    assert found.eligible is True


def test_trades_during_a_data_caused_emergency_are_not_counted():
    extra = [
        change(at(D0 + 3, 0), "all", "emergency", make_reason("emergency", ["price_gap"])),
        change(at(D0 + 4, 0), "all", "evaluation", make_reason("release")),
    ]
    found = check(extra=extra)
    # D0+3の7時から、D0+4の7時までに建てた取引(D0+3の10件)を除く
    assert found.trades == 190 and found.eligible is False
    other = [
        change(at(D0 + 3, 0), "all", "emergency", make_reason("emergency", ["position_mismatch"])),
        change(at(D0 + 4, 0), "all", "evaluation", make_reason("release")),
    ]
    assert check(extra=other).trades == 200


def test_the_requirement_is_a_parameter_so_resume_can_use_shorter_periods():
    state = restore([MODEL])
    found = evaluate_candidate(
        cfg(order_confirmed=True), state, SYMBOL, at(D0 + 4, 3), data(), (3, 30), None
    )
    assert (found.days, found.trades, found.eligible) == (3, 30, True)
    assert replace(found, eligible=False).requirement == (3, 30)


# {
#   "責務": {"_with_series": "版の登録列と、他の試行の系列を持つ成績の元を作る"},
#   "引数": {"series": "候補の日ごとの損益の一覧", "others": "他の試行の系列。無ければNone"},
#   "戻り値": {"data": "成績の元"}
# }
def _with_series(series, others):
    frozen = FrozenSeries("v1", dict(enumerate(series)), others)
    return replace(data(), frozen={SYMBOL: frozen})


# {
#   "責務": {"test_spa_missing_without_series": "登録列か他の試行の系列が無い、長さが違う時は欠損"},
#   "戻り値": []
# }
def test_spa_is_missing_unless_the_trial_series_match_the_days():
    from fx_trader.modes.promotion import _spa_status

    config = cfg()
    assert _spa_status(config, None) == "missing"
    assert _spa_status(config, FrozenSeries("v1", {1: 1.0, 2: 2.0}, None)) == "missing"
    short = FrozenSeries("v1", {1: 1.0, 2: 2.0, 3: 3.0}, ((1.0, 2.0),))
    assert _spa_status(config, short) == "missing"


# {
#   "責務": {"test_c6_uses_only_the_fixed_method": "C6は固定した手法だけで判定する"},
#   "戻り値": []
# }
def test_c6_uses_only_the_fixed_method_even_if_the_other_passes():
    from fx_trader.modes.promotion import _c6_status

    config = cfg()
    varied = [100.0 + (i % 3) for i in range(300)]
    dsr_ok = replace(data(), trials=10, var_sr=0.01)
    assert _c6_status(config, dsr_ok, SYMBOL, None, varied) == "pass"
    # 固定した手法がSPAなら、SPAの系列が無い時はDSRが合格でも欠損
    assert (
        _c6_status(config, replace(dsr_ok, c6_methods={SYMBOL: "spa"}), SYMBOL, None, varied)
        == "missing"
    )
    # 既定(DSR)で試行の数が無ければ、SPAが合格でも欠損(合格にしない)
    steps = [1.3 if i % 2 else 0.7 for i in range(300)]
    worse = [-1.0 + 0.3 * (-1) ** i for i in range(300)]
    only_spa = _with_series(steps, (tuple(worse),))
    frozen = only_spa.frozen[SYMBOL]
    assert _c6_status(config, only_spa, SYMBOL, frozen, steps) == "missing"
    spa_fixed = replace(only_spa, c6_methods={SYMBOL: "spa"})
    assert _c6_status(config, spa_fixed, SYMBOL, frozen, steps) == "pass"
