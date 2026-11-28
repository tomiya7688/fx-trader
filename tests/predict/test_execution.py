import numpy as np
import pytest
from test_backtest import COSTS, NOON, flat, jst_ms, set_bar

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs, simulate
from fx_trader.predict.execution import Plan, execute
from fx_trader.predict.series import Series

MARKET = Plan("market", 0.0, 5)
LIMIT = Plan("limit", 0.0, 5)
# flatの足(中値100、スプレッド0.5)の指値は、買いが99.75、売りが100.25。
# この安値と高値は、気配が指値を0.25通り抜ける
THROUGH = {1: {"low": 99.25}, -1: {"high": 100.75}}


def run(series, direction, plan, position=0, width=50.0, atr=1.0, horizon_min=60, costs=COSTS):
    return execute(series, position, direction, width, atr, horizon_min, plan, costs)


def pass_through(series, index, direction):
    set_bar(series, index, 100.0, **{"high": 100.0, "low": 100.0, **THROUGH[direction]})


def random_series(seed, size=400):
    rng = np.random.default_rng(seed)
    # ときどき分を飛ばして、欠けを作る。3時30分と建てない時間帯をまたぐ時刻から始める
    steps = np.where(rng.random(size) < 0.01, 3, 1)
    ts = jst_ms(1, 30) + np.cumsum(steps).astype(np.int64) * MINUTE_MS
    mid = 150.0 + np.cumsum(rng.normal(0.0, 0.03, size + 1))
    open_, close = mid[:-1], mid[1:]
    high = np.maximum(open_, close) + rng.random(size) * 0.03
    low = np.minimum(open_, close) - rng.random(size) * 0.03
    return Series(ts, open_, high, low, close, 0.002 + rng.random(size) * 0.01)


def test_market_matches_backtest():
    reasons = set()
    for seed in range(4):
        series = random_series(seed)
        size = len(series.ts_ms)
        for width, horizon_min in ((0.05, 30), (0.5, 15), (50.0, 600)):
            widths = np.full(size, width)
            for position in range(size):
                for direction in (1, -1):
                    expected = simulate(
                        series,
                        [(position, direction)],
                        horizon_min=horizon_min,
                        stop=widths,
                        costs=COSTS,
                    )
                    # 利益確定がなければ、ATRは使わない
                    trade = execute(
                        series,
                        position,
                        direction,
                        widths[position],
                        np.nan,
                        horizon_min,
                        MARKET,
                        COSTS,
                    )
                    assert ([] if trade is None else [trade]) == expected
                    reasons.add(None if trade is None else trade.reason)
    # 建てない場合と、すべての決済の理由を比べた
    assert reasons == {None, "stop", "gap", "close_all", "horizon", "end"}


@pytest.mark.parametrize(
    ("direction", "limit", "touching", "through"),
    # 合図の足は中値150.00、スプレッド0.02。touchingは気配がちょうど指値の安値か高値で、
    # 浮動小数点の計算では指値を少し越える
    [(1, 149.99, 149.98, 149.97), (-1, 150.01, 150.02, 150.03)],
)
def test_limit_needs_price_through(direction, limit, touching, through):
    series = flat(20)
    for index in range(20):
        set_bar(series, index, 150.0, spread=0.02)
    extreme = "low" if direction > 0 else "high"
    for index, value in ((2, touching), (3, through)):
        set_bar(series, index, 150.0, spread=0.02, **{"high": 150.0, "low": 150.0, extreme: value})
    trade = run(series, direction, LIMIT)
    assert trade.entry_ms == int(series.ts_ms[3])
    assert trade.entry_price == pytest.approx(limit, abs=1e-9)
    assert trade.direction == direction


@pytest.mark.parametrize("direction", [1, -1])
def test_limit_expires(direction):
    series = flat(20)
    # 有効な足は位置2から6の5本。位置1と7で通り抜けても約定しない
    pass_through(series, 1, direction)
    pass_through(series, 7, direction)
    assert run(series, direction, LIMIT) is None
    pass_through(series, 6, direction)
    assert run(series, direction, LIMIT).entry_ms == int(series.ts_ms[6])


@pytest.mark.parametrize("direction", [1, -1])
def test_limit_price_comes_from_the_signal_bar(direction):
    series = flat(20)
    # 合図の足(位置3)の終値とスプレッドから指値を決める。後の足の値は使わない
    set_bar(series, 3, 90.0, high=101.0, low=90.0, close=101.0, spread=1.0)
    for index in range(4, 20):
        set_bar(series, index, 101.0, spread=0.5)
    extreme = {"low": 99.0} if direction > 0 else {"high": 103.0}
    set_bar(series, 6, 101.0, **{"high": 101.0, "low": 101.0, **extreme})
    trade = run(series, direction, LIMIT, position=3)
    assert trade.entry_price == (100.5 if direction > 0 else 101.5)
    assert trade.entry_ms == int(series.ts_ms[6])


@pytest.mark.parametrize("direction", [1, -1])
def test_limit_entry_has_no_spread_cost(direction):
    series = flat(20)
    pass_through(series, 2, direction)
    costs = Costs(fee_rate=0.0, slippage_spreads=0.5)
    market = run(series, direction, MARKET, horizon_min=5, costs=costs)
    limit = run(series, direction, LIMIT, horizon_min=5, costs=costs)
    assert (limit.reason, limit.exit_ms, limit.exit_price) == (
        "horizon",
        market.exit_ms,
        market.exit_price,
    )
    assert limit.entry_ms == market.entry_ms
    # 半スプレッド0.25の2回分と、すべり0.25
    gain = direction * (market.entry_price - limit.entry_price)
    assert gain == 0.75
    assert limit.pnl_rate * limit.entry_price == pytest.approx(
        market.pnl_rate * market.entry_price + gain
    )


def test_limit_entry_charges_fees_only():
    series = flat(20)
    pass_through(series, 2, 1)
    trade = run(series, 1, LIMIT, horizon_min=5)
    assert (trade.entry_price, trade.exit_price) == (99.75, 99.5)
    assert trade.pnl_rate == pytest.approx((-0.25 - 0.001 * 199.25) / 99.75)


def test_limit_horizon_starts_at_the_fill_bar():
    series = flat(30)
    pass_through(series, 4, 1)
    trade = run(series, 1, LIMIT, horizon_min=5)
    assert (trade.reason, trade.exit_ms) == ("horizon", int(series.ts_ms[9]))


@pytest.mark.parametrize("minutes", [[0, 1, 3, 4, 5, 6, 7], [0, 1, 2, 4, 5, 6, 7]])
def test_limit_is_cancelled_by_a_missing_bar(minutes):
    series = flat(0, minutes=minutes)
    # 欠け(最初の足の欠けと、途中の欠け)より後で通り抜けても約定しない
    pass_through(series, 4, 1)
    assert run(series, 1, LIMIT) is None


@pytest.mark.parametrize(
    ("hour", "minute", "through", "entered"),
    # 位置0の合図の注文は、2分後の足から有効。throughは通り抜ける足の位置
    [
        (2, 59, 2, True),
        (2, 59, 3, False),
        (3, 0, 2, False),
        (6, 59, 3, False),
        (7, 0, 2, True),
    ],
)
def test_limit_entry_window(hour, minute, through, entered):
    series = flat(10, start=jst_ms(hour, minute) - 2 * MINUTE_MS)
    pass_through(series, through, 1)
    assert (run(series, 1, LIMIT) is not None) == entered


@pytest.mark.parametrize("direction", [1, -1])
def test_limit_stop_on_the_fill_bar(direction):
    series = flat(20)
    # 指値99.75か100.25で建て、同じ足で幅1.0の損切りの水準まで届く
    extreme = {"low": 98.0} if direction > 0 else {"high": 102.0}
    set_bar(series, 2, 100.0, **{"high": 100.0, "low": 100.0, **extreme})
    trade = run(series, direction, LIMIT, width=1.0)
    assert (trade.reason, trade.exit_ms) == ("stop", int(series.ts_ms[3]))


@pytest.mark.parametrize(
    ("direction", "target", "touching", "through"),
    # 建値100.5か99.5から、ATR1.0の1.5倍離れた指値
    [(1, 102.0, 102.25, 102.5), (-1, 98.0, 97.75, 97.5)],
)
def test_take_profit_fills_at_limit(direction, target, touching, through):
    series = flat(20)
    extreme = "high" if direction > 0 else "low"
    for index, value in ((4, touching), (6, through)):
        set_bar(series, index, 100.0, **{"high": 100.0, "low": 100.0, extreme: value})
    trade = run(series, direction, Plan("market", 1.5, 5))
    entry = trade.entry_price
    assert (trade.reason, trade.exit_price) == ("take_profit", target)
    # 約定が分かるのは、届いた足が終わった時刻
    assert trade.exit_ms == int(series.ts_ms[6]) + MINUTE_MS
    assert trade.pnl_rate == pytest.approx(
        (direction * (target - entry) - 0.001 * (entry + target)) / entry
    )
    for value in (trade.entry_ms, trade.exit_ms, trade.direction):
        assert type(value) is int
    for value in (trade.entry_price, trade.exit_price, trade.pnl_rate):
        assert type(value) is float


@pytest.mark.parametrize(
    ("direction", "mid", "entry_extreme", "target", "touching", "through"),
    # スプレッド0.02で、150.00か150.03の指値で建て、利益確定は0.01先。
    # touchingは気配がちょうど利益確定の指値の安値か高値で、浮動小数点の計算では少し越える
    [
        (1, 150.01, 149.98, 150.01, 150.02, 150.03),
        (-1, 150.02, 150.05, 150.02, 150.01, 150.00),
    ],
)
def test_take_profit_needs_price_through(direction, mid, entry_extreme, target, touching, through):
    series = flat(20)
    for index in range(20):
        set_bar(series, index, mid, spread=0.02)
    near, far = ("low", "high") if direction > 0 else ("high", "low")
    for index, side, value in ((2, near, entry_extreme), (4, far, touching), (6, far, through)):
        set_bar(series, index, mid, spread=0.02, **{"high": mid, "low": mid, side: value})
    trade = run(series, direction, Plan("limit", 1.0, 5), atr=0.01)
    assert (trade.reason, trade.exit_ms) == ("take_profit", int(series.ts_ms[7]))
    assert trade.exit_price == pytest.approx(target, abs=1e-9)


def test_take_profit_on_the_market_entry_bar():
    series = flat(20)
    set_bar(series, 2, 100.0, high=103.0)
    trade = run(series, 1, Plan("market", 1.5, 5))
    assert (trade.reason, trade.exit_ms) == ("take_profit", int(series.ts_ms[3]))


def test_take_profit_skips_the_limit_fill_bar():
    series = flat(20)
    # 同じ足の高値は、指値の約定より前かもしれないので使わない
    set_bar(series, 2, 100.0, high=103.0, low=99.25)
    plan = Plan("limit", 1.5, 5)
    assert run(series, 1, plan, horizon_min=5).reason == "horizon"
    set_bar(series, 3, 100.0, high=103.0)
    trade = run(series, 1, plan, horizon_min=5)
    assert (trade.reason, trade.exit_price) == ("take_profit", 101.25)
    assert trade.exit_ms == int(series.ts_ms[4])


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("entry", ["market", "limit"])
def test_stop_wins_when_both_touched(direction, entry):
    series = flat(20)
    pass_through(series, 2, direction)
    set_bar(series, 4, 100.0, high=103.0, low=97.0)
    # 次の足で利益確定に届いても、損切りが先
    set_bar(series, 5, 100.0, high=103.0, low=97.0)
    trade = run(series, direction, Plan(entry, 1.5, 5), width=2.0)
    assert (trade.reason, trade.exit_ms) == ("stop", int(series.ts_ms[5]))


def test_stop_wins_on_the_last_bar():
    series = flat(6)
    set_bar(series, 5, 100.0, high=103.0, low=97.0)
    assert run(series, 1, Plan("market", 1.5, 5), width=2.0).reason == "stop"


def test_open_exit_comes_before_take_profit():
    series = flat(20)
    set_bar(series, 5, 100.0, high=103.0)
    trade = run(series, 1, Plan("market", 1.5, 5), horizon_min=3)
    assert (trade.reason, trade.exit_ms) == ("horizon", int(series.ts_ms[5]))


# {
#   "責務": {"open_exit_case": "指定の理由で、足の始値の成行の決済になる系列を作る"},
#   "処理": [
#     "決済する足の価格を指定の中値にする",
#     "欠けは1分の飛び、時間は建ててから3分、全決済は3時30分で起こす"
#   ],
#   "引数": {"reason": "gap、horizon、close_allのどれか", "mid": "決済する足の中値"},
#   "戻り値": ["系列", "時間幅(分)", "決済する足の位置"]
# }
def open_exit_case(reason, mid):
    if reason == "gap":
        series, horizon, bar = flat(0, minutes=[0, 1, 2, 3, 5, 6]), 600, 4
    elif reason == "horizon":
        series, horizon, bar = flat(10), 3, 5
    else:
        # 位置2の足が2時59分に始まるので、位置33が3時30分
        series, horizon, bar = flat(40, start=jst_ms(2, 57)), 600, 33
    set_bar(series, bar, mid)
    return series, horizon, bar


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("reason", ["gap", "horizon", "close_all"])
@pytest.mark.parametrize("entry", ["market", "limit"])
def test_favourable_market_exit_is_capped_at_the_target(direction, reason, entry):
    # 利益確定の指値は建値から2.0先。決済する足の始値は、指値より有利な側へ大きく離す
    series, horizon, bar = open_exit_case(reason, 100.0 + direction * 6.0)
    if entry == "limit":
        pass_through(series, 2, direction)
    trade = run(series, direction, Plan(entry, 2.0, 5), horizon_min=horizon)
    target = trade.entry_price + direction * 2.0
    assert (trade.reason, trade.exit_ms) == (reason, int(series.ts_ms[bar]))
    assert trade.exit_price == target
    assert type(trade.exit_price) is float
    assert trade.pnl_rate == pytest.approx(
        (2.0 - 0.001 * (trade.entry_price + target)) / trade.entry_price
    )
    # 利益確定がなければ、始値の成行のまま
    plain = run(series, direction, Plan(entry, 0.0, 5), horizon_min=horizon)
    assert plain.reason == reason
    assert plain.exit_price == 100.0 + direction * (6.0 - 0.5)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("reason", ["gap", "horizon", "close_all"])
def test_unfavourable_market_exit_keeps_the_open_price(direction, reason):
    series, horizon, _ = open_exit_case(reason, 100.0 - direction * 6.0)
    trade = run(series, direction, Plan("market", 2.0, 5), horizon_min=horizon)
    assert trade.reason == reason
    assert trade.exit_price == 100.0 - direction * (6.0 + 0.5)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(("move", "capped"), [(6.0, True), (1.0, False)])
def test_series_end_exit_is_capped_only_when_favourable(direction, move, capped):
    series = flat(3)
    # 指値で建てた最後の足は利益確定の対象外で、終値の成行になる
    mid = 100.0 + direction * move
    high = max(mid, 100.75 if direction < 0 else 100.0)
    low = min(mid, 99.25 if direction > 0 else 100.0)
    set_bar(series, 2, 100.0, high=high, low=low, close=mid)
    trade = run(series, direction, Plan("limit", 2.0, 5))
    assert trade.reason == "end"
    target = trade.entry_price + direction * 2.0
    market = mid - direction * 0.5
    assert trade.exit_price == (target if capped else market)


@pytest.mark.parametrize("plan", [MARKET, LIMIT])
def test_no_trade(plan):
    series = flat(20)
    pass_through(series, 2, 1)
    assert run(series, 0, plan) is None
    for width in (np.nan, 0.0, -1.0):
        assert run(series, 1, plan, width=width) is None
    # 利益確定を置く場合は、ATRが必要
    with_target = Plan(plan.entry, 1.5, 5)
    for atr in (np.nan, 0.0, -1.0):
        assert run(series, 1, with_target, atr=atr) is None
    # 約定する足が系列の後
    assert run(series, 1, plan, position=19) is None


def test_limit_filled_on_the_last_bar():
    series = flat(3)
    pass_through(series, 2, 1)
    trade = run(series, 1, LIMIT)
    assert (trade.reason, trade.exit_price) == ("end", 99.5)
    assert trade.exit_ms == int(series.ts_ms[-1]) + MINUTE_MS


@pytest.mark.parametrize("position", [-1, 10])
def test_rejects_position_outside_the_series(position):
    with pytest.raises(IndexError):
        run(flat(10, start=NOON), 1, MARKET, position=position)


@pytest.mark.parametrize(
    ("entry", "take_profit_atr", "limit_minutes"),
    [("stop", 0.0, 5), ("market", -1.0, 5), ("market", np.nan, 5), ("limit", 0.0, 0)],
)
def test_rejects_an_invalid_plan(entry, take_profit_atr, limit_minutes):
    with pytest.raises(ValueError):
        Plan(entry, take_profit_atr, limit_minutes)
