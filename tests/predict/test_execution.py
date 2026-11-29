import hashlib
from dataclasses import replace

import numpy as np
import pytest
from test_backtest import COSTS, NOON, flat, jst_ms, set_bar

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs, InstrumentCarry, simulate
from fx_trader.predict.decision import entry_cost
from fx_trader.predict.execution import (
    ExitState,
    Plan,
    Reprediction,
    execute,
    repredict_exit,
    step_exit,
)
from fx_trader.predict.series import Series

OLD_COUNT = 6960
OLD_DIGEST = "9b2ae975e107e54e520a5d64abefae080eb29b2a6089742a97d1612493f122ec"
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


# 2時から9時まで足を抜いて、7時の区切りをまたいで欠けで決済する取引を作る
def crossing_series(seed):
    series = random_series(seed)
    ts = series.ts_ms.copy()
    ts[ts >= jst_ms(2)] += 7 * 3_600_000
    return replace(series, ts_ms=ts)


# 決めた時間まで持つ方式と利益確定は、早めの換金を足す前のexecuteと同じ取引になる。
# 期待する値は、足す前のコードで同じ条件を実行して求めた
def test_hold_matches_old():
    found = []
    for series in (random_series(0), random_series(1), crossing_series(2)):
        for plan in (MARKET, LIMIT, Plan("market", 1.5, 5), Plan("limit", 1.5, 5)):
            for width, horizon_min in ((0.05, 30), (0.5, 15), (50.0, 600), (50.0, 1440)):
                for position in range(0, len(series.ts_ms), 3):
                    for direction in (1, -1):
                        trade = run(
                            series,
                            direction,
                            plan,
                            position=position,
                            width=width,
                            atr=0.02,
                            horizon_min=horizon_min,
                        )
                        if trade is not None:
                            found.append(trade)
    assert all(getattr(trade, "day_parts", ()) == () for trade in found)
    lines = (
        f"{item.entry_ms},{item.exit_ms},{item.direction},{item.entry_price:.9f},"
        f"{item.exit_price:.9f},{item.pnl_rate:.12f},{item.reason}"
        for item in found
    )
    digest = hashlib.sha256(";".join(lines).encode()).hexdigest()
    crossed = [item for item in found if item.entry_ms < jst_ms(7) <= item.exit_ms]
    reasons = {item.reason for item in found}
    assert reasons == {"stop", "gap", "close_all", "horizon", "end", "take_profit"}
    assert (len(found), len(crossed) > 0, digest) == (OLD_COUNT, True, OLD_DIGEST)


TRAIL = Plan("market", 0.0, 5, trail_start_atr=1.0, trail_gap_atr=0.5)
REPREDICT = Plan("market", 0.0, 5, repredict=True)


# 買いの値で指定した足を置く。売りは100を中心に上下を反対にする
def mirrored(series, index, direction, open_, high=None, low=None, close=None):
    high = open_ if high is None else high
    low = open_ if low is None else low
    close = open_ if close is None else close
    if direction < 0:
        open_, high, low, close = 200 - open_, 200 - low, 200 - high, 200 - close
    set_bar(series, index, open_, high=high, low=low, close=close)


# 位置2の始値で建て(建値は買い100.5、売り99.5)、位置3の高値で水準を102.25にする足
def raised(direction, size=20):
    series = flat(size)
    mirrored(series, 3, direction, 100.0, high=103.0, close=102.75)
    for index in range(4, size):
        mirrored(series, index, direction, 102.75)
    return series


def test_trail_uses_closed_bars():
    rng = np.random.default_rng(7)
    plan = Plan("market", 0.0, 5, trail_start_atr=0.5, trail_gap_atr=0.5)
    reasons = []
    for seed in range(3):
        series = random_series(seed)
        for position in range(0, len(series.ts_ms), 4):
            for direction in (1, -1):
                kwargs = {"position": position, "width": 0.5, "atr": 0.03}
                trade = run(series, direction, plan, **kwargs)
                if trade is None:
                    continue
                reasons.append(trade.reason)
                # 決済が決まった足以後の高値と安値を大きく変える。系列の最後の終値の決済は除く
                bar = int(np.searchsorted(series.ts_ms, trade.exit_ms))
                if bar == len(series.ts_ms):
                    continue
                high, low = series.high.copy(), series.low.copy()
                high[bar:] += rng.random(len(high) - bar) * 5
                low[bar:] -= rng.random(len(low) - bar) * 5
                changed = replace(series, high=high, low=low)
                assert run(changed, direction, plan, **kwargs) == trade
    assert reasons.count("trail") > 20


@pytest.mark.parametrize("direction", [1, -1])
def test_trail_no_same_bar_exit(direction):
    series = raised(direction)
    # 位置3の安値は、この足で上げた水準より下
    entry = 100.0 + direction * 0.5
    state, hit = step_exit(ExitState(), series, 2, direction, entry, 1.0, TRAIL, COSTS)
    assert (state.trail_level, hit) == (None, None)
    state, hit = step_exit(state, series, 3, direction, entry, 1.0, TRAIL, COSTS)
    assert hit is None
    assert state.trail_level == 100.0 + direction * 2.25
    assert state.best_quote == 100.0 + direction * 2.75
    assert step_exit(state, series, 4, direction, entry, 1.0, TRAIL, COSTS) == (state, None)
    trade = run(series, direction, TRAIL, horizon_min=10)
    assert (trade.reason, trade.exit_ms) == ("horizon", int(series.ts_ms[12]))


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(
    ("touching", "next_open", "price"),
    [
        # 水準を越えて開いた足は、その始値が最も不利
        ((101.0, 101.0, 101.0), 102.9, 100.5),
        # 始値が水準の内側なら、水準で決済する
        ((102.75, 102.75, 102.0), 103.0, 102.0),
        # 次の始値がさらに不利なら、次の始値で決済する
        ((102.75, 102.75, 102.0), 101.5, 101.0),
    ],
)
def test_trail_gap_price(direction, touching, next_open, price):
    series = raised(direction)
    open_, high, low = touching
    mirrored(series, 4, direction, open_, high=high, low=low)
    mirrored(series, 5, direction, next_open)
    trade = run(series, direction, TRAIL)
    assert (trade.reason, trade.exit_ms) == ("trail", int(series.ts_ms[5]))
    assert trade.exit_price == pytest.approx(price if direction > 0 else 200 - price)


@pytest.mark.parametrize("direction", [1, -1])
def test_trail_on_the_last_bar(direction):
    series = raised(direction, size=5)
    mirrored(series, 4, direction, 102.75, low=102.0)
    trade = run(series, direction, TRAIL)
    assert (trade.reason, trade.exit_ms) == ("trail", int(series.ts_ms[4]) + MINUTE_MS)
    assert trade.exit_price == pytest.approx(102.0 if direction > 0 else 98.0)


@pytest.mark.parametrize("direction", [1, -1])
def test_stop_comes_before_trail_in_the_same_bar(direction):
    series = raised(direction)
    # 位置4は、水準102.25と、損切りの水準99.5の両方に届く
    mirrored(series, 4, direction, 102.75, low=99.0)
    trade = run(series, direction, TRAIL, width=1.0)
    assert (trade.reason, trade.exit_ms) == ("stop", int(series.ts_ms[5]))
    assert trade.exit_price == pytest.approx(99.25 if direction > 0 else 100.75)


def test_trail_starts_only_beyond_the_start_width():
    series = flat(6)
    # 決済する側の気配がちょうど101.5では、利益が幅を超えていない
    set_bar(series, 2, 100.0, high=101.75)
    state, _ = step_exit(ExitState(), series, 2, 1, 100.5, 1.0, TRAIL, COSTS)
    assert state == ExitState(101.5, None)
    set_bar(series, 3, 100.0, high=102.25)
    state, _ = step_exit(state, series, 3, 1, 100.5, 1.0, TRAIL, COSTS)
    assert state == ExitState(102.0, 101.5)
    # 有利な気配と水準は、不利な側へ戻らない
    later_state, hit = step_exit(state, series, 4, 1, 100.5, 1.0, TRAIL, COSTS)
    assert (later_state, hit) == (state, 101.5)
    without, _ = step_exit(ExitState(), series, 3, 1, 100.5, 1.0, MARKET, COSTS)
    assert without.trail_level is None


# 手数料と決済のすべりを引く前の利益だけが開始の幅を超えても、追いかけ始めない
@pytest.mark.parametrize("direction", [1, -1])
def test_trail_counts_profit_after_costs(direction):
    series = flat(6)
    entry = 100.0 + direction * 0.5
    # 最も有利な気配は建値から1.4。費用を引くと約0.95で、幅の1.0を超えない
    mirrored(series, 3, direction, 100.0, high=102.15)
    state, _ = step_exit(ExitState(), series, 3, direction, entry, 1.0, TRAIL, COSTS)
    assert state == ExitState(100.0 + direction * 1.9, None)
    free = Costs(0.0, 0.0)
    state, _ = step_exit(ExitState(), series, 3, direction, entry, 1.0, TRAIL, free)
    assert state.trail_level == 100.0 + direction * 1.4


@pytest.mark.parametrize("direction", [1, -1])
def test_trail_ignores_the_limit_entry_bar(direction):
    series = flat(20)
    # 指値で建てた足は高値と安値の順が分からないので、有利な気配に数えない
    mirrored(series, 2, direction, 100.0, high=103.0, low=99.25)
    plan = Plan("limit", 0.0, 5, trail_start_atr=1.0, trail_gap_atr=0.5)
    trade = run(series, direction, plan, horizon_min=10)
    assert trade.entry_ms == int(series.ts_ms[2])
    assert trade.reason == "horizon"


def test_trail_needs_atr():
    assert run(flat(20), 1, TRAIL, atr=np.nan) is None
    assert run(flat(20), 1, TRAIL, atr=0.0) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"trail_start_atr": 1.0},
        {"trail_gap_atr": -0.5},
        {"trail_start_atr": -1.0, "trail_gap_atr": 0.5},
        {"trail_start_atr": float("nan"), "trail_gap_atr": 0.5},
        {"trail_gap_atr": float("nan")},
    ],
)
def test_rejects_an_invalid_trail(changes):
    with pytest.raises(ValueError):
        Plan("market", 0.0, 5, **changes)


# 位置3以後の値を指定の値にした足。位置2の始値で建てる
def moved(direction, price, size=80):
    series = flat(size)
    for index in range(3, size):
        mirrored(series, index, direction, price)
    return series


# (予測の時刻τ−1分に始まる足の次の足の位置, 向き, 期待値)の一覧から合図を作る。
# 位置kの合図の予測の時刻は、位置kの足の開始
def signals_at(series, *rows):
    return Reprediction(
        np.array([series.ts_ms[position] for position, _, _ in rows], dtype=np.int64),
        np.array([direction for _, direction, _ in rows], dtype=np.int8),
        np.array([ev for _, _, ev in rows], dtype=np.float64),
    )


def repredicted(series, direction, signals, horizon_min=60):
    return execute(
        series, 0, direction, 50.0, 1.0, horizon_min, REPREDICT, COSTS, reprediction=signals
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_repredict_exits_at_the_second_bar_after_the_decision(direction):
    series = moved(direction, 103.0)
    signals = signals_at(series, (6, -direction, -direction * 5.0))
    trade = repredicted(series, direction, signals)
    assert (trade.reason, trade.exit_ms) == ("repredict", int(series.ts_ms[7]))
    assert trade.exit_price == (102.5 if direction > 0 else 97.5)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(
    ("signal_side", "ev_side", "size", "exits"),
    [
        # 同じ向きで、残りの期待値が費用を超えれば持ち続ける
        (1, 1, 10.0, False),
        # 同じ向きでも、残りの期待値が費用以下なら決済する
        (1, 1, 0.5, True),
        # 向きのない合図は、期待値の向きで比べる
        (0, 1, 10.0, False),
        (0, -1, 10.0, True),
        # 反対の向きの合図は、期待値の符号によらず負とする
        (-1, 1, 10.0, True),
    ],
)
def test_repredict_uses_the_edge_of_the_position(direction, signal_side, ev_side, size, exits):
    series = moved(direction, 103.0)
    signals = signals_at(series, (6, signal_side * direction, ev_side * direction * size))
    trade = repredicted(series, direction, signals)
    assert trade.reason == ("repredict" if exits else "horizon")


@pytest.mark.parametrize("direction", [1, -1])
def test_repredict_scales_the_edge_by_the_remaining_time(direction):
    series = moved(direction, 103.0)
    cost = float(entry_cost(103.0 if direction > 0 else 97.0, 0.5, COSTS))
    # 残りが30.5分以下で、期待値×残り÷60が費用以下になる
    ev = direction * cost * 60 / 30.5
    signals = signals_at(series, *((index, direction, ev) for index in range(80)))
    trade = repredicted(series, direction, signals)
    # 時間の期限は位置62。残り30分の予測の時刻は位置32で、1分後の位置33の始値で決済する
    assert (trade.reason, trade.exit_ms) == ("repredict", int(series.ts_ms[33]))


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("price", [100.0, 101.0, 101.1])
def test_repredict_needs_profit(direction, price):
    # 101.1は手数料の前の利益はあるが、費用を引くと損になる
    series = moved(direction, price)
    signals = signals_at(series, *((index, -direction, -direction * 9.0) for index in range(80)))
    trade = repredicted(series, direction, signals)
    assert (trade.reason, trade.exit_ms) == ("horizon", int(series.ts_ms[62]))


@pytest.mark.parametrize("direction", [1, -1])
def test_repredict_ignores_signals_up_to_the_entry(direction):
    series = moved(direction, 103.0)
    # 建てた足(位置2)の値も利益が出る値にして、合図の時刻だけで除くことを確かめる
    mirrored(series, 1, direction, 103.0)
    mirrored(series, 2, direction, 100.0, high=103.0, close=103.0)
    opposite = (-direction, -direction * 9.0)
    # 予測の時刻が約定の足の開始以前の合図は、建てた後の予想ではない
    signals = signals_at(series, (1, *opposite), (2, *opposite))
    assert repredicted(series, direction, signals).reason == "horizon"
    trade = repredicted(series, direction, signals_at(series, (3, *opposite)))
    assert (trade.reason, trade.exit_ms) == ("repredict", int(series.ts_ms[4]))


def test_repredict_future_signals_ignored():
    rng = np.random.default_rng(11)
    reasons = []
    for seed in range(3):
        series = random_series(seed)
        size = len(series.ts_ms)
        signals = Reprediction(
            series.ts_ms.copy(),
            rng.integers(-1, 2, size).astype(np.int8),
            rng.normal(0.0, 0.3, size),
        )
        for position in range(0, size, 4):
            for direction in (1, -1):
                arguments = (series, position, direction, 0.5, 0.03, 60, REPREDICT, COSTS)
                trade = execute(*arguments, reprediction=signals)
                if trade is None:
                    continue
                reasons.append(trade.reason)
                # 決済を決めた予測の時刻τより後の合図を、全部変える
                after = signals.ts_ms > trade.exit_ms - MINUTE_MS
                changed = Reprediction(
                    signals.ts_ms,
                    np.where(after, -direction, signals.direction).astype(np.int8),
                    np.where(after, -direction * 9.0, signals.ev),
                )
                assert execute(*arguments, reprediction=changed) == trade
    assert reasons.count("repredict") > 20


# 当日の終わりの合図は次の3時30分までの期待値なので、1440分の割合で縮めない
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(("ratio", "reason"), [(1.2, "end"), (0.8, "repredict")])
def test_repredict_scales_the_end_of_day_edge_by_its_own_span(direction, ratio, reason):
    series = moved(direction, 103.0)
    cost = float(entry_cost(103.0 if direction > 0 else 97.0, 0.5, COSTS))
    signals = signals_at(series, (6, direction, direction * ratio * cost))
    trade = repredicted(series, direction, signals, horizon_min=1440)
    assert trade.reason == reason


# 判定は予測の時刻τより前に終わった足だけを使う。τに始まる足から後の終値と
# スプレッドを変えても、決済の時刻と理由は同じ
@pytest.mark.parametrize("direction", [1, -1])
def test_repredict_reads_no_bar_from_the_decision_time(direction):
    series = moved(direction, 103.0)
    signals = signals_at(series, (6, -direction, -direction * 5.0))
    trade = repredicted(series, direction, signals)
    bar = int(np.searchsorted(series.ts_ms, trade.exit_ms))
    assert (trade.reason, bar) == ("repredict", 7)
    # 決済する足の1本前がτに始まる足。損の値と大きなスプレッドにする。
    # 損切りの幅(50)には届かない
    close, spread = series.close.copy(), series.spread.copy()
    close[bar - 1 :] = 100.0 - direction * 10.0
    spread[bar - 1 :] = 20.0
    changed = repredicted(replace(series, close=close, spread=spread), direction, signals)
    assert (changed.reason, changed.exit_ms) == (trade.reason, trade.exit_ms)


# 1日後の利益は、それまでに越えた区切りの持ち越しの費用を引いて数える
@pytest.mark.parametrize("direction", [1, -1])
def test_repredict_day_profit_subtracts_the_accrued_carry(direction):
    series = moved(direction, 103.0, size=1300)
    # 費用は建値の2%で、価格の利益(約1.8)より大きい
    carry = InstrumentCarry(0.02, 0.02, None)

    # {
    #   "責務": {"exited": "指定の位置に反対の合図がある場合の取引を返す"},
    #   "処理": ["1日後の版として、指定の持ち越しの費用で模擬する"],
    #   "引数": {"position": "合図の位置", "carried": "持ち越しの費用。Noneは費用なし"},
    #   "戻り値": {"trade": "取引"}
    # }
    def exited(position, carried):
        signals = signals_at(series, (position, -direction, -direction * 9.0))
        return execute(
            series,
            0,
            direction,
            50.0,
            1.0,
            11440,
            REPREDICT,
            COSTS,
            market="fx",
            carry=carried,
            reprediction=signals,
        )

    boundary = int(np.searchsorted(series.ts_ms, jst_ms(7, day=11)))
    # 区切りの前は費用がまだないので、決済する
    assert exited(boundary - 10, carry).reason == "repredict"
    # 区切りの後は、費用を引くと損なので持ち続ける
    assert exited(boundary + 10, carry).reason != "repredict"
    assert exited(boundary + 10, None).reason == "repredict"


def test_repredict_requires_signals():
    with pytest.raises(ValueError):
        execute(flat(20), 0, 1, 50.0, 1.0, 60, REPREDICT, COSTS)


@pytest.mark.parametrize(
    ("ts_ms", "direction", "ev"),
    [([2, 1], [1, 1], [0.0, 0.0]), ([1, 1], [1, 1], [0.0, 0.0]), ([1, 2], [1], [0.0, 0.0])],
)
def test_rejects_invalid_reprediction(ts_ms, direction, ev):
    with pytest.raises(ValueError):
        Reprediction(np.array(ts_ms), np.array(direction), np.array(ev))


def test_repredict_exit_conditions():
    assert repredict_exit(0.1, 2.0, 30, 60, 1.0)
    assert not repredict_exit(0.1, 2.0, 31, 60, 1.0)
    assert repredict_exit(0.1, -2.0, 60, 60, 1.0)
    assert not repredict_exit(0.0, -2.0, 60, 60, 1.0)
    assert not repredict_exit(-0.1, -2.0, 60, 60, 1.0)
    assert not repredict_exit(0.1, float("nan"), 30, 60, 1.0)
    assert not repredict_exit(float("nan"), -2.0, 30, 60, 1.0)
    # 残りが合図の分より長くても、期待値は大きくしない
    assert repredict_exit(0.1, 0.8, 120, 60, 1.0)


# {
#   "責務": {
#     "test_repredict_takes_the_cost_of_the_decision_bar": "費用を判定の足の値にすることを確認する"
#   },
#   "処理": ["判定の足だけスプレッドを変えて、費用の前後の期待値で調べる"],
#   "引数": {
#     "direction": "建玉の向き",
#     "ratio": "費用に対する期待値の比",
#     "exits": "決済する場合はTrue"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(("ratio", "exits"), [(0.999, True), (1.001, False)])
def test_repredict_takes_the_cost_of_the_decision_bar(direction, ratio, exits):
    series = moved(direction, 103.0)
    spread = series.spread.copy()
    # 合図の位置6の予測の時刻は位置6の足の開始。位置5の足だけ費用を大きくする
    spread[5] = 0.8
    series = replace(series, spread=spread)
    cost = float(entry_cost(series.close[5], 0.8, COSTS))
    assert cost > float(entry_cost(series.close[5], 0.5, COSTS)) * 1.01
    # 期限(位置62)までの56分を、合図の表す60分で割って縮める
    ev = direction * cost * 60 / 56 * ratio
    trade = repredicted(series, direction, signals_at(series, (6, direction, ev)))
    assert (trade.reason == "repredict") is exits
