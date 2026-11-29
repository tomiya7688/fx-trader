from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pipeline_data import REAL_CONFIG

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.backtest import (
    Carry,
    Costs,
    InstrumentCarry,
    Trade,
    carry_days,
    day_parts,
    simulate,
)
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import trading_day

JST = timezone(timedelta(hours=9))
# 足の値は2進数で割り切れる値にする。半スプレッド0.25とすべり0.25で、片道の費用は0.5
COSTS = Costs(fee_rate=0.001, slippage_spreads=0.5)


def jst_ms(hour, minute=0, day=10):
    return to_ms(datetime(2024, 1, day, hour, minute, tzinfo=JST))


NOON = jst_ms(12)


def flat(n, start=NOON, minutes=None):
    offsets = np.arange(n) if minutes is None else np.array(minutes)
    ts = start + offsets.astype(np.int64) * MINUTE_MS
    size = len(ts)
    return Series(ts, *(np.full(size, 100.0) for _ in range(4)), np.full(size, 0.5))


def set_bar(series, index, open_, high=None, low=None, close=None, spread=0.5):
    series.open[index] = open_
    series.high[index] = open_ if high is None else high
    series.low[index] = open_ if low is None else low
    series.close[index] = open_ if close is None else close
    series.spread[index] = spread


def run(series, signals, horizon_min=60, stop=50.0, costs=COSTS):
    widths = np.full(len(series.ts_ms), stop)
    return simulate(series, signals, horizon_min=horizon_min, stop=widths, costs=costs)


@pytest.mark.parametrize(("direction", "entry", "exit_"), [(1, 100.5, 99.5), (-1, 99.5, 100.5)])
def test_costs(direction, entry, exit_):
    series = flat(20)
    (trade,) = run(series, [(0, direction)], horizon_min=5)
    # 予測の時刻の1分後に始まる足で約定する
    assert trade.entry_ms == int(series.ts_ms[2])
    assert trade.exit_ms == int(series.ts_ms[7])
    assert trade.direction == direction
    assert trade.entry_price == entry
    assert trade.exit_price == exit_
    # 往復のスプレッド0.5とすべり0.5、両方の約定の手数料
    assert trade.pnl_rate == pytest.approx((-1.0 - 0.001 * 200.0) / entry)
    assert trade.pnl_rate < 0


def test_trade_values_are_python_types():
    series = flat(20)
    signals = [(np.int64(0), np.int8(1))]
    (trade,) = run(series, signals, horizon_min=5)
    for value in (trade.entry_ms, trade.exit_ms, trade.direction):
        assert type(value) is int
    for value in (trade.entry_price, trade.exit_price, trade.pnl_rate):
        assert type(value) is float


@pytest.mark.parametrize(
    ("next_open", "exit_price"),
    # 水準98.5が最も不利な場合と、次の足の始値の買値が最も不利な場合
    [(99.0, 98.25), (97.0, 96.5)],
)
def test_stop(next_open, exit_price):
    series = flat(20)
    # 建値100.5、損切りの水準98.5。買値の安値がちょうど届く
    set_bar(series, 4, 100.0, low=98.75)
    set_bar(series, 5, next_open)
    (trade,) = run(series, [(0, 1)], stop=2.0)
    assert trade.reason == "stop"
    assert trade.exit_ms == int(series.ts_ms[5])
    assert trade.exit_price == exit_price
    assert trade.pnl_rate == pytest.approx(
        (exit_price - 100.5 - 0.001 * (100.5 + exit_price)) / 100.5
    )


@pytest.mark.parametrize(("next_open", "exit_price"), [(100.0, 101.75), (103.0, 103.5)])
def test_stop_short(next_open, exit_price):
    series = flat(20)
    # 建値99.5、損切りの水準101.5。売値の高値がちょうど届く
    set_bar(series, 4, 100.0, high=101.25)
    set_bar(series, 5, next_open)
    (trade,) = run(series, [(0, -1)], stop=2.0)
    assert trade.reason == "stop"
    assert trade.exit_ms == int(series.ts_ms[5])
    assert trade.exit_price == exit_price
    assert trade.pnl_rate == pytest.approx((99.5 - exit_price - 0.001 * (99.5 + exit_price)) / 99.5)


@pytest.mark.parametrize(("direction", "high", "low"), [(1, 100.0, 98.76), (-1, 101.24, 100.0)])
def test_stop_not_reached(direction, high, low):
    series = flat(20)
    set_bar(series, 4, 100.0, high=high, low=low)
    (trade,) = run(series, [(0, direction)], horizon_min=5, stop=2.0)
    assert trade.reason == "horizon"


def test_stop_uses_the_spread_of_the_filling_bar():
    series = flat(20)
    set_bar(series, 4, 100.0, low=98.0)
    set_bar(series, 5, 97.0, spread=1.0)
    (trade,) = run(series, [(0, 1)], stop=2.0)
    # 次の足の買値96.5に、その足のスプレッドの半分のすべりを足す
    assert trade.exit_price == 96.0


def test_stop_on_entry_bar():
    series = flat(20)
    set_bar(series, 2, 100.0, low=98.0)
    (trade,) = run(series, [(0, 1)], stop=2.0)
    assert (trade.reason, trade.exit_ms) == ("stop", int(series.ts_ms[3]))


@pytest.mark.parametrize(
    ("direction", "high", "low", "close", "exit_price"),
    [(1, 100.0, 97.0, 97.5, 97.0), (-1, 103.0, 100.0, 102.5, 103.0)],
)
def test_stop_on_last_bar(direction, high, low, close, exit_price):
    series = flat(6)
    set_bar(series, 5, 100.0, high=high, low=low, close=close)
    (trade,) = run(series, [(0, direction)], stop=2.0)
    # 次の足の代わりに終値を使う
    assert trade.reason == "stop"
    assert trade.exit_price == exit_price
    assert trade.exit_ms == int(series.ts_ms[-1]) + MINUTE_MS


def test_stop_comes_before_horizon():
    series = flat(20)
    set_bar(series, 6, 100.0, low=98.0)
    (trade,) = run(series, [(0, 1)], horizon_min=5, stop=2.0)
    assert (trade.reason, trade.exit_ms) == ("stop", int(series.ts_ms[7]))


def test_horizon_exit():
    series = flat(20)
    set_bar(series, 5, 103.0)
    (trade,) = run(series, [(0, 1)], horizon_min=3)
    assert trade.reason == "horizon"
    assert trade.exit_ms == trade.entry_ms + 3 * MINUTE_MS
    assert trade.exit_price == 102.5


@pytest.mark.parametrize(
    ("hour", "minute", "entered"),
    [(2, 59, True), (3, 0, False), (3, 30, False), (6, 59, False), (7, 0, True)],
)
def test_entry_window(hour, minute, entered):
    # 位置0の合図は、2分後の足で約定する
    series = flat(10, start=jst_ms(hour, minute) - 2 * MINUTE_MS)
    assert len(run(series, [(0, 1)])) == int(entered)


def test_trading_hours():
    series = flat(60, start=jst_ms(2, 50))
    # 3時ちょうどに約定する合図(位置8)は建てず、2時59分の約定は3時30分に決済する
    assert run(series, [(8, 1)], horizon_min=120) == []
    (trade,) = run(series, [(7, 1)], horizon_min=120)
    assert trade.entry_ms == jst_ms(2, 59)
    assert (trade.reason, trade.exit_ms) == ("close_all", jst_ms(3, 30))


def test_close_all_is_the_next_one_after_entry():
    series = flat(22 * 60, start=jst_ms(6, 58))
    (trade,) = run(series, [(0, 1)], horizon_min=3000)
    assert trade.entry_ms == jst_ms(7, 0)
    assert (trade.reason, trade.exit_ms) == ("close_all", jst_ms(3, 30, day=11))


def test_close_all_comes_before_horizon():
    series = flat(60, start=jst_ms(2, 50))
    (trade,) = run(series, [(7, 1)], horizon_min=31)
    assert (trade.reason, trade.exit_ms) == ("close_all", jst_ms(3, 30))


def test_one_position():
    series = flat(30)
    # 順不同。位置6は予測の時刻が決済の時刻と同じなので建てる
    trades = run(series, [(6, 1), (5, -1), (3, -1), (0, 1)], horizon_min=5)
    assert [trade.direction for trade in trades] == [1, 1]
    assert [trade.entry_ms for trade in trades] == [int(series.ts_ms[2]), int(series.ts_ms[8])]


def test_signals_without_a_trade():
    series = flat(10)
    widths = np.full(10, 5.0)
    widths[1] = np.nan
    widths[2] = 0.0
    widths[3] = -1.0
    # 方向0、損切りの幅がない3件、約定の足が系列の後の2件
    signals = [(0, 0), (1, 1), (2, 1), (3, 1), (8, 1), (9, 1)]
    assert simulate(series, signals, horizon_min=3, stop=widths, costs=COSTS) == []


def test_missing_fill_bar():
    series = flat(0, minutes=[0, 1, 3, 4, 5])
    assert run(series, [(0, 1)]) == []


def test_rejected_signal_does_not_hold_a_position():
    series = flat(20)
    trades = run(series, [(0, 0), (1, 1)], horizon_min=3)
    assert [trade.entry_ms for trade in trades] == [int(series.ts_ms[3])]


@pytest.mark.parametrize(
    ("high", "low", "direction", "gap_open", "exit_price"),
    # 損切りの水準を飛び越えて始まる足
    [(97.5, 96.5, 1, 97.0, 96.5), (103.5, 102.5, -1, 103.0, 103.5)],
)
def test_stop_gap(high, low, direction, gap_open, exit_price):
    series = flat(20)
    set_bar(series, 4, gap_open, high=high, low=low)
    # 次の足は戻るが、届いた足の始値の方が不利
    set_bar(series, 5, 100.0)
    (trade,) = run(series, [(0, direction)], stop=2.0)
    assert (trade.reason, trade.exit_price) == ("stop", exit_price)


@pytest.mark.parametrize(("direction", "exit_price"), [(1, 101.5), (-1, 102.5)])
def test_end_of_segment(direction, exit_price):
    series = flat(6)
    set_bar(series, 5, 100.0, high=102.0, close=102.0)
    (trade,) = run(series, [(0, direction)])
    assert trade.reason == "end"
    assert trade.exit_price == exit_price
    assert trade.exit_ms == int(series.ts_ms[-1]) + MINUTE_MS


def test_entry_on_last_bar():
    series = flat(3)
    (trade,) = run(series, [(0, 1)])
    assert (trade.reason, trade.exit_price) == ("end", 99.5)
    assert trade.exit_ms == trade.entry_ms + MINUTE_MS


@pytest.mark.parametrize("horizon_min", [5, 60])
def test_gap_during_position(horizon_min):
    series = flat(0, minutes=[0, 1, 2, 3, 4, 10, 11])
    set_bar(series, 5, 103.0)
    (trade,) = run(series, [(0, 1)], horizon_min=horizon_min)
    assert trade.reason == "gap"
    assert trade.exit_ms == int(series.ts_ms[5])
    assert trade.exit_price == 102.5


@pytest.mark.parametrize(
    ("direction", "entry_price", "exit_price", "pnl_rate"),
    [
        # 買い: 101+1.0で建て、103-0.25で決済する。手数料は0.001*204.75
        (1, 102.0, 102.75, (0.75 - 0.20475) / 102.0),
        # 売り: 101-1.0で建て、103+0.25で決済する。手数料は0.001*203.25
        (-1, 100.0, 103.25, (-3.25 - 0.20325) / 100.0),
    ],
)
@pytest.mark.parametrize(
    ("reason", "start", "minutes", "horizon_min", "exit_bar"),
    [
        ("horizon", NOON, range(8), 3, 5),
        # 2時57分に建てて、位置35の3時30分の足で決済する
        ("close_all", jst_ms(2, 55), range(40), 120, 35),
        ("gap", NOON, [0, 1, 2, 3, 4, 10, 11], 60, 5),
    ],
)
def test_fills_use_the_open_and_spread_of_the_filling_bar(
    reason, start, minutes, horizon_min, exit_bar, direction, entry_price, exit_price, pnl_rate
):
    series = flat(0, start=start, minutes=list(minutes))
    # 取り違えが結果に出るように、前後の足の始値、終値、スプレッドをすべて変える
    set_bar(series, 0, 90.0, high=95.0, low=90.0, close=95.0, spread=3.0)
    set_bar(series, 1, 96.0, high=98.0, low=96.0, close=98.0, spread=2.0)
    set_bar(series, 2, 101.0, high=105.0, low=101.0, close=105.0, spread=1.0)
    set_bar(series, exit_bar - 1, 108.0, high=108.0, low=107.0, close=107.0, spread=4.0)
    set_bar(series, exit_bar, 103.0, high=103.0, low=99.0, close=99.0, spread=0.25)
    set_bar(series, exit_bar + 1, 94.0, high=97.0, low=94.0, close=97.0, spread=5.0)
    (trade,) = run(series, [(0, direction)], horizon_min=horizon_min)
    assert trade.reason == reason
    assert trade.entry_ms == int(series.ts_ms[2])
    assert trade.exit_ms == int(series.ts_ms[exit_bar])
    assert trade.entry_price == entry_price
    assert trade.exit_price == exit_price
    assert trade.pnl_rate == pytest.approx(pnl_rate)


def test_stop_before_gap_keeps_the_stop_reason():
    series = flat(0, minutes=[0, 1, 2, 3, 4, 10, 11])
    set_bar(series, 4, 100.0, low=98.0)
    set_bar(series, 5, 97.0)
    (trade,) = run(series, [(0, 1)], stop=2.0)
    assert (trade.reason, trade.exit_price) == ("stop", 96.5)
    assert trade.exit_ms == int(series.ts_ms[5])


def test_stop_width_is_taken_at_the_signal_position():
    series = flat(20)
    set_bar(series, 4, 100.0, low=98.0)
    widths = np.full(20, 50.0)
    widths[0] = 2.0
    (trade,) = simulate(series, [(0, 1)], horizon_min=5, stop=widths, costs=COSTS)
    assert trade.reason == "stop"


def test_rejects_stop_of_another_length():
    with pytest.raises(ValueError):
        simulate(flat(10), [(0, 1)], horizon_min=5, stop=np.ones(9), costs=COSTS)


@pytest.mark.parametrize("position", [-1, 10])
def test_rejects_position_outside_the_series(position):
    with pytest.raises(IndexError):
        run(flat(10), [(position, 1)])


# 当日の終わりまで(1440分)の建玉は、時間で決済する前に、次の3時30分の全決済で閉じる
@pytest.mark.parametrize(("hour", "minute", "day"), [(7, 0, 10), (23, 0, 10), (1, 29, 11)])
def test_eod_trade_closes_at_close_all(hour, minute, day):
    start = jst_ms(7)
    series = flat((jst_ms(7, day=12) - start) // MINUTE_MS, start=start)
    position = (jst_ms(hour, minute, day=day) - start) // MINUTE_MS
    (trade,) = run(series, [(position, 1)], horizon_min=1440)
    assert trade.reason == "close_all"
    assert trade.exit_ms == jst_ms(3, 30, day=11)


# 1日後の建玉は3時30分の全決済で閉じず、24時間後に理由horizonで決済する
def test_day_trade_ignores_close_all():
    start = jst_ms(7)
    series = flat((jst_ms(12, day=11) - start) // MINUTE_MS, start=start)
    # 2024-01-10(水)の9時の予測
    position = (jst_ms(9) - MINUTE_MS - start) // MINUTE_MS
    widths = np.full(len(series.ts_ms), 50.0)
    (trade,) = simulate(
        series, [(position, 1)], horizon_min=11440, stop=widths, costs=COSTS, market="fx"
    )
    assert trade.entry_ms == jst_ms(9, 1)
    assert (trade.exit_ms, trade.reason) == (jst_ms(9, day=11), "horizon")
    with pytest.raises(ValueError):
        simulate(series, [(position, 1)], horizon_min=11440, stop=widths, costs=COSTS)


# 金曜の建玉は、土曜3時30分に理由horizonで決済する。暗号資産は24時間後
@pytest.mark.parametrize(("market", "exit_clock"), [("fx", (3, 30)), ("crypto", (9, 0))])
def test_day_trade_friday(market, exit_clock):
    start = jst_ms(7, day=12)
    series = flat((jst_ms(12, day=13) - start) // MINUTE_MS, start=start)
    position = (jst_ms(9, day=12) - MINUTE_MS - start) // MINUTE_MS
    widths = np.full(len(series.ts_ms), 50.0)
    (trade,) = simulate(
        series, [(position, 1)], horizon_min=11440, stop=widths, costs=COSTS, market=market
    )
    assert (trade.exit_ms, trade.reason) == (jst_ms(*exit_clock, day=13), "horizon")


# 2024-01-10は水曜。水曜の取引日の番号
WEDNESDAY = int(trading_day(jst_ms(12)))
RATES = InstrumentCarry(buy=0.001, sell=0.002, triple_weekday=3)


# 水曜7時から金曜12時までの、中値が揺れる足
def wandering(seed=5):
    start = jst_ms(7)
    count = (jst_ms(12, day=12) - start) // MINUTE_MS
    mid = 100 + np.random.default_rng(seed).normal(0.0, 0.05, count + 1).cumsum()
    ts = start + np.arange(count, dtype=np.int64) * MINUTE_MS
    open_, close = mid[:-1], mid[1:]
    return Series(
        ts,
        open_,
        np.maximum(open_, close),
        np.minimum(open_, close),
        close,
        np.full(count, 0.02),
    )


def bar_at(series, ts_ms):
    return int(np.searchsorted(series.ts_ms, ts_ms))


# 水曜9時の予測の取引
def day_trade(series, direction, carry=None, horizon_min=11440):
    position = bar_at(series, jst_ms(9)) - 1
    widths = np.full(len(series.ts_ms), 50.0)
    (trade,) = simulate(
        series,
        [(position, direction)],
        horizon_min=horizon_min,
        stop=widths,
        costs=COSTS,
        market="fx",
        carry=carry,
    )
    return trade


@pytest.mark.parametrize("direction", [1, -1])
def test_day_parts_sum(direction):
    series = wandering()
    trade = day_trade(series, direction, RATES)
    assert (trade.exit_ms, trade.reason) == (jst_ms(9, day=11), "horizon")
    assert [day for day, _ in trade.day_parts] == [WEDNESDAY, WEDNESDAY + 1]
    assert sum(value for _, value in trade.day_parts) == pytest.approx(trade.pnl_rate, abs=1e-12)
    # 区切りの値は、木曜7時以前に始まる最後の足の終値の中値
    mid = series.close[bar_at(series, jst_ms(7, day=11))]
    entry, exit_ = trade.entry_price, trade.exit_price
    carry = RATES.rate(direction) * 3
    first = (direction * (mid - entry) - COSTS.fee_rate * entry) / entry - carry
    last = (direction * (exit_ - mid) - COSTS.fee_rate * exit_) / entry
    assert [value for _, value in trade.day_parts] == pytest.approx([first, last], abs=1e-12)


def test_day_parts_boundary_value_uses_the_last_bar_before_it():
    series = wandering()
    boundary = jst_ms(7, day=11)
    trade = Trade(jst_ms(9, 1), jst_ms(9, day=11), 1, 100.0, 101.0, 0.00799, "horizon")
    # 7時の足がなければ、6時59分の足
    kept = series.ts_ms != boundary
    holed = Series(*(getattr(series, name)[kept] for name in series.__dataclass_fields__))
    parts = day_parts(trade, holed, [0.0])
    mid = series.close[bar_at(series, boundary) - 1]
    entry_fee = (0.01 - 0.00799) * 100.0 / 201.0
    assert parts[0][1] == pytest.approx((mid - 100.0) / 100.0 - entry_fee, abs=1e-12)
    assert [day for day, _ in parts] == [WEDNESDAY, WEDNESDAY + 1]
    # 区切りちょうどに決済した場合は、決済より後に終わる7時の足を使わない
    at_boundary = replace(trade, exit_ms=boundary)
    assert day_parts(at_boundary, series, [0.0]) == parts


def test_day_parts_of_several_boundaries():
    series = wandering()
    trade = Trade(jst_ms(9, 1), jst_ms(9, day=12), -1, 100.0, 99.0, 0.0075, "gap")
    parts = day_parts(trade, series, [0.001, 0.0002])
    assert [day for day, _ in parts] == [WEDNESDAY + number for number in range(3)]
    assert sum(value for _, value in parts) == pytest.approx(trade.pnl_rate, abs=1e-12)
    mids = [series.close[bar_at(series, jst_ms(7, day=day))] for day in (11, 12)]
    assert parts[1][1] == pytest.approx(-(mids[1] - mids[0]) / 100.0 - 0.0002, abs=1e-12)
    # 費用の数は、越えた区切りの数と同じにする
    with pytest.raises(ValueError):
        day_parts(trade, series, [0.001])
    same_day = replace(trade, exit_ms=jst_ms(23))
    assert day_parts(same_day, series, []) == ()


def test_day_trade_is_split_without_carry():
    series = wandering()
    trade = day_trade(series, 1)
    assert [day for day, _ in trade.day_parts] == [WEDNESDAY, WEDNESDAY + 1]
    assert sum(value for _, value in trade.day_parts) == pytest.approx(trade.pnl_rate, abs=1e-12)


def test_carry_counts_crossings():
    entry = jst_ms(9, 1)
    # 木曜7時の区切りは3回分
    assert carry_days(entry, jst_ms(9, day=11), 3) == [(WEDNESDAY, 3)]
    assert carry_days(entry, jst_ms(9, day=11), None) == [(WEDNESDAY, 1)]
    assert carry_days(entry, jst_ms(9, day=13), 3) == [
        (WEDNESDAY, 3),
        (WEDNESDAY + 1, 1),
        (WEDNESDAY + 2, 1),
    ]
    # 区切りまで持った場合は数え、区切りに建てた場合と区切りの前の決済は数えない
    assert carry_days(entry, jst_ms(7, day=11), None) == [(WEDNESDAY, 1)]
    assert carry_days(entry, jst_ms(6, 59, day=11), 3) == []
    assert carry_days(jst_ms(7, day=11), jst_ms(9, day=11), 3) == []
    series = wandering()
    plain, charged = day_trade(series, 1), day_trade(series, 1, RATES)
    assert plain.pnl_rate - charged.pnl_rate == pytest.approx(0.003, abs=1e-12)
    assert (plain.exit_price, plain.exit_ms) == (charged.exit_price, charged.exit_ms)


def test_carry_only_for_the_day_horizon():
    series = wandering()
    plain = day_trade(series, 1, horizon_min=60)
    assert day_trade(series, 1, RATES, horizon_min=60) == plain
    assert plain.day_parts == ()


def test_carry_receive_side_zero():
    carry = load_predict_config(REAL_CONFIG).portfolio.carry
    assert carry.verified is False
    for symbol in ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"):
        found = carry.instrument("gmo_fx", symbol)
        assert (found.rate(1), found.rate(-1), found.triple_weekday) == (0.0, 0.0003, 3)
    euro = carry.instrument("gmo_fx", "EUR_USD")
    assert (euro.rate(1), euro.rate(-1)) == (0.0003, 0.0)
    # 表にないFXの銘柄は、受け取りの側が分からないので両方を支払いにする
    other = carry.instrument("gmo_fx", "NZD_JPY")
    assert (other.rate(1), other.rate(-1)) == (0.0003, 0.0003)
    margin = carry.instrument("gmo_crypto", "BTC_JPY")
    assert (margin.rate(1), margin.rate(-1), margin.triple_weekday) == (0.0004, 0.0004, None)
    assert carry.instrument("bitflyer", "FX_BTC_JPY").rate(-1) == 0.0004
    for venue, symbol in (("gmo_crypto", "BTC"), ("bitflyer", "BTC_JPY")):
        spot = carry.instrument(venue, symbol)
        assert (spot.rate(1), spot.rate(-1)) == (0.0, 0.0)
    series = wandering()
    usd = carry.instrument("gmo_fx", "USD_JPY")
    assert day_trade(series, 1, usd).pnl_rate == day_trade(series, 1).pnl_rate
    paid = day_trade(series, -1).pnl_rate - day_trade(series, -1, usd).pnl_rate
    assert paid == pytest.approx(0.0009, abs=1e-12)


def test_carry_without_a_default_rate_is_rejected():
    carry = Carry({"USD_JPY": {"buy": 0.0, "sell": 0.1}}, 3, False)
    with pytest.raises(ValueError):
        carry.instrument("gmo_fx", "EUR_JPY")
