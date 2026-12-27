from decimal import Decimal

import pytest

from fx_trader.models import MINUTE_MS, Quote
from fx_trader.predict.backtest import Costs
from fx_trader.trading.records import (
    CloseRequest,
    OrderRequest,
    OrderState,
    StopRequest,
)
from fx_trader.trading.virtual import Holding, VirtualAccount, VirtualConfig

# 2進数で割り切れる値にする。スプレッド0.5のすべりは0.25、100単位の手数料は0.1%
COSTS = Costs(fee_rate=0.001, slippage_spreads=0.5)
T0 = 1_700_000_000_000


def quote(ts, bid, ask, symbol="USD_JPY"):
    return Quote("gmo_fx", symbol, ts, Decimal(str(bid)), Decimal(str(ask)))


def make(cash=1_000_000.0, rate=None, gap_ms=5 * MINUTE_MS):
    config = VirtualConfig(costs=COSTS, gap_ms=gap_ms)
    return VirtualAccount("gmo_fx", cash, config, rate=rate)


def buy(account, ts, units=100.0, side=1, leverage=1.0, client_id="e1", symbol="USD_JPY"):
    return account.place_order(OrderRequest(client_id, symbol, side, units, leverage, ts))


def open_long(account, bid=100.0, ask=100.5):
    """T0に判断し、次の価格で建てた状態にする。建玉の番号を返す"""
    account.on_quote(quote(T0, bid, ask))
    buy(account, T0)
    account.on_quote(quote(T0 + MINUTE_MS, bid, ask))
    (position,) = account.list_positions()
    return position.position_id


def test_market_order_waits_for_next_quote():
    account = make()
    account.on_quote(quote(T0, 100.0, 100.5))
    order = buy(account, T0)
    assert order.state == OrderState.ACCEPTED
    # 判断に使った価格と同じ時刻の価格では約定しない
    assert account.on_quote(quote(T0, 100.0, 100.5)) == []
    assert account.list_positions() == ()
    (fill,) = account.on_quote(quote(T0 + MINUTE_MS, 100.0, 100.5))
    assert fill.price == pytest.approx(100.75)
    assert fill.purpose == "entry"
    assert account.get_order("e1").state == OrderState.FILLED


def test_buy_uses_ask_plus_slippage_and_fee():
    account = make()
    open_long(account)
    (position,) = account.list_positions()
    assert position.entry_price == pytest.approx(100.75)
    (fill,) = account.list_fills()
    assert fill.fee == pytest.approx(0.001 * 100.75 * 100)
    assert fill.virtual and position.virtual


def test_sell_uses_bid_minus_slippage():
    account = make()
    account.on_quote(quote(T0, 100.0, 100.5))
    buy(account, T0, side=-1)
    (fill,) = account.on_quote(quote(T0 + MINUTE_MS, 100.0, 100.5))
    assert fill.price == pytest.approx(99.75)


def test_wider_spread_increases_slippage():
    account = make()
    account.on_quote(quote(T0, 100.0, 102.0))
    buy(account, T0)
    # スプレッド2.0。すべりは1.0
    (fill,) = account.on_quote(quote(T0 + MINUTE_MS, 100.0, 102.0))
    assert fill.price == pytest.approx(103.0)


def test_round_trip_pnl_matches_hand_calculation():
    account = make()
    position_id = open_long(account)
    account.close_position(CloseRequest("c1", position_id, None, T0 + MINUTE_MS, "user"))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 102.0, 102.5))
    # 決済は買値102.0−すべり0.25=101.75。差1.0×100=100。手数料10.075+10.175
    (trade,) = account.closed_trades()
    assert trade.exit_price == pytest.approx(101.75)
    assert trade.fees == pytest.approx(10.075 + 10.175)
    assert trade.pnl == pytest.approx(100.0 - 10.075 - 10.175)
    assert trade.reason == "user"
    assert account.list_positions() == ()
    assert account.get_balance().cash == pytest.approx(1_000_000.0 + trade.pnl)
    assert account.realized_pnl(T0 + 2 * MINUTE_MS) == pytest.approx(trade.pnl)


def test_equity_includes_unrealized_loss():
    account = make()
    open_long(account)
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 99.0, 99.5))
    balance = account.get_balance()
    # 含み損は、決済する側の買値99.0と建値100.75の差
    assert balance.equity == pytest.approx(balance.cash - 1.75 * 100)
    assert balance.margin_used == pytest.approx(100.75 * 100)
    assert balance.available == pytest.approx(balance.equity - balance.margin_used)


def test_leverage_reduces_margin():
    account = make()
    account.on_quote(quote(T0, 100.0, 100.5))
    buy(account, T0, leverage=4.0)
    account.on_quote(quote(T0 + MINUTE_MS, 100.0, 100.5))
    assert account.get_balance().margin_used == pytest.approx(100.75 * 100 / 4)


def test_order_rejected_when_margin_is_short():
    account = make(cash=5_000.0)
    account.on_quote(quote(T0, 100.0, 100.5))
    buy(account, T0)
    assert account.on_quote(quote(T0 + MINUTE_MS, 100.0, 100.5)) == []
    order = account.get_order("e1")
    assert order.state == OrderState.REJECTED
    assert order.reason == "margin"
    assert account.list_positions() == ()


def test_duplicate_client_id_does_not_create_second_order():
    account = make()
    account.on_quote(quote(T0, 100.0, 100.5))
    first = buy(account, T0)
    second = buy(account, T0)
    assert second == first
    account.on_quote(quote(T0 + MINUTE_MS, 100.0, 100.5))
    assert len(account.list_positions()) == 1
    assert len(account.list_orders()) == 1


def test_invalid_orders_are_rejected():
    account = make()
    assert buy(account, T0, units=0.0).state == OrderState.REJECTED
    assert buy(account, T0, side=0, client_id="e2").state == OrderState.REJECTED
    assert buy(account, T0, leverage=0.0, client_id="e3").state == OrderState.REJECTED


def test_stop_fills_on_the_quote_after_it_is_reached():
    account = make()
    position_id = open_long(account)
    stop = account.place_stop(StopRequest("s1", position_id, 99.0, T0 + MINUTE_MS))
    assert stop.state == OrderState.ACCEPTED
    # 届いた価格では約定せず、次の価格で約定する
    assert account.on_quote(quote(T0 + 2 * MINUTE_MS, 98.5, 99.0)) == []
    assert len(account.list_positions()) == 1
    (fill,) = account.on_quote(quote(T0 + 3 * MINUTE_MS, 98.0, 98.5))
    # 水準99.0、届いた価格98.5、次の価格98.0のうち最も不利な98.0から、すべり0.25を引く
    assert fill.price == pytest.approx(97.75)
    assert fill.purpose == "stop"
    assert account.list_positions() == ()
    (trade,) = account.closed_trades()
    assert trade.reason == "stop"
    assert account.get_order("s1").state == OrderState.FILLED


def test_stop_uses_level_when_next_price_recovers():
    account = make()
    position_id = open_long(account)
    account.place_stop(StopRequest("s1", position_id, 99.0, T0 + MINUTE_MS))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 98.5, 99.0))
    (fill,) = account.on_quote(quote(T0 + 3 * MINUTE_MS, 100.0, 100.5))
    # 次の価格が戻っても、水準99.0と届いた価格98.5の不利な方98.5を使う
    assert fill.price == pytest.approx(98.25)


def test_stop_not_reached_keeps_position():
    account = make()
    position_id = open_long(account)
    account.place_stop(StopRequest("s1", position_id, 99.0, T0 + MINUTE_MS))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 99.5, 100.0))
    account.on_quote(quote(T0 + 3 * MINUTE_MS, 99.25, 99.75))
    assert len(account.list_positions()) == 1
    assert account.get_order("s1").state == OrderState.ACCEPTED


def test_short_stop_uses_ask_and_higher_price_is_worse():
    account = make()
    account.on_quote(quote(T0, 100.0, 100.5))
    buy(account, T0, side=-1)
    account.on_quote(quote(T0 + MINUTE_MS, 100.0, 100.5))
    (position,) = account.list_positions()
    account.place_stop(StopRequest("s1", position.position_id, 101.0, T0 + MINUTE_MS))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 101.0, 101.5))
    (fill,) = account.on_quote(quote(T0 + 3 * MINUTE_MS, 101.5, 102.0))
    # 水準101.0、届いた価格101.5、次の価格102.0の最も不利な102.0に、すべり0.25を足す
    assert fill.price == pytest.approx(102.25)
    assert fill.side == 1


def test_stop_across_price_gap_fills_at_worse_price():
    account = make()
    position_id = open_long(account)
    account.place_stop(StopRequest("s1", position_id, 99.0, T0 + MINUTE_MS))
    # 価格が欠けた後の最初の価格が水準を下回っている。復旧後の最初の価格で約定する
    (fill,) = account.on_quote(quote(T0 + 20 * MINUTE_MS, 95.0, 95.5))
    assert fill.price == pytest.approx(94.75)
    assert account.list_positions() == ()


def test_stop_across_price_gap_fills_at_level_when_price_recovered():
    account = make()
    position_id = open_long(account)
    account.place_stop(StopRequest("s1", position_id, 99.0, T0 + MINUTE_MS))
    assert account.on_quote(quote(T0 + 20 * MINUTE_MS, 100.0, 100.5)) == []
    assert len(account.list_positions()) == 1


def test_cancel_stop_prevents_fill():
    account = make()
    position_id = open_long(account)
    account.place_stop(StopRequest("s1", position_id, 99.0, T0 + MINUTE_MS))
    canceled = account.cancel_order("s1", T0 + MINUTE_MS)
    assert canceled.state == OrderState.CANCELED
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 98.0, 98.5))
    account.on_quote(quote(T0 + 3 * MINUTE_MS, 97.0, 97.5))
    assert len(account.list_positions()) == 1


def test_cancel_of_filled_order_returns_filled_state():
    account = make()
    open_long(account)
    assert account.cancel_order("e1", T0 + 2 * MINUTE_MS).state == OrderState.FILLED


def test_stop_is_rejected_when_already_breached():
    account = make()
    position_id = open_long(account)
    stop = account.place_stop(StopRequest("s1", position_id, 101.0, T0 + MINUTE_MS))
    assert stop.state == OrderState.REJECTED
    assert stop.reason == "stop_breached"


def test_stop_for_unknown_position_is_rejected():
    account = make()
    stop = account.place_stop(StopRequest("s1", "nope", 99.0, T0))
    assert stop.state == OrderState.REJECTED
    assert stop.reason == "no_position"


def test_leftover_stop_is_canceled_when_position_is_closed():
    account = make()
    position_id = open_long(account)
    account.place_stop(StopRequest("s1", position_id, 99.0, T0 + MINUTE_MS))
    account.close_position(CloseRequest("c1", position_id, None, T0 + MINUTE_MS, "user"))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 100.0, 100.5))
    assert account.get_order("s1").state == OrderState.CANCELED
    # 価格が下がっても、新しい建玉は作らない
    account.on_quote(quote(T0 + 3 * MINUTE_MS, 90.0, 90.5))
    assert account.list_positions() == ()


def test_close_unknown_position_is_rejected():
    account = make()
    order = account.close_position(CloseRequest("c1", "nope", None, T0, "user"))
    assert order.state == OrderState.REJECTED


def test_partial_close_keeps_remaining_units():
    account = make()
    position_id = open_long(account)
    account.close_position(CloseRequest("c1", position_id, 40.0, T0 + MINUTE_MS, "user"))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 100.0, 100.5))
    (position,) = account.list_positions()
    assert position.units == pytest.approx(60.0)
    assert position.margin == pytest.approx(100.75 * 60)
    (trade,) = account.closed_trades()
    assert trade.units == pytest.approx(40.0)


def test_non_jpy_symbol_needs_a_rate():
    account = make()
    account.on_quote(quote(T0, 1.0, 1.0002, "EUR_USD"))
    order = buy(account, T0, symbol="EUR_USD")
    account.on_quote(quote(T0 + MINUTE_MS, 1.0, 1.0002, "EUR_USD"))
    assert account.get_order(order.client_id).state == OrderState.REJECTED
    assert account.get_order(order.client_id).reason == "no_rate"


def test_non_jpy_pnl_is_converted_with_given_rate():
    account = make(rate=lambda symbol, ts_ms: 150.0 if symbol == "EUR_USD" else 1.0)
    account.on_quote(quote(T0, 1.0, 1.0, "EUR_USD"))
    buy(account, T0, units=1000.0, symbol="EUR_USD")
    account.on_quote(quote(T0 + MINUTE_MS, 1.0, 1.0, "EUR_USD"))
    (position,) = account.list_positions()
    # 取引額は1000×建値×150円
    assert position.margin == pytest.approx(1000.0 * position.entry_price * 150.0)
    account.close_position(CloseRequest("c1", position.position_id, None, T0 + MINUTE_MS, "user"))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 1.01, 1.01, "EUR_USD"))
    (trade,) = account.closed_trades()
    assert trade.pnl == pytest.approx(
        1000.0 * (trade.exit_price - trade.entry_price) * 150.0 - trade.fees
    )


def test_realized_pnl_is_kept_per_trading_day():
    account = make()
    position_id = open_long(account)
    account.close_position(CloseRequest("c1", position_id, None, T0 + MINUTE_MS, "user"))
    account.on_quote(quote(T0 + 2 * MINUTE_MS, 99.0, 99.5))
    loss = account.realized_pnl(T0 + 2 * MINUTE_MS)
    assert loss < 0
    # 別の取引日には影響しない
    assert account.realized_pnl(T0 + 2 * 86_400_000) == 0.0


def test_listings_are_read_only_snapshots():
    account = make()
    open_long(account)
    orders = account.list_orders()
    assert isinstance(orders, tuple)
    assert isinstance(account.list_fills(), tuple)
    assert isinstance(account.list_positions(), tuple)


def test_stale_quote_does_not_move_clock_backward():
    account = make()
    account.on_quote(quote(T0 + MINUTE_MS, 100.0, 100.5))
    account.on_quote(quote(T0, 100.0, 100.5))
    assert account.now_ms == T0 + MINUTE_MS


def test_latency_delays_market_fill_to_first_quote_after_delay():
    # 約定の遅れ2秒: 判断の1秒後の価格では約定せず、2秒後以後の最初の価格で約定する
    account = VirtualAccount("gmo_fx", 1_000_000.0, VirtualConfig(costs=COSTS, latency_ms=2000))
    account.on_quote(quote(T0, 100.0, 100.5))
    buy(account, T0)
    assert account.on_quote(quote(T0 + 1000, 100.0, 100.5)) == []
    assert account.list_positions() == ()
    (fill,) = account.on_quote(quote(T0 + 2500, 101.0, 101.5))
    # 遅れの後の価格(Ask 101.5)にすべり0.25が乗る。判断の時の価格では約定しない
    assert fill.price == pytest.approx(101.75)


def test_latency_applies_to_close_orders():
    account = VirtualAccount("gmo_fx", 1_000_000.0, VirtualConfig(costs=COSTS, latency_ms=2000))
    account.on_quote(quote(T0, 100.0, 100.5))
    buy(account, T0)
    account.on_quote(quote(T0 + 2000, 100.0, 100.5))
    (position,) = account.list_positions()
    account.close_position(CloseRequest("c1", position.position_id, 100.0, T0 + 2000, "test"))
    # 決済の成行も遅れを待つ。逆指値は業者側で動くので遅れを足さない(実装の補足に記載)
    assert account.on_quote(quote(T0 + 3000, 100.0, 100.5)) == []
    assert len(account.on_quote(quote(T0 + 4000, 100.0, 100.5))) == 1


def test_negative_latency_is_rejected():
    with pytest.raises(ValueError):
        VirtualConfig(costs=COSTS, latency_ms=-1)


# {
#   "責務": {
#     "test_restore_takes_over_positions_and_cash_without_new_records":
#       "戻した建玉と残高が使え、約定と取引の記録は作らず、番号が重ならないことを確かめる"
#   },
#   "処理": ["建玉を戻して残高を調べ、新しい建てをして番号を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_restore_takes_over_positions_and_cash_without_new_records():
    account = VirtualAccount("t", 100_000, VirtualConfig(Costs(0.0, 0.0)))
    held = Holding("USD_JPY", -1, 1000, 150.0, 5_000, 25.0, 3.0)
    positions = account.restore([held], 99_997.0, serial=4)
    assert [p.position_id for p in positions] == ["t-p5"]
    assert account.list_positions() == positions
    balance = account.get_balance()
    assert (balance.cash, balance.margin_used) == (99_997.0, pytest.approx(6_000.0))
    assert account.list_fills() == () and account.closed_trades() == ()
    account.place_order(OrderRequest("o1", "EUR_JPY", 1, 100, 25.0, 6_000))
    account.on_quote(Quote("x", "EUR_JPY", 7_000, Decimal("170"), Decimal("170")))
    assert [p.position_id for p in account.list_positions()] == ["t-p5", "t-p6"]
    with pytest.raises(ValueError):
        account.restore([held], 1.0, serial=0)
