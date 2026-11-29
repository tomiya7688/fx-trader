from decimal import Decimal

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, Quote
from fx_trader.predict.backtest import Costs, simulate
from fx_trader.predict.series import Series
from fx_trader.trading.records import CloseRequest, OrderRequest, OrderState
from fx_trader.trading.risk import (
    EntryInput,
    RiskConfig,
    SizeInput,
    decide_entry,
    exit_reason,
    risk_base,
    size_order,
    stop_price,
    stop_width,
    usable_margin,
)
from fx_trader.trading.trader import MemoryJournal, Trader
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

COSTS = Costs(fee_rate=0.001, slippage_spreads=0.5)
# 日本時間の2024-01-10 12:00(取引日の途中)
NOON = 1_704_855_600_000


def quote(ts, bid, ask, symbol="USD_JPY"):
    return Quote("gmo_fx", symbol, ts, Decimal(str(bid)), Decimal(str(ask)))


def test_decision_sizing_order_stop_and_exit_work_together():
    config = RiskConfig()
    account = VirtualAccount("gmo_fx", 1_000_000.0, VirtualConfig(COSTS))
    trader = Trader(account, MemoryJournal())
    account.on_quote(quote(NOON, 100.0, 100.5))
    decision = decide_entry(
        EntryInput(
            "USD_JPY",
            "gmo_fx",
            NOON,
            1,
            0.62,
            3.0,
            100.25,
            0.5,
            COSTS,
            1.0,
            frozenset(),
            (1,),
            False,
        ),
        config,
    )
    assert decision.allowed
    width = stop_width(0.5, config)
    level = stop_price(100.75, 1, width)
    assert level == pytest.approx(99.75)
    balance = account.get_balance()
    usable = usable_margin(
        config, account.realized_pnl(NOON), balance.margin_used, balance.available
    )
    assert usable == 100_000.0
    sizing = size_order(
        SizeInput(
            "gmo_fx",
            "USD_JPY",
            100.75,
            width,
            1.2,
            1.0,
            40_000.0,
            1.0,
            100.0,
            risk_base(config, balance.cash),
            0.0,
        ),
        config,
    )
    # 損失の上限2,000円÷(1.0+1.2)=909→900、証拠金40,000÷100.75=397→300(最小数量100)
    assert sizing.units == 300.0 and sizing.reason == "ok"
    result = trader.submit_entry(OrderRequest("e1", "USD_JPY", 1, sizing.units, 1.0, NOON), level)
    assert result.reason == "ok"
    account.on_quote(quote(NOON + MINUTE_MS, 100.0, 100.5))
    trader.step(NOON + MINUTE_MS)
    (position,) = account.list_positions()
    assert trader.is_protected(position.position_id)
    held = quote(NOON + 2 * MINUTE_MS, 100.0, 100.5)
    args = {"stop_price": level, "horizon_min": 60}
    assert exit_reason(position, held, held.ts_ms, **args) is None
    # 価格が損切りに届き、次の価格で業者側の逆指値が約定する
    account.on_quote(quote(NOON + 3 * MINUTE_MS, 99.5, 100.0))
    fills = account.on_quote(quote(NOON + 4 * MINUTE_MS, 99.5, 100.0))
    assert [fill.purpose for fill in fills] == ["stop"]
    trader.step(NOON + 4 * MINUTE_MS)
    assert account.list_positions() == ()
    (trade,) = account.closed_trades()
    assert trade.reason == "stop" and trade.pnl < 0
    assert account.realized_pnl(NOON + 4 * MINUTE_MS) == pytest.approx(trade.pnl)
    # 損失は、見込み(費用を含む)の近くに収まる
    assert -trade.pnl <= sizing.expected_loss * 1.2
    assert all(o.state != OrderState.UNKNOWN for o in trader.orders)


def test_virtual_account_matches_backtest_entry_and_exit_prices():
    # 同じ中値とスプレッドの価格で、過去データの模擬と仮想口座の約定の価格が一致する
    ts = NOON + np.arange(5, dtype=np.int64) * MINUTE_MS
    mid = np.array([100.0, 100.0, 100.0, 101.0, 101.0])
    series = Series(ts, mid, mid, mid, mid, np.full(5, 0.5))
    (expected,) = simulate(series, [(0, 1)], horizon_min=1, stop=np.full(5, 50.0), costs=COSTS)
    account = VirtualAccount("gmo_fx", 1_000_000.0, VirtualConfig(COSTS))
    # 予測の時刻は1本目の足の終わり(ts[1])。次の足(ts[2])の始値で建てる
    account.on_quote(quote(int(ts[1]), 99.75, 100.25))
    account.place_order(OrderRequest("e1", "USD_JPY", 1, 100.0, 1.0, int(ts[1])))
    (entry,) = account.on_quote(quote(int(ts[2]), 99.75, 100.25))
    assert entry.price == pytest.approx(expected.entry_price)
    (position,) = account.list_positions()
    account.close_position(CloseRequest("c1", position.position_id, None, int(ts[2]), "horizon"))
    (exit_fill,) = account.on_quote(quote(int(ts[3]), 100.75, 101.25))
    assert exit_fill.price == pytest.approx(expected.exit_price)
