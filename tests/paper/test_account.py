from collections import Counter
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest
from paper_data import (
    BUDGET,
    DAY_MS,
    HOUR_MS,
    FixedRates,
    at,
    bar_at,
    events,
    flat_series,
    make_account,
    make_config,
    signal,
    table,
    walk_series,
)

from fx_trader.models import MINUTE_MS
from fx_trader.paper.account import (
    ENTRY_RATE_MAX_AGE_MS,
    AccountSpec,
    PaperAccount,
    account_specs,
    decision_deadline_ms,
)
from fx_trader.paper.store import PaperStore, Row
from fx_trader.predict.backtest import Costs
from fx_trader.predict.execution import Plan, Reprediction, execute
from fx_trader.predict.portfolio import Candidate, Chosen, Options, price_key, simulate_account
from fx_trader.predict.sessions import next_close_all, trading_day

CONFIG = make_config()
RATES = FixedRates()
MARKET = Options("market", 0.0, (), 0.02)
FEE = CONFIG.fee_rates["gmo_fx"]
KEY = "gmo_fx:USD_JPY"


# {
#   "責務": {"run_one": "1件の合図を渡して、後の足を順に処理する"},
#   "処理": ["合図の足の後に注文し、残りの足を1本ずつ渡す"],
#   "引数": {
#     "series": "1分足",
#     "position": "足の位置",
#     "options": "版の条件",
#     "item": "合図",
#     "config": "設定"
#   },
#   "戻り値": {"value": "行と口座"}
# }
def run_one(series, position, options, item, config=CONFIG):
    account = make_account(config=config)
    rows = account.on_signals([(item, options)], RATES)
    for bar in range(position + 1, len(series.ts_ms)):
        rows += account.on_bar(KEY, bar_at(series, bar), RATES)
    return rows, account


# {
#   "責務": {"test_bar_by_bar_matches_execute": "1分ずつの結果がexecuteと同じか確認する"},
#   "処理": ["乱歩の系列と合図で取引を比べる"],
#   "引数": {"entry": "建て方", "take_profit": "利益確定の倍率"},
#   "戻り値": []
# }
@pytest.mark.parametrize("entry", ["market", "limit"])
@pytest.mark.parametrize("take_profit", [0.0, 1.5])
def test_bar_by_bar_matches_execute(entry, take_profit):
    options = Options(entry, take_profit, (), 0.02)
    plan = Plan(entry, take_profit, CONFIG.portfolio.limit_minutes)
    costs = Costs(FEE, CONFIG.slippage_spreads)
    seen = Counter()
    for seed in range(60):
        # 3時30分をまたぐ時刻と、欠けのある系列を混ぜる
        start = at(0, 1, 0) if seed % 3 == 0 else at(0, 10)
        missing = [40 + seed % 7, 90, 91] if seed % 2 == 0 else [7 + seed % 5]
        series = walk_series(start, 220, seed=seed, step=0.08, missing=missing)
        for position in (5, 30, 60, 110):
            direction = 1 if (seed + position) % 2 else -1
            stop, atr = 0.1 + 0.25 * (seed % 5), 0.05
            horizon = (15, 60, 240)[(seed // 3) % 3]
            expected = execute(series, position, direction, stop, atr, horizon, plan, costs)
            if expected is not None and expected.reason == "end":
                continue
            pred_ms = int(series.ts_ms[position]) + MINUTE_MS
            item = signal(
                pred_ms,
                direction,
                price=float(series.close[position]),
                spread=float(series.spread[position]),
                stop_width=stop,
                atr=atr,
                horizon_min=horizon,
            )
            rows, _ = run_one(series, position, options, item)
            trades = table(rows, "trades")
            if expected is None:
                assert trades == []
                seen["none"] += 1
                continue
            (trade,) = trades
            seen[expected.reason] += 1
            assert (trade["entry_ms"], trade["exit_ms"]) == (expected.entry_ms, expected.exit_ms)
            assert trade["reason"] == expected.reason
            assert float(trade["entry_price"]) == expected.entry_price
            assert float(trade["exit_price"]) == expected.exit_price
            unit = float(trade["pnl_yen"] / trade["quantity"])
            assert unit == pytest.approx(expected.pnl_rate * expected.entry_price, abs=1e-9)
    # 比べた系列が、主な決済の理由を全部含むことを確かめる
    wanted = {"stop", "gap", "close_all", "horizon", "none"}
    if take_profit:
        wanted.add("take_profit")
    assert wanted <= set(seen)


# {
#   "責務": {"candidate_of": "合図の一覧から口座の模擬の版を作る"},
#   "処理": ["配列にしてCandidateにする"],
#   "引数": {"version": "版の名前", "symbol": "銘柄", "rows": "行"},
#   "戻り値": {"value": "版"}
# }
def candidate_of(version, symbol, rows):
    import numpy as np

    arrays = {
        "ts_ms": np.array([row[0] for row in rows], dtype=np.int64),
        "direction": np.array([row[1] for row in rows], dtype=np.int8),
        "ev": np.array([row[2] for row in rows]),
        "cost": np.full(len(rows), 0.02),
        "stop_width": np.full(len(rows), row_stop(symbol)),
        "atr": np.full(len(rows), 0.08),
        "hour": np.zeros(len(rows), dtype=np.int8),
        "vote": np.zeros(len(rows), dtype=np.int8),
    }
    return Candidate(
        version, 1, "fxcm", symbol, 15, 5, "logistic", "change", "gmo_fx", symbol, arrays, 10**15
    )


# {
#   "責務": {"row_stop": "銘柄の損切りの幅を返す"},
#   "処理": ["銘柄で選ぶ"],
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"value": "幅"}
# }
def row_stop(symbol):
    return 0.3 if symbol == "USD_JPY" else 0.5


# {
#   "責務": {"test_bar_by_bar_matches_run_account": "2銘柄の損益が口座の模擬と同じか確認する"},
#   "処理": ["同じ合図を両方に渡して比べる"],
#   "引数": {"seed": "乱数の種"},
#   "戻り値": []
# }
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bar_by_bar_matches_run_account(seed):
    import numpy as np

    # 損失の上限と配分の上限に当たるように、割合を大きくする
    config = make_config(daily_loss_share=0.002)
    random = np.random.default_rng(seed)
    start = at(0, 7)
    count = 2 * 1440
    prices = {
        "USD_JPY": walk_series(start, count, seed=seed, step=0.06, missing=[700, 701, 1500]),
        "EUR_JPY": walk_series(start, count, seed=seed + 100, step=0.09, missing=[900]),
    }
    options = {
        "USD_JPY": Options("market", 0.0, (11,), 0.02),
        "EUR_JPY": Options("limit", 1.5, (), 0.015),
    }
    signals = {}
    for symbol, series in prices.items():
        rows = []
        for ts_ms in range(start + 5 * MINUTE_MS, start + (count - 400) * MINUTE_MS, 5 * MINUTE_MS):
            direction = int(random.integers(-1, 2))
            if direction and ts_ms - MINUTE_MS in series.ts_ms:
                rows.append((ts_ms, direction, direction * float(random.uniform(0.03, 1.0))))
        signals[symbol] = rows
    chosen = [
        Chosen(candidate_of(f"{symbol}-v", symbol, signals[symbol]), options[symbol])
        for symbol in prices
    ]
    frames = {price_key("gmo_fx", symbol): series for symbol, series in prices.items()}
    expected = simulate_account(chosen, frames, start, start + count * MINUTE_MS, config)

    account = make_account(config=config)
    rows = []
    position = {
        symbol: {int(ts): index for index, ts in enumerate(series.ts_ms)}
        for symbol, series in prices.items()
    }
    for minute in range(start, start + count * MINUTE_MS, MINUTE_MS):
        for symbol, series in prices.items():
            if minute in position[symbol]:
                bar = bar_at(series, position[symbol][minute])
                rows += account.on_bar(price_key("gmo_fx", symbol), bar, RATES)
        pred_ms = minute + MINUTE_MS
        batch = []
        for symbol, series in prices.items():
            for ts_ms, direction, ev in signals[symbol]:
                if ts_ms == pred_ms:
                    index = position[symbol][minute]
                    batch.append(
                        (
                            signal(
                                pred_ms,
                                direction,
                                symbol,
                                price=float(series.close[index]),
                                spread=float(series.spread[index]),
                                ev=ev,
                                stop_width=row_stop(symbol),
                                atr=0.08,
                            ),
                            options[symbol],
                        )
                    )
        if batch:
            rows += account.on_signals(batch, RATES)

    trades = sorted(table(rows, "trades"), key=lambda row: (row["entry_ms"], row["symbol"]))
    wanted = sorted(
        zip(expected.trades, expected.versions, strict=True),
        key=lambda item: (item[0].entry_ms, item[1].removesuffix("-v")),
    )
    assert len(trades) == len(wanted) > 20
    for row, (trade, version) in zip(trades, wanted, strict=True):
        assert (row["version"], row["entry_ms"], row["exit_ms"]) == (
            version,
            trade.entry_ms,
            trade.exit_ms,
        )
        assert float(row["pnl_yen"]) == pytest.approx(trade.pnl_rate, abs=1e-6)
    reasons = Counter(
        row["reason"] for row in table(rows, "order_events") if row["status"] == "rejected"
    )
    assert reasons == expected.skipped
    assert expected.skipped["daily_loss"] > 0


# {
#   "責務": {"test_entry_never_uses_signal_bar": "合図の足の価格で約定しないことを確認する"},
#   "処理": ["段差の足で約定の価格を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_entry_never_uses_signal_bar():
    start = at(0, 10)
    # 合図の足と次の足は100、その次の足の始値から110
    series = flat_series(start, 10, moves={start + 2 * MINUTE_MS: 10.0})
    account = make_account()
    pred_ms = start + MINUTE_MS
    rows = account.on_signals([(signal(pred_ms), MARKET)], RATES)
    for position in range(0, 2):
        rows += account.on_bar(KEY, bar_at(series, position), RATES)
    assert [row["status"] for row in table(rows, "order_events")] == ["pending"]
    rows = account.on_bar(KEY, bar_at(series, 2), RATES)
    (fill,) = table(rows, "order_events")
    assert (fill["status"], fill["ts_ms"]) == ("filled", pred_ms + MINUTE_MS)
    assert float(fill["price"]) == pytest.approx(110.0 + 0.005 + 0.5 * 0.01)


# {
#   "責務": {"test_gap_closes_at_worse_price": "欠けの後の不利な価格で決済することを確認する"},
#   "処理": ["大きく下げた足まで欠けにする"],
#   "引数": {},
#   "戻り値": []
# }
def test_gap_closes_at_worse_price():
    start = at(0, 10)
    # 欠けの後の価格が、損切りの水準(約99.51)より大きく下がる
    series = flat_series(start, 20, moves={start + 8 * MINUTE_MS: -5.0})
    account = make_account()
    rows = account.on_signals([(signal(start + MINUTE_MS), MARKET)], RATES)
    for position in (1, 2, 3, 4):
        rows += account.on_bar(KEY, bar_at(series, position), RATES)
    rows += account.on_gap(KEY, start + 5 * MINUTE_MS, start + 8 * MINUTE_MS)
    assert table(rows, "trades") == []
    rows = account.on_bar(KEY, bar_at(series, 8), RATES)
    (trade,) = table(rows, "trades")
    assert trade["reason"] == "gap"
    assert trade["exit_ms"] == start + 8 * MINUTE_MS
    assert float(trade["exit_price"]) == pytest.approx(95.0 - 0.005 - 0.5 * 0.01)


# {
#   "責務": {"test_gap_cancels_a_waiting_order": "足の欠けで待ちの注文を取り消すことを確認する"},
#   "処理": ["欠けの期間を渡す"],
#   "引数": {},
#   "戻り値": []
# }
def test_gap_cancels_a_waiting_order():
    start = at(0, 10)
    account = make_account()
    account.on_signals([(signal(start + MINUTE_MS), MARKET)], RATES)
    assert account.pending_next() == {KEY: start + 2 * MINUTE_MS}
    assert account.on_gap(KEY, start, start + 2 * MINUTE_MS) == []
    rows = account.on_gap(KEY, start, start + 3 * MINUTE_MS)
    assert events(rows) == [("cancelled", "gap")]
    assert account.open_keys() == set()


# {
#   "責務": {
#     "test_close_all_returns_to_yen": "全決済の後に建玉がなく日の記録が合うことを確認する"
#   },
#   "処理": ["全決済して日を締める"],
#   "引数": {},
#   "戻り値": []
# }
def test_close_all_returns_to_yen():
    start = at(0, 23, 0)
    account = make_account()
    # 3件ともグループの上限に収まる取引額にする
    market = Options("market", 0.0, (), 0.001)
    limit = Options("limit", 0.0, (), 0.001)
    rows = account.on_signals(
        [
            (signal(start + MINUTE_MS, horizon_min=1440), market),
            (signal(start + MINUTE_MS, symbol="EUR_JPY", horizon_min=1440), market),
            (signal(start + MINUTE_MS, symbol="GBP_JPY"), limit),
        ],
        RATES,
    )
    series = flat_series(start, 10)
    for position in range(1, 5):
        for symbol in ("USD_JPY", "EUR_JPY"):
            rows += account.on_bar(f"gmo_fx:{symbol}", bar_at(series, position), RATES)
    assert account.open_keys() == {KEY, "gmo_fx:EUR_JPY", "gmo_fx:GBP_JPY"}
    close_ms = at(0, 27, 30)
    with pytest.raises(RuntimeError):
        account.end_day(close_ms // 86_400_000)
    rows = account.close_all(close_ms, RATES)
    assert account.open_keys() == set()
    assert [row["reason"] for row in table(rows, "trades")] == ["close_all", "close_all"]
    assert {row["exit_ms"] for row in table(rows, "trades")} == {close_ms}
    assert ("cancelled", "close_all") in events(rows)
    day = (start + 2 * 3_600_000) // 86_400_000
    (daily,) = table(account.end_day(day), "daily")
    total = sum(row["pnl_yen"] for row in table(rows, "trades"))
    assert daily["realized_yen"] == total < 0
    assert daily["trades"] == 2
    assert daily["start_balance_yen"] == BUDGET
    assert daily["close_all_ms"] == close_ms
    (next_day,) = table(account.end_day(day + 1, "no_price", "足がない"), "daily")
    assert next_day["start_balance_yen"] == BUDGET + total
    assert (next_day["status"], next_day["reason"], next_day["trades"]) == (
        "no_price",
        "足がない",
        0,
    )


# {
#   "責務": {"test_judge_leverage_is_one": "判定の口座が1倍であることを確認する"},
#   "処理": ["口座ごとに証拠金を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_judge_leverage_is_one():
    start = at(0, 10)
    leverage = {"fx": Decimal(3)}
    wide = signal(start + MINUTE_MS, stop_width=0.001, cost=0.0001)
    for name, expected in (("judge", 1), ("research", 3), ("symbol:gmo_fx:USD_JPY", 1)):
        account = make_account(name, leverage=leverage)
        (order,) = table(account.on_signals([(wide, MARKET)], RATES), "orders")
        assert order["amount"] / order["margin"] == pytest.approx(Decimal(expected))
    specs = {spec.name: spec for spec in account_specs(CONFIG, [("gmo_fx", "USD_JPY")])}
    assert list(specs) == ["judge", "research", "candidate", "symbol:gmo_fx:USD_JPY"]
    assert specs["judge"].leverage == {}
    assert specs["research"].budget_yen == Decimal(1_000_000)
    assert specs["research"].leverage["fx"] == Decimal(2)
    assert specs["symbol:gmo_fx:USD_JPY"].symbols == frozenset({KEY})


# {
#   "責務": {"lose": "大きく下げて損失を確定させる"},
#   "処理": ["建てた後に価格を下げる"],
#   "引数": {"account": "口座", "start_ms": "開始の時刻", "symbol": "銘柄", "fall": "下げる幅"},
#   "戻り値": {"value": "行"}
# }
def lose(account, start_ms, symbol="USD_JPY", fall=30.0):
    key = f"gmo_fx:{symbol}"
    series = flat_series(start_ms, 8, moves={start_ms + 3 * MINUTE_MS: -fall})
    rows = account.on_signals([(signal(start_ms + MINUTE_MS, symbol=symbol), MARKET)], RATES)
    for position in range(1, 6):
        rows += account.on_bar(key, bar_at(series, position), RATES)
    return rows


# {
#   "責務": {"test_daily_loss_limit_stops_new_entries": "日の損失の上限で建てないことを確認する"},
#   "処理": ["損失の後と翌日に合図を渡す"],
#   "引数": {},
#   "戻り値": []
# }
def test_daily_loss_limit_stops_new_entries():
    account = make_account()
    rows = lose(account, at(0, 10))
    (trade,) = table(rows, "trades")
    assert trade["pnl_yen"] < -BUDGET * Decimal("0.1")
    later = account.on_signals([(signal(at(0, 12), symbol="EUR_JPY"), MARKET)], RATES)
    assert events(later) == [("rejected", "daily_loss")]
    assert "quantity" not in table(later, "orders")[0]
    next_day = account.on_signals([(signal(at(1, 12), symbol="EUR_JPY"), MARKET)], RATES)
    assert events(next_day) == [("pending", None)]


# {
#   "責務": {
#     "test_symbol_ledgers_do_not_share_budget": "台帳の損失が他の台帳に影響しないことを確認する"
#   },
#   "処理": ["片方で損失を出して数量を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_symbol_ledgers_do_not_share_budget():
    first = make_account("symbol:gmo_fx:USD_JPY", symbols=frozenset({KEY}))
    second = make_account("symbol:gmo_fx:EUR_JPY", symbols=frozenset({"gmo_fx:EUR_JPY"}))
    item = (signal(at(0, 12), symbol="EUR_JPY"), MARKET)
    (before,) = table(make_account().on_signals([item], RATES), "orders")
    lose(first, at(0, 10))
    # 別の銘柄の合図は、台帳が受け取らない
    assert first.on_signals([item], RATES) == []
    (after,) = table(second.on_signals([item], RATES), "orders")
    assert after["quantity"] == before["quantity"] is not None


# {
#   "責務": {
#     "test_untradable_signals_are_recorded_with_the_reason": "建てない理由が残ることを確認する"
#   },
#   "処理": ["条件ごとの合図を渡す"],
#   "引数": {"changes": "置き換える項目", "reason": "期待する理由"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"symbol": "BTC", "source": "gmo_crypto", "direction": -1, "ev": -1.0}, "spot_sell"),
        ({"price": 100_000.0}, "lot"),
        ({"symbol": "EUR_USD"}, "no_rate"),
    ],
)
def test_untradable_signals_are_recorded_with_the_reason(changes, reason):
    account = make_account()
    values = {"pred_ms": at(0, 10)} | changes
    rows = account.on_signals([(signal(**values), MARKET)], RATES)
    assert events(rows) == [("rejected", reason)]
    assert account.open_keys() == set()


# {
#   "責務": {"test_opposite_signals_and_unusable_signals": "向きの対立と対象外の合図を確認する"},
#   "処理": ["合図を渡して行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_opposite_signals_and_unusable_signals():
    account = make_account("symbol:gmo_fx:USD_JPY")
    both = [
        (signal(at(0, 10), 1, version="a"), MARKET),
        (signal(at(0, 10), -1, version="b"), MARKET),
    ]
    assert events(account.on_signals(both, RATES)) == [("rejected", "opposite")] * 2
    unusable = [
        (signal(at(0, 10), 0, version="c"), MARKET),
        (signal(at(0, 10), version="d", stop_width=float("nan")), MARKET),
        (signal(at(0, 10), version="f"), Options("market", 0.0, (10,), 0.02)),
    ]
    assert account.on_signals(unusable, RATES) == []
    # 約定の足が建てない時間帯に始まる合図
    assert account.on_signals([(signal(at(0, 27, 30), version="e"), MARKET)], RATES) == []


# {
#   "責務": {"test_restored_account_continues_identically": "組み直した口座の続きが同じか確認する"},
#   "処理": [
#     "止めずに処理した行を作る",
#     "途中で保存先に書いて組み立て直し、残りを処理して、同じ行になるか比べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "stop": "組み立て直す分の位置"},
#   "戻り値": []
# }
@pytest.mark.parametrize("stop", [11, 12, 14, 18, 26])
def test_restored_account_continues_identically(tmp_path, stop):
    start = at(0, 10)
    series = walk_series(start, 120, seed=7, step=0.15)
    options = [MARKET, Options("limit", 1.5, (), 0.02)]
    spec = AccountSpec("judge", BUDGET, {}, None)

    # {
    #   "責務": {"step": "1本の足と、5分ごとの合図を口座に渡す"},
    #   "処理": ["足を処理してから注文する"],
    #   "引数": {"account": "口座", "position": "足の位置"},
    #   "戻り値": {"value": "行"}
    # }
    def step(account, position):
        key = KEY
        rows = account.on_bar(key, bar_at(series, position), RATES)
        if position % 5 == 4:
            pred_ms = int(series.ts_ms[position]) + MINUTE_MS
            item = signal(
                pred_ms,
                1 if position % 2 else -1,
                price=float(series.close[position]),
                stop_width=0.2,
                atr=0.1,
                version=f"v{position % 2}",
            )
            rows += account.on_signals([(item, options[position // 5 % 2])], RATES)
        return rows

    plain = make_account()
    expected = [row for position in range(120) for row in step(plain, position)]
    with PaperStore(tmp_path / "paper.sqlite") as store:
        run = store.start_run(0, "t", {})
        account = make_account()
        done = []
        for position in range(stop):
            done += step(account, position)
        store.append(run, done)
        state = store.open_state("judge")
        state.cursors = {KEY: int(series.ts_ms[stop - 1])}
        state.last_bars = {KEY: bar_at(series, stop - 1)}
        restored = PaperAccount(spec, CONFIG, state)
        rest = [row for position in range(stop, 120) for row in step(restored, position)]
        store.append(run, rest)
    assert table(done + rest, "trades") == table(expected, "trades")
    assert [row.values for row in done + rest] == [row.values for row in expected]
    assert len(table(expected, "trades")) > 3


# {
#   "責務": {
#     "test_late_decision_is_not_ordered":
#       "約定の足の始まりの2秒前までに終わらない判断は、注文にならないことを確認する"
#   },
#   "処理": ["期限の直前と期限の時刻で判断して、行と判断の時刻を比べる"],
#   "引数": {"entry": "建て方"},
#   "戻り値": []
# }
@pytest.mark.parametrize("entry", ["market", "limit"])
def test_late_decision_is_not_ordered(entry):
    now = at(0, 10)
    options = Options(entry, 0.0, (), 0.02)
    deadline = now + MINUTE_MS - 2_000
    assert decision_deadline_ms(now) == deadline
    on_time = make_account()
    rows = on_time.on_signals([(signal(now), options)], RATES, lambda: deadline - 1)
    assert events(rows) == [("pending", None)]
    assert table(rows, "orders")[0]["decided_ms"] == deadline - 1
    late = make_account()
    rows = late.on_signals([(signal(now), options)], RATES, lambda: deadline)
    assert events(rows) == [("rejected", "late")]
    (order,) = table(rows, "orders")
    assert order["decided_ms"] == deadline and order.get("quantity") is None
    assert late.open_keys() == set()


# {
#   "責務": {
#     "test_decision_time_is_taken_after_the_rates_are_read":
#       "円の値の読み込みで期限を過ぎた注文が、遅れになることを確認する"
#   },
#   "処理": ["円の値を読むと時計が進むようにして、2件目の判断を期限の後にする"],
#   "引数": {},
#   "戻り値": []
# }
def test_decision_time_is_taken_after_the_rates_are_read():
    now = at(0, 10)
    clock = [now + 10_000]

    # {
    #   "責務": {"SlowRates": "読むたびに時計を進める円の値"},
    #   "フィールド": {}
    # }
    class SlowRates:
        # {
        #   "責務": {"at": "時計を30秒進めて、円は1を返す"},
        #   "処理": ["時計を進める"],
        #   "引数": {"currency": "通貨", "ts_ms": "時刻", "venue": "取引先"},
        #   "戻り値": {"value": "1"}
        # }
        def at(self, currency, ts_ms, venue, *, max_age_ms=None):
            clock[0] += 30_000
            return 1.0

    batch = [
        (signal(now, ev=2.0), MARKET),
        (signal(now, symbol="EUR_JPY"), MARKET),
    ]
    account = make_account()
    rows = account.on_signals(batch, SlowRates(), lambda: clock[0])
    assert events(rows) == [("pending", None), ("rejected", "late")]


# {
#   "責務": {"test_new_entries_ask_the_rate_with_the_age_limit": "新規は上限つきで読む"},
#   "処理": ["合図を1件渡し、円の値を読む時の引数を記録する"],
#   "引数": {},
#   "戻り値": []
# }
def test_new_entries_ask_the_rate_with_the_age_limit():
    now = at(0, 10)
    asked = []

    # {
    #   "責務": {"RecordingRates": "読んだ古さの上限を記録し、円は1を返す"},
    #   "フィールド": {}
    # }
    class RecordingRates:
        # {
        #   "責務": {"at": "古さの上限を記録して、円は1を返す"},
        #   "処理": ["上限を一覧に足す"],
        #   "引数": {
        #     "currency": "通貨", "ts_ms": "時刻", "venue": "取引先", "max_age_ms": "古さの上限"
        #   },
        #   "戻り値": {"value": "1"}
        # }
        def at(self, currency, ts_ms, venue, *, max_age_ms=None):
            asked.append(max_age_ms)
            return 1.0

    account = make_account()
    account.on_signals([(signal(now, ev=2.0), MARKET)], RecordingRates(), lambda: now + 1000)
    assert asked
    assert set(asked) == {ENTRY_RATE_MAX_AGE_MS}
    assert account.open_keys() == {KEY}


# {
#   "責務": {
#     "test_quote_tail_signal_never_opens_in_the_judge_account":
#       "気配の足を含む入力の合図を、判定の口座は建てず理由を残すことを確認する"
#   },
#   "処理": ["同じ合図を判定、研究、銘柄の台帳に渡して、注文の行を比べる"],
#   "引数": {"name": "口座", "opens": "建てる口座か"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("name", "opens"), [("judge", False), ("research", True), ("symbol:gmo_fx:USD_JPY", True)]
)
def test_quote_tail_signal_never_opens_in_the_judge_account(name, opens):
    account = make_account(name)
    pred_ms = at(0, 10)
    tail = signal(pred_ms, trade_ms=pred_ms - 3_600_000, quote_tail=True)
    rows = account.on_signals([(tail, MARKET)], RATES, lambda: pred_ms + 20_000)
    (order,) = table(rows, "orders")
    assert order["quote_tail"] == 1
    assert order["trade_ms"] == pred_ms - 3_600_000
    assert order["decided_ms"] == pred_ms + 20_000
    assert (order.get("quantity") is not None) is opens
    assert bool(account.open_keys()) is opens
    expected = ("pending", None) if opens else ("rejected", "quote_tail")
    assert events(rows) == [expected]


# {
#   "責務": {
#     "test_quote_tail_signal_does_not_block_the_judge_account":
#       "建てない合図が、判定の口座の他の合図の判断に影響しないことを確認する"
#   },
#   "処理": ["同じ通貨の逆向きの合図を一緒に渡す"],
#   "引数": {},
#   "戻り値": []
# }
def test_quote_tail_signal_does_not_block_the_judge_account():
    account = make_account()
    pred_ms = at(0, 10)
    tail = signal(pred_ms, direction=-1, version="tail", quote_tail=True, ev=-9.0)
    full = signal(pred_ms, version="full")
    rows = account.on_signals([(tail, MARKET), (full, MARKET)], RATES)
    found = {row["version"]: row.get("quantity") for row in table(rows, "orders")}
    assert found["tail"] is None and found["full"] is not None
    assert events(rows) == [("rejected", "quote_tail"), ("pending", None)]


# {
#   "責務": {
#     "test_close_order_keeps_the_input_mark_after_restart":
#       "再起動して決済した注文にも、入力の印が残ることを確認する"
#   },
#   "処理": ["建てた行を保存して口座を組み立て直し、全決済する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_close_order_keeps_the_input_mark_after_restart(tmp_path):
    pred_ms = at(0, 10)
    account = make_account("research")
    tail = signal(pred_ms, trade_ms=pred_ms - MINUTE_MS, quote_tail=True)
    rows = account.on_signals([(tail, MARKET)], RATES)
    series = flat_series(pred_ms + MINUTE_MS, 3)
    rows += account.on_bar(KEY, bar_at(series, 0), RATES)
    with PaperStore(tmp_path / "paper.sqlite") as paper:
        paper.append(paper.start_run(1, "test", {}), rows)
        state = paper.open_state("research")
    state.last_bars[KEY] = bar_at(series, 0)
    restored = PaperAccount(account.spec, account.config, state)
    made = restored.close_all(at(1, 3, 30), RATES, {KEY})
    (close,) = table(made, "orders")
    assert close["kind"] == "close"
    assert (close["trade_ms"], close["quote_tail"]) == (pred_ms - MINUTE_MS, 1)


# {
#   "責務": {"drive": "常駐の処理と同じ順に、足、全決済、日の締め、合図を口座へ渡す"},
#   "処理": [
#     "分ごとに足のある銘柄の足を渡す",
#     "取引日の3時30分の5分後以後は、全決済する",
#     "取引日の最後の分は、持ち越す建玉の評価と費用の行を作る",
#     "次の予測の時刻の合図を、観測させてから注文させる"
#   ],
#   "引数": {
#     "account": "口座", "frames": "銘柄と1分足", "batches": "予測の時刻と(合図, 条件)の一覧",
#     "start_ms": "最初の分", "end_ms": "終わりの分(含まない)", "mode": "建玉の数え方"
#   },
#   "戻り値": {"rows": "追記する行"}
# }
def drive(account, frames, batches, start_ms, end_ms, mode="symbol"):
    positions = {
        symbol: {int(ts): number for number, ts in enumerate(series.ts_ms)}
        for symbol, series in frames.items()
    }
    rows = []
    for minute in range(start_ms, end_ms, MINUTE_MS):
        for symbol, series in frames.items():
            if minute in positions[symbol]:
                bar = bar_at(series, positions[symbol][minute])
                rows += account.on_bar(f"gmo_fx:{symbol}", bar, RATES)
        day = int(trading_day(minute))
        close_ms = int(next_close_all(day * DAY_MS - 2 * HOUR_MS))
        if minute >= close_ms + 5 * MINUTE_MS:
            rows += account.close_all(close_ms, RATES, account.overdue_keys(close_ms))
        pred_ms = minute + MINUTE_MS
        if int(trading_day(pred_ms)) != day:
            rows += account.mark_day(day, RATES)
        batch = batches.get(pred_ms, [])
        for item, _ in batch:
            account.observe(item)
        if batch:
            rows += account.on_signals(batch, RATES, position_mode=mode)
    return rows


# {
#   "責務": {"day_signal": "1日後の版の合図を作る"},
#   "処理": ["時間幅を11440にする"],
#   "引数": {"pred_ms": "予測の時刻", "direction": "向き", "changes": "置き換える項目"},
#   "戻り値": {"signal": "合図"}
# }
def day_signal(pred_ms, direction=1, **changes):
    values = {"horizon_min": 11440, "version": "day", "stop_width": 5.0} | changes
    return signal(pred_ms, direction, **values)


# {
#   "責務": {"day_order_run": "1日後の建玉を9時に建てて、決まった時刻の決済まで調べる"},
#   "処理": [
#     "3時30分の後も建玉が残り、全決済の対象にならないことを調べる",
#     "1日後の決済の時刻の足で決済することを調べる"
#   ],
#   "引数": {"entry_day": "建てる日の番号", "exit_ms": "決済の時刻"},
#   "戻り値": []
# }
def day_order_run(entry_day, exit_ms):
    # 0は水曜で翌日9時、2は金曜で土曜3時30分に決済する
    pred_ms = at(entry_day, 9)
    series = flat_series(pred_ms, (exit_ms - pred_ms) // MINUTE_MS + 3)
    account = make_account()
    batches = {pred_ms: [(day_signal(pred_ms), MARKET)]}
    rows = drive(account, {"USD_JPY": series}, batches, pred_ms - MINUTE_MS, exit_ms)
    close_ms = at(entry_day, 27, 30)
    assert table(rows, "trades") == []
    assert account.open_keys() == {KEY}
    assert account.overdue_keys(close_ms) == set()
    assert account.close_all(close_ms, RATES) == []
    if exit_ms > close_ms:
        # 建玉を持ったまま、取引日を締められる
        (daily,) = table(account.end_day(int(trading_day(pred_ms))), "daily")
        assert daily["trades"] == 0
    rows = drive(account, {"USD_JPY": series}, {}, exit_ms, exit_ms + MINUTE_MS)
    (trade,) = table(rows, "trades")
    assert (trade["entry_ms"], trade["exit_ms"]) == (pred_ms + MINUTE_MS, exit_ms)
    assert trade["reason"] == "horizon"


# {
#   "責務": {"test_paper_day_order_survives_close_all": "水曜の建玉が翌日9時に決済する"},
#   "処理": ["3時30分をまたいで、翌日9時の決済を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_day_order_survives_close_all():
    day_order_run(0, at(1, 9))


# {
#   "責務": {"test_paper_day_order_friday": "金曜の建玉が土曜3時30分に決済する"},
#   "処理": ["金曜9時に建てて、土曜3時30分の決済を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_day_order_friday():
    day_order_run(2, at(2, 27, 30))


# {
#   "責務": {
#     "test_paper_day_entry_start_only":
#       "日の初めだけの指定では、日の初めの合図だけで注文することを確認する"
#   },
#   "処理": ["FXと暗号資産の合図を時刻と指定を変えて渡す"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_day_entry_start_only():
    noon = day_signal(at(0, 12))
    morning = day_signal(at(0, 9), version="morning")
    anytime = Options("market", 0.0, (), 0.02, day_entry="any")
    assert make_account().on_signals([(noon, MARKET)], RATES) == []
    assert events(make_account().on_signals([(morning, MARKET)], RATES)) == [("pending", None)]
    assert events(make_account().on_signals([(noon, anytime)], RATES)) == [("pending", None)]
    # 暗号資産の日の初めは7時
    crypto = {"source": "gmo_crypto", "symbol": "BTC_JPY", "base_symbol": "BTC_JPY"}
    for hour, expected in ((7, [("pending", None)]), (9, [])):
        item = day_signal(at(1, hour), **crypto)
        assert events(make_account().on_signals([(item, MARKET)], RATES)) == expected


METHODS = {
    "hold": {},
    "take_profit": {"exit_rule": "take_profit", "take_profit_atr": 1.5},
    "trail": {"exit_rule": "trail", "trail_start_atr": 1.0, "trail_gap_atr": 0.5},
    "repredict": {"exit_rule": "repredict"},
}


# {
#   "責務": {"method_options": "決済の方式の名前と建て方から、版の条件を作る"},
#   "処理": ["方式の項目を足す"],
#   "引数": {"method": "方式", "entry": "建て方"},
#   "戻り値": {"options": "条件"}
# }
def method_options(method, entry="market"):
    values = {"take_profit_atr": 0.0} | METHODS[method]
    return Options(entry=entry, risk_share=0.02, **values)


# {
#   "責務": {"test_paper_exit_matches_backtest": "同じ足と合図で、決済が過去データと同じになる"},
#   "処理": [
#     "乱歩の系列に建ての合図と後の予測の合図を置く",
#     "executeと、足を1本ずつ渡した口座の取引を比べる"
#   ],
#   "引数": {"method": "決済の方式", "entry": "建て方"},
#   "戻り値": []
# }
@pytest.mark.parametrize("entry", ["market", "limit"])
@pytest.mark.parametrize("method", list(METHODS))
def test_paper_exit_matches_backtest(method, entry):
    options = method_options(method, entry)
    plan = Plan(
        entry,
        options.take_profit_atr,
        CONFIG.portfolio.limit_minutes,
        options.trail_start_atr,
        options.trail_gap_atr,
        method == "repredict",
    )
    costs = Costs(FEE, CONFIG.slippage_spreads)
    seen = Counter()
    for seed in range(36):
        horizon = (15, 60, 240, 11440)[seed % 4]
        day = horizon == 11440
        carry = CONFIG.portfolio.carry.instrument("gmo_fx", "USD_JPY") if day else None
        # 1日後は9時の合図。他は3時30分をまたぐ時刻と、欠けのある系列を混ぜる
        start = at(0, 8, 54) if day else at(0, 1, 0) if seed % 3 == 0 else at(0, 10)
        count, position = (1500, 5) if day else (300, 5 + 7 * (seed % 5))
        # 3の倍数の種は、建てた直後に欠けを作る
        missing = [] if seed % 3 else [position + 4 + seed % 5]
        series = walk_series(start, count, seed=seed, step=0.02 if day else 0.08, missing=missing)
        pred_ms = int(series.ts_ms[position]) + MINUTE_MS
        random = np.random.default_rng(seed + 500)
        direction = 1 if seed % 2 else -1
        stop = (0.3, 0.8, 3.0)[(seed // 4) % 3]
        times = series.ts_ms[4::5] + MINUTE_MS
        sides = random.integers(-1, 2, len(times)).astype(np.int8)
        values = random.normal(0.0, 0.2, len(times))
        expected = execute(
            series,
            position,
            direction,
            stop,
            0.2,
            horizon,
            plan,
            costs,
            market="fx" if day else None,
            carry=carry,
            reprediction=Reprediction(times, sides, values),
        )
        if expected is None or expected.reason == "end":
            continue
        shared = {"horizon_min": horizon, "stop_width": stop, "atr": 0.2, "version": "v"}
        batches = {
            int(ts_ms): [(signal(int(ts_ms), int(side), ev=float(ev), **shared), options)]
            for ts_ms, side, ev in zip(times, sides, values, strict=True)
            if ts_ms > pred_ms
        }
        item = signal(
            pred_ms,
            direction,
            price=float(series.close[position]),
            spread=float(series.spread[position]),
            **shared,
        )
        batches[pred_ms] = [(item, options)]
        account = make_account()
        # 後の合図は決済の判定にだけ使い、建てないようにする
        account.on_signals(batches.pop(pred_ms), RATES)
        rows = []
        for bar in range(position + 1, len(series.ts_ms)):
            rows += account.on_bar(KEY, bar_at(series, bar), RATES)
            if not account.open_keys():
                break
            now = int(series.ts_ms[bar]) + MINUTE_MS
            if int(trading_day(now)) != int(trading_day(now - MINUTE_MS)):
                rows += account.mark_day(int(trading_day(now - MINUTE_MS)), RATES)
            for later, _ in batches.get(now, []):
                account.observe(later)
        (trade,) = table(rows, "trades")
        seen[expected.reason] += 1
        assert (trade["entry_ms"], trade["exit_ms"]) == (expected.entry_ms, expected.exit_ms)
        assert trade["reason"] == expected.reason
        assert float(trade["entry_price"]) == expected.entry_price
        assert float(trade["exit_price"]) == expected.exit_price
        unit = float(trade["pnl_yen"] / trade["quantity"])
        assert unit == pytest.approx(expected.pnl_rate * expected.entry_price, abs=1e-9)
        booked = table(rows, "marks")
        assert bool(booked) is bool(day and expected.day_parts)
    wanted = {"stop", "horizon", "gap"}
    if method != "hold":
        wanted.add(method)
    assert wanted <= set(seen), seen


# {
#   "責務": {
#     "test_paper_restart_keeps_exit_state": "組み直した口座の水準と決済が同じになる"
#   },
#   "処理": [
#     "追いかける決済と予想し直す決済の版を交互に建てる",
#     "途中で保存して組み立て直し、残りの行が止めない場合と同じか比べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "stop": "組み立て直す分の位置"},
#   "戻り値": []
# }
@pytest.mark.parametrize("stop", [7, 8, 11, 12, 13, 19, 33, 61])
def test_paper_restart_keeps_exit_state(tmp_path, stop):
    series = walk_series(at(0, 10), 240, seed=21, step=0.12)
    options = [method_options("trail"), method_options("repredict")]
    random = np.random.default_rng(4)
    sides = random.integers(-1, 2, 240)
    values = random.normal(0.0, 0.3, 240)

    # {
    #   "責務": {"step": "1本の足と、5分ごとの予測と合図を口座に渡す"},
    #   "処理": ["足を処理して、予測の行と合図を渡す"],
    #   "引数": {"account": "口座", "position": "足の位置"},
    #   "戻り値": {"rows": "行"}
    # }
    def step(account, position):
        rows = account.on_bar(KEY, bar_at(series, position), RATES)
        if position % 5 != 4:
            return rows
        pred_ms = int(series.ts_ms[position]) + MINUTE_MS
        batch = []
        for number, chosen in enumerate(options):
            item = signal(
                pred_ms,
                int(sides[position] if number else (1 if position % 2 else -1)),
                ev=float(values[position]),
                price=float(series.close[position]),
                stop_width=0.9,
                atr=0.15,
                horizon_min=60,
                version=f"v{number}",
            )
            row = {
                "version": item.version,
                "pred_ms": pred_ms,
                "source": item.source,
                "symbol": item.symbol,
                "horizon_min": item.horizon_min,
                "entry": item.direction,
                "ev": item.ev,
                "status": "ok",
            }
            rows.append(Row("predictions", row))
            account.observe(item)
            batch.append((item, chosen))
        # 2つの版を別の枠にして、両方の方式の建玉を持つ
        for pair in batch:
            if (position // 5) % 2 == int(pair[0].version[1]):
                rows += account.on_signals([pair], RATES)
        return rows

    plain = make_account()
    expected = [row for position in range(240) for row in step(plain, position)]
    with PaperStore(tmp_path / "paper.sqlite") as store:
        run = store.start_run(0, "t", {})
        account = make_account()
        done = []
        for position in range(stop):
            done += step(account, position)
        last = int(series.ts_ms[stop - 1])
        store.append(run, [*done, Row("progress", {"minute_ms": last, "live": 1, "cursors": {}})])
        state = store.open_state("judge")
        state.cursors = {KEY: last}
        state.last_bars = {KEY: bar_at(series, stop - 1)}
        state.previous_bars = {KEY: bar_at(series, stop - 2)}
        restored = PaperAccount(AccountSpec("judge", BUDGET, {}, None), CONFIG, state)
        rest = [row for position in range(stop, 240) for row in step(restored, position)]
        store.append(run, rest)
    assert [row.values for row in done + rest] == [row.values for row in expected]
    reasons = Counter(row["reason"] for row in table(expected, "trades"))
    assert reasons["trail"] and reasons["repredict"]
    assert any(row["trail_level"] is not None for row in table(expected, "exit_states"))


# {
#   "責務": {"test_paper_mark_and_carry_rows": "日の締めで評価と費用の行が1件ずつ足される"},
#   "処理": [
#     "水曜の売りを持ち越して締め、行の値を調べる",
#     "翌日の決済の損益が、行と決済した日の分の合計になることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_mark_and_carry_rows():
    pred_ms = at(0, 9)
    series = flat_series(pred_ms, 1443, moves={at(0, 10): -1.0, at(1, 8): 3.0})
    account = make_account()
    item = day_signal(pred_ms, -1)
    batches = {pred_ms: [(item, MARKET)]}
    frames = {"USD_JPY": series}
    rows = drive(account, frames, batches, pred_ms - MINUTE_MS, at(1, 7))
    (order,) = [row for row in table(rows, "orders") if row["kind"] == "open"]
    quantity = order["quantity"]
    (entry,) = [Decimal(row["price"]) for row in table(rows, "order_events") if row.get("price")]
    mark, carry = table(rows, "marks")
    day = int(trading_day(pred_ms))
    assert (mark["kind"], mark["day"], mark["ts_ms"]) == ("mark", day, at(1, 7))
    assert (carry["kind"], carry["day"], carry["days"]) == ("carry", day, 3)
    fee = Decimal(str(FEE)) * entry
    assert mark["price"] == Decimal("99.0")
    assert mark["amount_yen"] == quantity * (entry - Decimal("99.0") - fee)
    # 木曜7時の区切りは3日分
    rate = Decimal("0.0003")
    assert carry["amount_yen"] == -quantity * entry * rate * 3
    assert account.mark_day(day, RATES) == []
    rows += drive(account, frames, {}, at(1, 7), at(1, 9, 2))
    (trade,) = table(rows, "trades")
    assert len(table(rows, "marks")) == 2
    assert trade["exit_ms"] == at(1, 9)
    gross = quantity * (entry - trade["exit_price"])
    fees = quantity * Decimal(str(FEE)) * (entry + trade["exit_price"])
    assert trade["fee_yen"] == fees
    assert trade["pnl_yen"] == gross - fees + carry["amount_yen"]
    (daily,) = table(account.end_day(day + 1), "daily")
    assert daily["realized_yen"] == trade["pnl_yen"]


# {
#   "責務": {
#     "test_paper_close_books_a_crossed_boundary":
#       "締めを通らずに区切りを越えて決済した建玉も、前の日の行を残すことを確認する"
#   },
#   "処理": ["区切りの後の欠けで決済して、行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_close_books_a_crossed_boundary():
    pred_ms = at(0, 9)
    account = make_account()
    rows = account.on_signals([(day_signal(pred_ms, -1), MARKET)], RATES)
    series = flat_series(pred_ms + MINUTE_MS, 3)
    rows += account.on_bar(KEY, bar_at(series, 0), RATES)
    # 締めを通らずに、区切りの後の欠けで決済する
    later = bar_at(flat_series(at(1, 8), 1, price=101.0), 0)
    rows += account.on_bar(KEY, later, RATES)
    (trade,) = table(rows, "trades")
    assert trade["reason"] == "gap"
    assert [(row["kind"], row["day"]) for row in table(rows, "marks")] == [
        ("mark", int(trading_day(pred_ms))),
        ("carry", int(trading_day(pred_ms))),
    ]


# {
#   "責務": {
#     "test_paper_day_position_without_bars_is_closed_after_four_days":
#       "足が届かない1日後の建玉が4日後に決済されることを確認する"
#   },
#   "処理": ["期限の直前と期限で対象を調べて決済する"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_day_position_without_bars_is_closed_after_four_days():
    pred_ms = at(0, 9)
    account = make_account()
    account.on_signals([(day_signal(pred_ms), MARKET)], RATES)
    account.on_bar(KEY, bar_at(flat_series(pred_ms + MINUTE_MS, 1), 0), RATES)
    limit = at(1, 9) + 4 * DAY_MS
    assert account.stale_keys(limit - MINUTE_MS) == set()
    assert account.stale_keys(limit) == {KEY}
    rows = account.close_stale(limit, RATES, {KEY})
    (trade,) = table(rows, "trades")
    assert (trade["reason"], trade["exit_ms"]) == ("gap", limit)
    assert account.open_keys() == set()


# {
#   "責務": {"test_paper_position_modes": "時間幅ごとの数え方の上限と向きの判定を確認する"},
#   "処理": ["同じ銘柄の合図を2つの数え方の口座に渡して比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_position_modes():
    now = at(0, 10)
    wide = {"stop_width": 10.0, "cost": 0.01}
    shares = (0.012, 0.005, 0.02)
    batches = [
        (
            signal(now + number * MINUTE_MS, version=f"v{horizon}", horizon_min=horizon, **wide),
            Options("market", 0.0, (), share),
        )
        for number, (share, horizon) in enumerate(zip(shares, (240, 60, 15), strict=True))
    ]
    config = make_config(lot_sizes={})
    single, split = make_account(config=config), make_account(config=config)
    found = []
    for item in batches:
        assert events(single.on_signals([item], RATES))[0][0] in ("pending", "rejected")
        found += table(split.on_signals([item], RATES, position_mode="horizon"), "orders")
    assert single.open_keys() == {KEY}
    assert [row["sized_by"] for row in found] == ["risk", "risk", "risk"]
    assert [float(row["risk"]) for row in found] == pytest.approx([1200.0, 500.0, 300.0])
    # 同じ時刻の反対の向きは、同じ時間幅の中だけで建てない
    small = Options("market", 0.0, (), 0.005)
    pair = [
        (signal(now, 1, version="long", horizon_min=60, **wide), small),
        (signal(now, -1, version="short", **wide), small),
    ]
    assert events(make_account().on_signals(pair, RATES)) == [("rejected", "opposite")] * 2
    rows = make_account(config=config).on_signals(pair, RATES, position_mode="horizon")
    assert [status for status, _ in events(rows)] == ["pending", "pending"]


# {
#   "責務": {
#     "test_paper_daily_loss_counts_unrealized":
#       "持ち越す建玉の含み損が日の損失に入ることを確認する"
#   },
#   "処理": ["値下がりと値上がりと区切りの後で、次の合図の扱いを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_daily_loss_counts_unrealized():
    config = make_config(daily_loss_share=0.001, lot_sizes={})
    pred_ms = at(0, 9)
    for move, expected in ((-5.0, "daily_loss"), (5.0, None)):
        account = make_account(config=config)
        series = flat_series(pred_ms, 130, moves={at(0, 10): move})
        batches = {pred_ms: [(day_signal(pred_ms, stop_width=50.0), MARKET)]}
        drive(account, {"USD_JPY": series}, batches, pred_ms - MINUTE_MS, at(0, 11))
        later = signal(at(0, 11), symbol="EUR_JPY", stop_width=50.0)
        rows = account.on_signals([(later, MARKET)], RATES)
        assert events(rows) == [("rejected", expected) if expected else ("pending", None)]
    # 前の取引日の値下がりは、区切りの後の日の損失に数えない
    account = make_account(config=config)
    series = flat_series(pred_ms, 1400, moves={at(0, 10): -5.0})
    batches = {pred_ms: [(day_signal(pred_ms, stop_width=50.0), MARKET)]}
    drive(account, {"USD_JPY": series}, batches, pred_ms - MINUTE_MS, at(1, 8))
    assert account.open_keys() == {KEY}
    later = signal(at(1, 8), symbol="EUR_JPY", stop_width=50.0)
    assert events(account.on_signals([(later, MARKET)], RATES)) == [("pending", None)]


# {
#   "責務": {
#     "test_paper_matches_run_account_with_day_positions":
#       "1日後と方式と時間幅ごとの数え方を混ぜた口座が、過去データの模擬と同じになる"
#   },
#   "処理": [
#     "区切りの前後の足の終値を同じにした2銘柄の価格を作る",
#     "同じ版と合図を、口座の模擬と1分ずつの口座に渡して、取引と建てない理由を比べる"
#   ],
#   "引数": {"seed": "乱数の種", "mode": "建玉の数え方"},
#   "戻り値": []
# }
@pytest.mark.parametrize("mode", ["symbol", "horizon"])
@pytest.mark.parametrize("seed", [2, 4, 5, 6, 7])
def test_paper_matches_run_account_with_day_positions(seed, mode):
    # 時間幅ごとの建玉が同じ銘柄に並ぶように、金額の上限は大きくする
    config = make_config(
        daily_loss_share=0.0008,
        symbol_share=5.0,
        group_share=20.0,
        open_risk_share=1.0,
        lot_sizes={},
    )
    random = np.random.default_rng(seed)
    start = at(0, 7)
    count = 3 * 1440
    prices = {}
    for number, symbol in enumerate(("USD_JPY", "EUR_JPY")):
        series = walk_series(start, count, seed=seed + 100 * number, step=0.03)
        # 区切りの値は、締めの前の足と区切りの足で同じにする
        for day in (1, 2):
            edge = (at(day, 7) - start) // MINUTE_MS
            series.close[edge] = series.close[edge - 1]
            series.high[edge] = max(series.high[edge], series.close[edge])
            series.low[edge] = min(series.low[edge], series.close[edge])
        prices[symbol] = series
    made = (
        ("day", "USD_JPY", 11440, 60, 6.0, method_options("hold")),
        ("short", "USD_JPY", 15, 5, 0.3, method_options("trail")),
        ("long", "USD_JPY", 240, 15, 0.8, method_options("repredict", "limit")),
        ("other", "EUR_JPY", 11440, 60, 6.0, method_options("trail")),
        ("fixed", "EUR_JPY", 60, 5, 0.4, method_options("take_profit")),
    )
    chosen, batches = [], {}
    for version, symbol, horizon, step, stop, options in made:
        options = replace(options, risk_share=0.001)
        series = prices[symbol]
        rows = []
        # 60分ごとの版は、日本時間の正時(9時を含む)に予測する
        first = start + (60 if step == 60 else 5) * MINUTE_MS
        for ts_ms in range(first, start + (count - 1500) * MINUTE_MS, step * MINUTE_MS):
            # 短い版は9時の5分後から建てて、日の初めの1日後の合図に枠を残す
            if horizon != 11440 and (ts_ms - start) % DAY_MS < 125 * MINUTE_MS:
                continue
            direction = int(random.integers(-1, 2))
            ev = direction * float(random.uniform(0.0, 0.5))
            # 日の初めの1日後の合図は必ず向きを持ち、同じ時刻の中で先に調べる
            if horizon == 11440 and ts_ms in (at(0, 9), at(1, 9)):
                direction = direction or 1
                ev = direction * 5.0
            rows.append((ts_ms, direction, ev))
            index = (ts_ms - MINUTE_MS - start) // MINUTE_MS
            item = signal(
                ts_ms,
                direction,
                symbol,
                version=version,
                horizon_min=horizon,
                ev=ev,
                stop_width=stop,
                atr=0.1,
                price=float(series.close[index]),
                spread=float(series.spread[index]),
            )
            batches.setdefault(ts_ms, []).append((item, options))
        arrays = {
            "ts_ms": np.array([row[0] for row in rows], dtype=np.int64),
            "direction": np.array([row[1] for row in rows], dtype=np.int8),
            "ev": np.array([row[2] for row in rows]),
            "cost": np.full(len(rows), 0.02),
            "stop_width": np.full(len(rows), stop),
            "atr": np.full(len(rows), 0.1),
        }
        candidate = Candidate(
            version,
            1,
            "fxcm",
            symbol,
            horizon,
            step,
            "logistic",
            "change",
            "gmo_fx",
            symbol,
            arrays,
            10**15,
        )
        chosen.append(Chosen(candidate, options))
    frames = {price_key("gmo_fx", symbol): series for symbol, series in prices.items()}
    end = start + count * MINUTE_MS
    expected = simulate_account(chosen, frames, start, end, config, position_mode=mode)
    account = make_account(config=config)
    rows = drive(account, prices, batches, start, end, mode)

    trades = sorted(table(rows, "trades"), key=lambda row: (row["entry_ms"], row["version"]))
    wanted = sorted(
        zip(expected.trades, expected.versions, strict=True),
        key=lambda item: (item[0].entry_ms, item[1]),
    )
    assert [(row["version"], row["entry_ms"], row["exit_ms"], row["reason"]) for row in trades] == [
        (version, trade.entry_ms, trade.exit_ms, trade.reason) for trade, version in wanted
    ]
    for row, (trade, _) in zip(trades, wanted, strict=True):
        assert float(row["pnl_yen"]) == pytest.approx(trade.pnl_rate, abs=1e-6)
    reasons = Counter(
        row["reason"] for row in table(rows, "order_events") if row["status"] == "rejected"
    )
    assert reasons == expected.skipped
    assert len(trades) > 10 and expected.skipped["daily_loss"] > 0
    assert {"day", "other"} <= set(expected.versions)
    assert {row["version"] for row in table(rows, "marks")} <= {"day", "other"}
    assert table(rows, "marks")
    # 日に分けた損益は、決済した建玉では模擬の日ごとの損益と同じ
    daily = Counter()
    for trade in expected.trades:
        for day, value in trade.day_parts or ((int(trading_day(trade.exit_ms)), trade.pnl_rate),):
            daily[day] += value
    booked = Counter()
    earlier = Counter()
    for row in table(rows, "marks"):
        booked[row["day"]] += float(row["amount_yen"])
        earlier[row["version"], row["pred_ms"]] += float(row["amount_yen"])
    for row in trades:
        booked[row["exit_day"]] += float(row["pnl_yen"]) - earlier[row["version"], row["pred_ms"]]
    for day, value in daily.items():
        assert booked[day] == pytest.approx(value, abs=1e-6)


# {
#   "責務": {
#     "test_paper_daily_loss_excludes_earlier_days_of_a_closed_trade":
#       "前の日の分の損が、決済した日の損失に入らないことを確認する"
#   },
#   "処理": ["前の日に下げた建玉を翌日に決済して、次の合図が建つことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_daily_loss_excludes_earlier_days_of_a_closed_trade():
    config = make_config(daily_loss_share=0.001, lot_sizes={})
    pred_ms = at(0, 9)
    series = flat_series(pred_ms, 1446, moves={at(0, 10): -5.0})
    account = make_account(config=config)
    batches = {pred_ms: [(day_signal(pred_ms, stop_width=50.0), MARKET)]}
    rows = drive(account, {"USD_JPY": series}, batches, pred_ms - MINUTE_MS, at(1, 9, 5))
    (trade,) = table(rows, "trades")
    assert trade["pnl_yen"] < -100 and trade["exit_ms"] == at(1, 9)
    later = signal(at(1, 9, 5), symbol="EUR_JPY", stop_width=50.0)
    assert events(account.on_signals([(later, MARKET)], RATES)) == [("pending", None)]


# {
#   "責務": {
#     "test_paper_usable_budget_ignores_unrealized_gains":
#       "含み益で使える予算が増えないことを確認する"
#   },
#   "処理": ["確定した損の後に含み益の建玉を持ち、予算が先に効く注文の証拠金を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_usable_budget_ignores_unrealized_gains():
    config = make_config(
        lot_sizes={}, symbol_share=5.0, group_share=50.0, open_risk_share=5.0, daily_loss_share=0.9
    )
    account = make_account(config=config)
    lose(account, at(0, 8), fall=20.0)
    held = day_signal(at(0, 9), symbol="EUR_JPY", stop_width=50.0)
    options = Options("market", 0.0, (), 0.2)
    (first,) = table(account.on_signals([(held, options)], RATES), "orders")
    series = flat_series(at(0, 9, 1), 5, moves={at(0, 9, 3): 30.0})
    for position in range(5):
        account.on_bar("gmo_fx:EUR_JPY", bar_at(series, position), RATES)
    last = signal(at(0, 9, 6), symbol="GBP_JPY", stop_width=1.0)
    (order,) = table(account.on_signals([(last, Options("market", 0.0, (), 0.9))], RATES), "orders")
    assert order["sized_by"] == "budget"
    lost = -account._realized[int(trading_day(at(0, 9)))]
    assert lost > 1000
    assert order["margin"] == BUDGET - lost - first["margin"]


# {
#   "責務": {
#     "test_paper_early_exit_releases_the_slot":
#       "予想し直して決済する分の判断で、枠が空くことを確認する"
#   },
#   "処理": ["反対の合図を観測させて、決済する足の分の合図が建つことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_paper_early_exit_releases_the_slot():
    pred_ms = at(0, 10)
    series = flat_series(pred_ms, 10, moves={pred_ms + 2 * MINUTE_MS: 1.0})
    account = make_account()
    options = method_options("repredict")
    item = signal(pred_ms, horizon_min=60, stop_width=5.0, version="held")
    account.on_signals([(item, options)], RATES)
    for position in range(1, 6):
        account.on_bar(KEY, bar_at(series, position), RATES)
        if position == 4:
            # 位置4の足の終わりを予測の時刻とする、反対の向きの合図
            account.observe(replace(item, pred_ms=pred_ms + 5 * MINUTE_MS, direction=-1, ev=-1.0))
    # 位置6の足の始値で決済する。その足の開始の分の合図は、枠が空いたものとして建てる
    later = signal(pred_ms + 6 * MINUTE_MS, version="next")
    assert events(account.on_signals([(later, MARKET)], RATES)) == [("pending", None)]
    rows = account.on_bar(KEY, bar_at(series, 6), RATES)
    assert [row["reason"] for row in table(rows, "trades")] == ["repredict"]


# {
#   "責務": {
#     "test_paper_restart_keeps_marks": "再起動しても評価と費用が二重にならないことを確認する"
#   },
#   "処理": ["締めの後に保存して組み立て直し、止めない場合の行と比べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_paper_restart_keeps_marks(tmp_path):
    pred_ms = at(0, 9)
    series = flat_series(pred_ms, 1443, moves={at(0, 10): -1.0, at(1, 8): 3.0})
    frames = {"USD_JPY": series}
    batches = {pred_ms: [(day_signal(pred_ms, -1), MARKET)]}
    plain = make_account()
    first = drive(plain, frames, batches, pred_ms - MINUTE_MS, at(1, 7))
    rest = drive(plain, frames, {}, at(1, 7), at(1, 9, 2))
    with PaperStore(tmp_path / "paper.sqlite") as store:
        run = store.start_run(0, "t", {})
        account = make_account()
        done = drive(account, frames, batches, pred_ms - MINUTE_MS, at(1, 7))
        last = at(1, 6, 59)
        progress = Row("progress", {"minute_ms": last, "live": 1, "cursors": {}})
        store.append(run, [*done, progress])
        state = store.open_state("judge")
        position = int(np.searchsorted(series.ts_ms, last))
        state.last_bars = {KEY: bar_at(series, position)}
        state.cursors = {KEY: last}
        restored = PaperAccount(account.spec, account.config, state)
        assert restored.mark_day(int(trading_day(pred_ms)), RATES) == []
        again = drive(restored, frames, {}, at(1, 7), at(1, 9, 2))
        store.append(run, again)
        (found,) = store.open_state("judge").earlier.values()
    assert [row.values for row in again] == [row.values for row in rest]
    assert found == sum(row["amount_yen"] for row in table(first, "marks"))


# {
#   "責務": {"test_signal_weight_scales_amount": "建玉の重みが仮想取引の数量に効くことを確認する"},
#   "処理": ["重みを1、0.5、2、0、ごく小さい値にした合図の注文を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_signal_weight_scales_amount():
    pred_ms = at(0, 10)

    # {
    #   "責務": {"placed": "重みを指定した合図を、新しい口座に渡す"},
    #   "処理": ["予測の重みを置き換えた合図で、注文の行を作る"],
    #   "引数": {"weight": "建玉の重み"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def placed(weight):
        base = signal(pred_ms)
        weighted = replace(base, prediction=replace(base.prediction, weight=weight))
        return make_account().on_signals([(weighted, MARKET)], RATES)

    full = table(placed(1.0), "orders")[0]["quantity"]
    half = table(placed(0.5), "orders")[0]["quantity"]
    assert Decimal(0) < half <= full / 2
    assert half * 2 >= full * Decimal("0.9")
    # 上限を超えないよう、1を超える重みは使わない
    assert table(placed(2.0), "orders")[0]["quantity"] == full
    # 重み0は建てない合図と同じで、行を残さない
    assert table(placed(0.0), "orders") == []
    reasons = [row.get("reason") for row in table(placed(1e-9), "order_events")]
    assert reasons == ["weight"]
