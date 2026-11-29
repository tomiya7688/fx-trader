import sqlite3
from collections import Counter

import pytest
from runtime_data import (
    HOUR_MS,
    START,
    SYMBOL,
    Market,
    config,
    predictor,
    providers,
    run,
    target,
)

from fx_trader.ledger.analytics import by_account, join_outcomes, trade_metrics
from fx_trader.ledger.journal import load, save
from fx_trader.ledger.records import Decision, ModeChange, Outcome, Prediction, Trade
from fx_trader.ledger.records import Fill as LedgerFill
from fx_trader.ledger.records import Order as LedgerOrder
from fx_trader.models import MINUTE_MS
from fx_trader.modes.state import changes_for, make_reason, restore
from fx_trader.runtime.accounts import AccountSpec, StrategyView
from fx_trader.runtime.runtime import Runtime
from fx_trader.status.operations import submit_operation
from fx_trader.status.snapshot import (
    AccountDetail,
    AccountSnapshot,
    BalanceView,
    PositionView,
    Snapshot,
)
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store

MAIN, TREND = AccountSpec("main"), AccountSpec("trend-01", initial_cash=50_000.0)


@pytest.fixture
def ledger(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


@pytest.fixture
def status(tmp_path):
    with StatusStore(tmp_path / "status.sqlite3") as opened:
        yield opened


class Always:
    """いつも同じ向きを返す戦略。呼ばれた回数と、渡された値を残す"""

    def __init__(self, direction=1, name="always"):
        self.direction = direction
        self.name = name
        self.views: list[StrategyView] = []

    def entry_direction(self, view):
        self.views.append(view)
        return self.direction


def make(ledger, status, accounts=(MAIN, TREND), strategies=None, market=None, predict=None, **m):
    return Runtime(
        ledger,
        status,
        config(**m),
        [target()],
        providers(market or Market(), predict),
        accounts=list(accounts),
        strategies=strategies,
    )


def entry_orders(slot):
    return [item for item in slot.account.list_orders() if item.purpose == "entry"]


def request(status, ledger, kind, now_ms, **kwargs):
    result = submit_operation(ledger, status, kind, now_ms, **kwargs)
    assert result.accepted, result.code
    return result.request_id


def practice(account_id):
    # 全体と銘柄を承認した実践の状態。承認は一度した後の状態として始める
    at = START - HOUR_MS
    return [
        ModeChange(at, "all", "practice", make_reason("approve"), account_id),
        ModeChange(at, SYMBOL, "practice", make_reason("approve"), account_id),
    ]


def test_two_accounts_hold_separate_positions_in_the_same_symbol(ledger, status):
    runtime = make(ledger, status)
    assert runtime.start(START) == []
    assert runtime.account_ids == ("main", "trend-01")
    run(runtime, START, START + 5 * MINUTE_MS)
    main, other = runtime.slots["main"], runtime.slots["trend-01"]
    (first,), (second,) = main.account.list_positions(), other.account.list_positions()
    assert first.symbol == second.symbol == SYMBOL
    # 資金が違うので、数量が違う。口座も窓口もモードの管理も別のもの
    assert first.units > second.units
    assert main.account is not other.account and main.trader is not other.trader
    assert main.manager is not other.manager
    assert main.account.get_balance().cash != other.account.get_balance().cash
    # 口座の中では、同じ銘柄に建玉1つのまま
    run(runtime, START + 6 * MINUTE_MS, START + 14 * MINUTE_MS)
    assert len(main.account.list_positions()) == len(other.account.list_positions()) == 1
    # 互換: account、trader、manager は main を返す
    assert runtime.account is main.account and runtime.trader is main.trader
    assert runtime.manager is main.manager


def test_pnl_and_records_are_separate_per_account(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    run(runtime, START, START + 3 * HOUR_MS)
    trades = load(ledger, Trade)
    mine, theirs = by_account(trades, "main"), by_account(trades, "trend-01")
    assert mine and theirs and len(mine) + len(theirs) == len(trades)
    # 資金が2倍の口座のほうが、同じ予測で損益が大きい
    assert trade_metrics(mine)["total"] > trade_metrics(theirs)["total"] > 0
    # 取引、約定、注文、判定、予測のどれにも口座の識別子が付き、混ざらない
    for kind in (Trade, LedgerFill, LedgerOrder, Decision, Prediction):
        assert {item.account_id for item in load(ledger, kind)} == {"main", "trend-01"}
    assert len({item.trade_id for item in mine} & {item.trade_id for item in theirs}) > 0
    # 同じ番号の取引でも、鍵が違うので、互いを訂正しない
    assert len(trades) == len(mine) + len(theirs) and len(mine) > 3
    predictions = load(ledger, Prediction)
    assert len({item.key for item in predictions}) == len(predictions)
    assert len(by_account(predictions, "main")) == len(by_account(predictions, "trend-01"))
    # 口座ごとの予測と結果を、鍵で結べる
    outcomes = load(ledger, Outcome)
    pairs = join_outcomes(predictions, outcomes)
    assert len(by_account(pairs, "main")) == len(by_account(pairs, "trend-01")) > 3
    # 口座の残高は、口座ごとの初期の資金から始まっている
    main, other = runtime.slots["main"], runtime.slots["trend-01"]
    assert main.account.get_balance().cash > 100_000.0 > other.account.get_balance().cash > 50_000.0
    # 画面のスナップショットは、口座ごとの値を持つ
    _, snapshot = status.snapshot()
    ids = [item.account_id for item in snapshot.accounts]
    assert ids == ["main", "trend-01"]
    assert snapshot.accounts[0].balance.cash == pytest.approx(main.account.get_balance().cash)
    assert snapshot.accounts[1].balance.cash == pytest.approx(other.account.get_balance().cash)
    assert snapshot.virtual == AccountSnapshot(
        snapshot.accounts[0].balance, snapshot.accounts[0].positions
    )


def test_emergency_of_one_account_does_not_stop_the_other(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 3 * HOUR_MS + 5 * MINUTE_MS)
    main, other = runtime.slots["main"], runtime.slots["trend-01"]
    assert main.account.list_positions() and other.account.list_positions()
    request_id = request(status, ledger, "emergency_stop", last, account_id="trend-01")
    last = run(runtime, last + MINUTE_MS, last + 3 * MINUTE_MS)
    assert {item.id: item for item in status.requests()}[request_id].status == "done"
    # 止めた口座は、建玉を閉じて、新規を止める。もう一方は、そのまま建てる
    assert other.trader.emergency and other.account.list_positions() == ()
    assert not main.trader.emergency
    main_orders, other_orders = len(entry_orders(main)), len(entry_orders(other))
    run(runtime, last + MINUTE_MS, last + 3 * HOUR_MS)
    assert len(entry_orders(other)) == other_orders
    assert len(entry_orders(main)) > main_orders
    late = [item for item in load(ledger, Decision) if item.ts_ms > last + MINUTE_MS]
    reasons = {
        name: {item.reason for item in by_account(late, name)} for name in ("main", "trend-01")
    }
    assert reasons["trend-01"] <= {"stopped", "no_entry_time"}
    assert "ok" in reasons["main"]
    # モードの記録も口座ごとで、復元できる
    changes = load(ledger, ModeChange)
    assert restore(changes_for(changes, "trend-01")).mode("all") == "emergency"
    assert restore(changes_for(changes, "main")).mode("all") == "evaluation"
    assert restore(changes_for(changes, "trend-01")).resets == 0
    _, snapshot = status.snapshot()
    modes = {item.account_id: item.mode for item in snapshot.accounts}
    assert modes == {"main": "evaluation", "trend-01": "emergency"}


def test_an_emergency_request_without_an_account_stops_every_account(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 20 * MINUTE_MS)
    request(status, ledger, "emergency_stop", last)
    last = run(runtime, last + MINUTE_MS, last + 3 * MINUTE_MS)
    assert all(slot.trader.emergency for slot in runtime.slots.values())
    changes = load(ledger, ModeChange)
    for name in ("main", "trend-01"):
        assert restore(changes_for(changes, name)).mode("all") == "emergency"
    # 解除も、全口座にできる
    request(status, ledger, "release_emergency", last)
    run(runtime, last + MINUTE_MS, last + 3 * MINUTE_MS)
    assert not any(slot.trader.emergency for slot in runtime.slots.values())


def test_the_screen_can_stop_evaluation_of_only_one_account(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 20 * MINUTE_MS)
    request(status, ledger, "evaluation_stop", last, account_id="trend-01")
    last = run(runtime, last + MINUTE_MS, last + 3 * HOUR_MS)
    main, other = runtime.slots["main"], runtime.slots["trend-01"]
    assert other.account.list_positions() == () and len(entry_orders(main)) > 5
    _, snapshot = status.snapshot()
    shown = {item.account_id: item.evaluation_running for item in snapshot.accounts}
    assert shown == {"main": True, "trend-01": False}


def test_mode_stop_of_one_account_is_separate(ledger, status):
    # 下がる価格では、売る予測の口座は勝ち、いつも買う戦略の口座は負ける
    save(ledger, [*practice("main"), *practice("trend-01")])
    strategy = Always(1, "always-buy")
    runtime = make(
        ledger,
        status,
        strategies={"trend-01": strategy},
        accounts=(MAIN, AccountSpec("trend-01", initial_cash=100_000.0, policy="external")),
        market=Market(slope=-0.01),
        predict=predictor(-1),
        s2_window=3,
    )
    runtime.start(START)
    run(runtime, START, START + 3 * HOUR_MS)
    changes = load(ledger, ModeChange)
    stops = [item for item in changes if item.reason.startswith("stop:")]
    assert {item.account_id for item in stops} == {"trend-01"}
    assert all("S2" in item.reason and item.scope == SYMBOL for item in stops)
    trend = restore(changes_for(changes, "trend-01"))
    assert trend.mode(SYMBOL) == "evaluation" and trend.resets == 0
    main = restore(changes_for(changes, "main"))
    assert main.mode(SYMBOL) == "practice" and main.mode("all") == "practice"
    trades = load(ledger, Trade)
    assert all(item.pnl > 0 for item in by_account(trades, "main"))
    assert all(item.pnl < 0 for item in by_account(trades, "trend-01"))
    # 一方が止まっても、もう一方は建て続ける
    assert len(by_account(trades, "main")) > 5


def test_a_ledger_failure_stops_every_account(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 20 * MINUTE_MS)
    original = ledger.append_ledger

    def broken(rows):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(ledger, "append_ledger", broken)
    last = run(runtime, last + MINUTE_MS, last + 40 * MINUTE_MS)
    orders = {name: len(entry_orders(slot)) for name, slot in runtime.slots.items()}
    for slot in runtime.slots.values():
        assert "ledger_failed" in {item.code for item in slot.trader.emergencies}
    monkeypatch.setattr(ledger, "append_ledger", original)
    run(runtime, last + MINUTE_MS, last + 2 * HOUR_MS)
    assert orders == {name: len(entry_orders(slot)) for name, slot in runtime.slots.items()}
    changes = load(ledger, ModeChange)
    for name in ("main", "trend-01"):
        assert restore(changes_for(changes, name)).mode("all") == "emergency"


def test_a_runtime_fault_stops_every_account(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    runtime.fault(START + MINUTE_MS, RuntimeError("x"))
    assert all(
        "runtime_error" in {item.code for item in slot.trader.emergencies}
        for slot in runtime.slots.values()
    )


def test_restart_restores_each_account_state(ledger, status):
    first = make(ledger, status)
    first.start(START)
    last = run(first, START, START + 40 * MINUTE_MS)
    request(status, ledger, "emergency_stop", last, account_id="trend-01")
    last = run(first, last + MINUTE_MS, last + 3 * MINUTE_MS)
    first.request_stop(last)
    last = run(first, last + MINUTE_MS, last + 3 * MINUTE_MS)
    assert first.finished
    before = {
        name: (
            len(by_account(load(ledger, Decision), name)),
            len(by_account(load(ledger, Trade), name)),
        )
        for name in ("main", "trend-01")
    }
    again = make(ledger, status)
    assert again.start(last + MINUTE_MS) == []
    # 止めた口座は、止まったまま。他の口座は、止まっていない
    assert again.slots["trend-01"].trader.emergency
    assert not again.slots["main"].trader.emergency
    assert again.slots["trend-01"].manager.mode("all") == "emergency"
    assert again.slots["main"].manager.mode("all") == "evaluation"
    # 口座ごとの取引を記録から戻し、予測を重ねて処理しない
    assert len(again.slots["main"].trades) == before["main"][1] > 0
    assert len(again.slots["trend-01"].trades) == before["trend-01"][1] > 0
    again.tick(last + MINUTE_MS)
    after = {name: len(by_account(load(ledger, Decision), name)) for name in ("main", "trend-01")}
    assert after["trend-01"] == before["trend-01"][0]
    assert after["main"] <= before["main"][0] + 1


def test_restart_checks_the_published_positions_per_account(ledger, status):
    balance = BalanceView(50_000.0, 50_000.0, 0.0, 50_000.0)
    view = PositionView("gmo_fx-p1", SYMBOL, 1, 100.0, 0.0, 149.0, None, 100.0)
    clean = AccountDetail("main", "model", "evaluation", BalanceView(1.0, 1.0, 0.0, 1.0), ())
    stale = AccountDetail("trend-01", "model", "evaluation", balance, (view,))
    snapshot = Snapshot(virtual=AccountSnapshot(clean.balance, ()), accounts=(clean, stale))
    status.publish(snapshot, START - 5 * MINUTE_MS)
    runtime = make(ledger, status)
    problems = runtime.start(START)
    assert problems and all("gmo_fx-p1" in item for item in problems)
    # 前回の建玉が残っていた口座だけが、緊急停止になる
    assert runtime.slots["trend-01"].trader.emergency
    assert not runtime.slots["main"].trader.emergency
    run(runtime, START, START + 3 * HOUR_MS)
    assert entry_orders(runtime.slots["trend-01"]) == []
    assert entry_orders(runtime.slots["main"])
    changes = load(ledger, ModeChange)
    assert restore(changes_for(changes, "trend-01")).mode("all") == "emergency"
    assert restore(changes_for(changes, "main")).mode("all") == "evaluation"


def test_an_external_strategy_decides_the_direction(ledger, status):
    buy, sell = Always(1, "always-buy"), Always(-1, "always-sell")
    runtime = make(
        ledger,
        status,
        accounts=(
            AccountSpec("buy-01", policy="external"),
            AccountSpec("sell-01", policy="external"),
        ),
        strategies={"buy-01": buy, "sell-01": sell},
        predict=predictor(1),
    )
    runtime.start(START)
    run(runtime, START, START + 90 * MINUTE_MS)
    for name, side in (("buy-01", 1), ("sell-01", -1)):
        orders = entry_orders(runtime.slots[name])
        assert orders and {item.side for item in orders} == {side}
    # 予測は戦略の名前を版にして、口座の識別子を付けて残る
    made = load(ledger, Prediction)
    assert {(item.account_id, item.version) for item in made} == {
        ("buy-01", "always-buy"),
        ("sell-01", "always-sell"),
    }
    assert {item.direction for item in by_account(made, "sell-01")} == {-1}
    # 戦略には、口座、銘柄、価格が渡る
    view = buy.views[0]
    assert (view.account_id, view.symbol, view.horizon_min) == ("buy-01", SYMBOL, 15)
    assert view.ask > view.bid > 0 and view.position_side == 0
    # 判定は、建てる条件(時間帯など)を通る。自信と期待値の検査は省く
    reasons = Counter(item.reason for item in load(ledger, Decision))
    assert reasons["ok"] > 0 and "confidence" not in reasons and "ev_cost" not in reasons


def test_an_external_only_account_does_not_call_the_model(ledger, status):
    calls = []

    def predict(item, now_ms):
        calls.append(item)
        return predictor(1)(item, now_ms)

    runtime = make(
        ledger,
        status,
        accounts=(AccountSpec("buy-01", policy="external"),),
        strategies={"buy-01": Always(1)},
        predict=predict,
    )
    runtime.start(START)
    run(runtime, START, START + 40 * MINUTE_MS)
    assert calls == [] and entry_orders(runtime.slots["buy-01"])


def test_the_model_prediction_is_fetched_once_for_accounts_sharing_a_target(ledger, status):
    calls = []

    def predict(item, now_ms):
        calls.append(now_ms)
        return predictor(1)(item, now_ms)

    runtime = make(ledger, status, predict=predict)
    runtime.start(START)
    run(runtime, START, START + 40 * MINUTE_MS)
    single = []

    def predict_single(item, now_ms):
        single.append(now_ms)
        return predictor(1)(item, now_ms)

    alone = make(ledger, status, accounts=(AccountSpec("only-01"),), predict=predict_single)
    alone.start(START)
    run(alone, START, START + 40 * MINUTE_MS)
    assert len(calls) == len(single) > 0


def test_an_external_account_needs_a_strategy(ledger, status):
    with pytest.raises(ValueError, match="trend-01"):
        make(ledger, status, accounts=(MAIN, AccountSpec("trend-01", policy="external")))
    with pytest.raises(ValueError, match="nobody"):
        make(ledger, status, strategies={"nobody": Always()})
    with pytest.raises(ValueError, match="main"):
        make(ledger, status, accounts=(MAIN, AccountSpec("main")))


def test_a_broken_strategy_is_reported_and_enters_nothing(ledger, status):
    class Broken:
        name = "broken"

        def entry_direction(self, view):
            raise RuntimeError("壊れた戦略")

    class Wild(Always):
        def entry_direction(self, view):
            return 5

    runtime = make(
        ledger,
        status,
        accounts=(AccountSpec("a-01", policy="external"), AccountSpec("b-01", policy="external")),
        strategies={"a-01": Broken(), "b-01": Wild(5, "wild")},
    )
    runtime.start(START)
    run(runtime, START, START + 40 * MINUTE_MS)
    assert all(entry_orders(slot) == [] for slot in runtime.slots.values())
    _, snapshot = status.snapshot()
    assert "strategy_failed" in {item.code for item in snapshot.alerts}
    assert load(ledger, Prediction) == []


def test_an_account_can_use_only_some_versions(ledger, status):
    short, long = target(horizon=15), target(horizon=60)
    runtime = Runtime(
        ledger,
        status,
        config(),
        [short, long],
        providers(Market(), predictor(1)),
        accounts=[
            AccountSpec("main"),
            AccountSpec("long-01", versions=(long.version,)),
        ],
    )
    runtime.start(START)
    run(runtime, START, START + 3 * HOUR_MS)
    made = load(ledger, Prediction)
    assert {item.horizon_min for item in by_account(made, "main")} == {15, 60}
    assert {item.horizon_min for item in by_account(made, "long-01")} == {60}
    with pytest.raises(ValueError, match="nope"):
        Runtime(
            ledger,
            status,
            config(),
            [short],
            providers(Market()),
            accounts=[AccountSpec("x-01", versions=("nope",))],
        )


def test_each_account_has_its_own_risk_limits(ledger, status):
    tight = AccountSpec("tight-01", risk={"trade_risk_share": 0.00015})
    runtime = make(ledger, status, accounts=(MAIN, tight))
    runtime.start(START)
    run(runtime, START, START + 5 * MINUTE_MS)
    (wide,) = runtime.slots["main"].account.list_positions()
    (narrow,) = runtime.slots["tight-01"].account.list_positions()
    assert narrow.units < wide.units
    assert runtime.slots["tight-01"].risk.trade_risk_share == 0.00015
    assert runtime.slots["main"].risk.trade_risk_share != 0.00015


def test_omitting_accounts_is_one_main_account_like_before(ledger, status):
    runtime = Runtime(ledger, status, config(), [target()], providers(Market()))
    assert runtime.account_ids == ("main",)
    runtime.start(START)
    run(runtime, START, START + 20 * MINUTE_MS)
    assert {item.account_id for item in load(ledger, Decision)} == {"main"}
    assert runtime.slots["main"].account.get_balance().cash > 0
    _, snapshot = status.snapshot()
    assert [item.account_id for item in snapshot.accounts] == ["main"]
    assert snapshot.accounts[0].policy == "model"
