import sqlite3
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
from runtime_data import (
    DAY_MS,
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

from fx_trader.ledger.journal import LedgerWriteError, load, save
from fx_trader.ledger.records import Decision, ModeChange, Outcome, Prediction, Trade
from fx_trader.ledger.records import Fill as LedgerFill
from fx_trader.ledger.records import Order as LedgerOrder
from fx_trader.models import MINUTE_MS
from fx_trader.modes.state import make_reason, restore
from fx_trader.runtime.runtime import Runtime, Target
from fx_trader.status.operations import submit_operation
from fx_trader.status.snapshot import AccountSnapshot, BalanceView, PositionView, Snapshot
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store


@pytest.fixture
def ledger(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


@pytest.fixture
def status(tmp_path):
    with StatusStore(tmp_path / "status.sqlite3") as opened:
        yield opened


def make(ledger, status, market=None, *, predict=None, targets=None, **modes):
    market = market or Market()
    return Runtime(
        ledger,
        status,
        config(**modes),
        targets or [target()],
        providers(market, predict),
    )


class Spy:
    """運用モードの呼び出しの回数を数える"""

    def __init__(self, manager):
        self.calls = Counter()
        for name in ("on_result", "on_tick", "on_day_end"):
            self._wrap(manager, name)

    def _wrap(self, manager, name):
        original = getattr(manager, name)

        def wrapper(*args, **kwargs):
            self.calls[name] += 1
            return original(*args, **kwargs)

        setattr(manager, name, wrapper)


def test_three_days_run_through_prediction_order_close_record_modes_and_screen(ledger, status):
    runtime = make(ledger, status)
    spy = Spy(runtime.manager)
    assert runtime.start(START) == []
    last = run(runtime, START, START + 3 * DAY_MS)

    predictions = load(ledger, Prediction)
    decisions = load(ledger, Decision)
    trades = load(ledger, Trade)
    outcomes = load(ledger, Outcome)
    # 予測は取引しなかったものも含めて、15分おきの全部が残る
    assert len(predictions) == 3 * 96 + 1
    assert len(decisions) == len(predictions)
    reasons = Counter(item.reason for item in decisions)
    assert reasons["ok"] > 100 and reasons["no_entry_time"] > 0
    assert all(item.account == "virtual" for item in decisions)
    # 建てた分は決済されて取引になり、上がる価格で全部が利益になる
    # 最後の時刻の注文は、まだ約定していない
    assert reasons["ok"] > 90 and reasons["ok"] - 1 <= len(trades) <= reasons["ok"]
    assert {item.exit_reason for item in trades} <= {"horizon", "close_all"}
    assert all(item.pnl > 0 and item.account == "virtual" for item in trades)
    assert all(item.prediction_key and item.expected_pnl > 0 for item in trades)
    assert len({item.trade_id for item in trades}) == len(trades)
    # 予測の結果は時間幅の後に確定する
    assert len(outcomes) >= len(predictions) - 2
    assert all(item.direction == 1 for item in outcomes)
    # 注文と約定が記録に残る
    states = Counter(item.state for item in load(ledger, LedgerOrder))
    assert states["filled"] >= 2 * len(trades) and states["unsent"] >= len(trades)
    assert len(load(ledger, LedgerFill)) >= 2 * len(trades)
    # 運用モードの判定が呼ばれている(7時の区切りは3回)
    assert spy.calls["on_result"] > 100 and spy.calls["on_tick"] > 100
    assert spy.calls["on_day_end"] == 3
    # 画面のスナップショットは直近の状態を持つ
    published, snapshot = status.snapshot()
    assert published == last
    assert snapshot.symbols[0].symbol == SYMBOL
    assert snapshot.symbols[0].price == pytest.approx(Market().mid(last), abs=1e-3)
    assert snapshot.virtual.balance.cash > 100_000.0
    assert snapshot.last_quote_ms == last and snapshot.real is None
    assert not runtime.trader.emergency
    # 日本時間3時30分の全決済で、取引日の終わりに建玉は残らない
    assert snapshot.virtual.positions == () or all(
        item.planned_exit_ms is not None for item in snapshot.virtual.positions
    )


def test_positions_never_stay_open_past_the_daily_close(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    # 日本時間3時30分(取引日の20.5時間後)の直後
    run(runtime, START, START + 21 * HOUR_MS)
    assert runtime.account.list_positions() == ()
    trades = load(ledger, Trade)
    assert trades and max(item.exit_ms for item in trades) < START + 21 * HOUR_MS


def test_losing_predictions_record_stop_trades_and_the_symbol_rule_hit(ledger, status):
    market = Market(slope=-0.01)
    runtime = make(ledger, status, market, s1_window=5, g6_min_count=1000)
    runtime.start(START)
    run(runtime, START, START + 6 * HOUR_MS)
    trades = load(ledger, Trade)
    assert trades and all(item.pnl < 0 for item in trades)
    assert {item.exit_reason for item in trades} == {"stop"}
    # 評価の間は、停止ルールの該当を記録するだけで、取引は止まらない
    changes = load(ledger, ModeChange)
    assert any(item.reason.startswith("hit:S1") and item.scope == SYMBOL for item in changes)
    assert restore(changes).mode(SYMBOL) == "evaluation" and restore(changes).resets == 0
    assert any(item.reason == "ok" for item in load(ledger, Decision))


def entry_orders(runtime):
    return [item for item in runtime.account.list_orders() if item.purpose == "entry"]


def request(status, ledger, kind, now_ms):
    result = submit_operation(ledger, status, kind, now_ms)
    assert result.accepted, result.code
    return result.request_id


def test_an_emergency_stop_request_closes_positions_and_stops_new_orders(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 3 * HOUR_MS + 5 * MINUTE_MS)
    assert runtime.account.list_positions()
    request_id = request(status, ledger, "emergency_stop", last)
    run(runtime, last + MINUTE_MS, last + 3 * MINUTE_MS)
    assert runtime.account.list_positions() == ()
    assert runtime.trader.emergency
    done = {item.id: item for item in status.requests()}[request_id]
    assert done.status == "done"
    trades_after = len(load(ledger, Trade))
    orders_after = len(entry_orders(runtime))
    run(runtime, last + 4 * MINUTE_MS, last + 3 * HOUR_MS)
    # 新規の注文は出ず、記録は「止まっている」ことを示す
    assert len(entry_orders(runtime)) == orders_after
    assert len(load(ledger, Trade)) == trades_after
    late = [item for item in load(ledger, Decision) if item.ts_ms > last + 3 * MINUTE_MS]
    assert late and {item.reason for item in late} <= {"stopped", "no_entry_time"}
    # 記録したモードは緊急停止で、状態を復元できる
    state = restore(load(ledger, ModeChange))
    assert state.mode("all") == "emergency" and state.resets == 0
    _, snapshot = status.snapshot()
    assert any(item.level == "critical" for item in snapshot.alerts)


def test_the_emergency_can_be_released_from_the_screen_and_orders_resume(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + MINUTE_MS)
    request(status, ledger, "emergency_stop", last)
    last = run(runtime, last + MINUTE_MS, last + 20 * MINUTE_MS)
    assert runtime.trader.emergency
    request(status, ledger, "release_emergency", last)
    last = run(runtime, last + MINUTE_MS, last + 90 * MINUTE_MS)
    assert not runtime.trader.emergency
    assert restore(load(ledger, ModeChange)).mode("all") == "evaluation"
    assert any(
        item.reason == "ok"
        for item in load(ledger, Decision)
        if item.ts_ms > START + 30 * MINUTE_MS
    )


def test_a_close_all_request_closes_positions_without_stopping_orders(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 5 * MINUTE_MS)
    assert runtime.account.list_positions()
    request(status, ledger, "close_all", last)
    last = run(runtime, last + MINUTE_MS, last + 2 * MINUTE_MS)
    trades = load(ledger, Trade)
    assert any(item.exit_reason == "user" for item in trades)
    assert not runtime.trader.emergency


def test_unknown_and_unsupported_requests_finish_as_failed(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    run(runtime, START, START + MINUTE_MS)
    status.add_request("export_review", {}, START + MINUTE_MS)
    status.add_request("approve", {"scope": SYMBOL}, START + MINUTE_MS)
    status.add_request("nonsense", {}, START + MINUTE_MS)
    run(runtime, START + 2 * MINUTE_MS, START + 2 * MINUTE_MS)
    results = {item.kind: item for item in status.requests()}
    assert {results[kind].status for kind in ("export_review", "nonsense")} == {"failed"}
    # 承認は基準を見ずに記録する。実践にはしない(結果の文にその旨を書く)
    assert results["approve"].status == "done"
    assert "承認を記録" in results["approve"].result


def test_stopping_evaluation_blocks_new_entries(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 20 * MINUTE_MS)
    request(status, ledger, "evaluation_stop", last)
    last = run(runtime, last + MINUTE_MS, last + 3 * HOUR_MS)
    assert runtime.account.list_positions() == ()
    _, snapshot = status.snapshot()
    assert snapshot.evaluation_running is False
    later = [item for item in load(ledger, Decision) if item.ts_ms > START + 30 * MINUTE_MS]
    assert {item.reason for item in later} <= {"stopped", "no_entry_time"}
    request(status, ledger, "evaluation_start", last)
    run(runtime, last + MINUTE_MS, last + 2 * HOUR_MS)
    assert status.snapshot()[1].evaluation_running is True


def test_a_failed_prediction_record_stops_new_orders(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 20 * MINUTE_MS)
    orders = len(entry_orders(runtime))

    def broken(rows):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(ledger, "append_ledger", broken)
    run(runtime, last + MINUTE_MS, last + 2 * HOUR_MS)
    assert len(entry_orders(runtime)) == orders
    assert "ledger_failed" in {item.code for item in runtime.trader.emergencies}
    _, snapshot = status.snapshot()
    assert "ledger_failed" in {item.code for item in snapshot.alerts}


def test_ledger_recovery_does_not_resume_orders_by_itself(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 20 * MINUTE_MS)
    original = ledger.append_ledger

    def broken(rows):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(ledger, "append_ledger", broken)
    last = run(runtime, last + MINUTE_MS, last + 40 * MINUTE_MS)
    monkeypatch.setattr(ledger, "append_ledger", original)
    orders = len(entry_orders(runtime))
    run(runtime, last + MINUTE_MS, last + 2 * HOUR_MS)
    assert len(entry_orders(runtime)) == orders
    # 記録が戻ると、緊急停止がモードの記録に追記される
    assert restore(load(ledger, ModeChange)).mode("all") == "emergency"


def test_a_failed_order_record_sends_no_order(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    original = ledger.append_ledger

    def no_orders(rows):
        if any(kind == "order" for kind, _, _ in rows):
            raise sqlite3.OperationalError("disk full")
        return original(rows)

    monkeypatch.setattr(ledger, "append_ledger", no_orders)
    run(runtime, START, START + 3 * HOUR_MS)
    assert entry_orders(runtime) == []
    assert "journal_failed" in {item.code for item in runtime.trader.emergencies}


def test_startup_with_an_unrecorded_position_is_an_emergency(ledger, status):
    view = PositionView("gmo_fx-p1", SYMBOL, 1, 100.0, 0.0, 149.0, None, 100.0)
    balance = BalanceView(100_000.0, 100_000.0, 0.0, 100_000.0)
    status.publish(Snapshot(virtual=AccountSnapshot(balance, (view,))), START - 5 * MINUTE_MS)
    runtime = make(ledger, status)
    problems = runtime.start(START)
    assert problems and "gmo_fx-p1" in problems[0]
    assert runtime.trader.emergency
    run(runtime, START, START + 3 * HOUR_MS)
    assert entry_orders(runtime) == []
    assert restore(load(ledger, ModeChange)).mode("all") == "emergency"


def test_startup_with_a_recorded_emergency_keeps_orders_stopped(ledger, status):
    first = make(ledger, status)
    first.start(START)
    request(status, ledger, "emergency_stop", START)
    first.tick(START + MINUTE_MS)
    again = make(ledger, status)
    assert again.start(START + 2 * MINUTE_MS) == []
    assert again.trader.emergency
    run(again, START + 2 * MINUTE_MS, START + 2 * HOUR_MS)
    assert entry_orders(again) == []


def test_startup_after_a_clean_run_does_not_repeat_recorded_predictions(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 2 * HOUR_MS)
    before = len(load(ledger, Decision))
    again = make(ledger, status)
    again.start(last + MINUTE_MS)
    again.tick(last + MINUTE_MS)
    assert len(load(ledger, Decision)) == before


def test_price_gap_in_open_hours_is_recorded_as_an_emergency_mode(ledger, status):
    market = Market()
    runtime = make(ledger, status, market)
    runtime.start(START)
    last = run(runtime, START, START + 10 * MINUTE_MS)
    market.fail = True
    run(runtime, last + MINUTE_MS, last + 5 * MINUTE_MS)
    state = restore(load(ledger, ModeChange))
    assert state.mode("all") == "emergency" and state.emergencies[-1].data_cause
    _, snapshot = status.snapshot()
    assert "quote_fetch_failed" in {item.code for item in snapshot.alerts}


def test_a_failing_prediction_provider_is_reported_and_the_run_continues(ledger, status):
    def broken(item, now_ms):
        raise ValueError("版が合いません")

    runtime = make(ledger, status, predict=broken)
    runtime.start(START)
    run(runtime, START, START + 30 * MINUTE_MS)
    _, snapshot = status.snapshot()
    assert "predict_failed" in {item.code for item in snapshot.alerts}
    assert load(ledger, Prediction) == []


def test_two_horizons_of_one_symbol_with_opposite_directions_do_not_enter(ledger, status):
    short, long = target(horizon=15, step=15), target(horizon=60, step=15)
    up, down = predictor(1), predictor(-1)

    def predict(item, now_ms):
        return up(item, now_ms) if item.horizon_min == 15 else down(item, now_ms)

    runtime = make(ledger, status, predict=predict, targets=[short, long])
    runtime.start(START)
    run(runtime, START, START + 2 * HOUR_MS)
    reasons = Counter(item.reason for item in load(ledger, Decision))
    # 同じ銘柄で向きが反対の予測は、どちらも建てない
    assert reasons["opposite_horizon"] > 0 and reasons["ok"] == 0


def test_shutdown_closes_open_positions_before_stopping(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    last = run(runtime, START, START + 5 * MINUTE_MS)
    assert runtime.account.list_positions()
    runtime.request_stop(last)
    assert runtime.stopping and not runtime.finished
    run(runtime, last + MINUTE_MS, last + 3 * MINUTE_MS)
    assert runtime.finished and runtime.account.list_positions() == ()
    trades = load(ledger, Trade)
    assert trades[-1].exit_reason == "shutdown"
    # 止める間は、新しい注文を出さない
    assert not any(item.entered for item in load(ledger, Decision) if item.ts_ms > last)


def test_the_published_snapshot_has_the_position_stop_and_exit_time(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    run(runtime, START, START + 5 * MINUTE_MS)
    _, snapshot = status.snapshot()
    (view,) = snapshot.virtual.positions
    assert view.symbol == SYMBOL and view.side == 1 and view.units > 0
    assert view.stop_price is not None and view.stop_price < Market().mid(START + 5 * MINUTE_MS)
    assert view.planned_exit_ms is not None and view.loss_at_stop > 0
    assert view.unrealized_pnl > 0


def test_the_prediction_weight_scales_the_order_size(tmp_path):
    sizes = {}
    for weight in (1.0, 0.5, 0.0):
        with (
            Store(tmp_path / f"fx{weight}.sqlite3") as other,
            StatusStore(tmp_path / f"status{weight}.sqlite3") as other_status,
        ):
            runtime = make(other, other_status, predict=predictor(1, 0.15, 0.7, weight))
            runtime.start(START)
            run(runtime, START, START + 5 * MINUTE_MS)
            positions = runtime.account.list_positions()
            sizes[weight] = sum(position.units for position in positions)
    # 損失の上限で決めた数量に重みを掛けて切り下げる。重み0は建てない
    assert sizes[1.0] > 0 and sizes[0.0] == 0
    assert sizes[0.5] == pytest.approx(sizes[1.0] * 0.5, abs=sizes[1.0] * 0.05)


def test_a_spot_crypto_sell_is_not_entered(ledger, status):
    item = Target("BTC", "gmo_crypto", "v-btc", 15, 15)
    runtime = Runtime(
        ledger, status, config(), [item], providers(Market(slope=-0.01), predictor(-1, 0.5))
    )
    runtime.start(START)
    run(runtime, START, START + 3 * HOUR_MS)
    reasons = Counter(entry.reason for entry in load(ledger, Decision))
    assert reasons["spot_sell"] > 0 and reasons["ok"] == 0


def test_start_fixes_the_adopted_version_once_per_symbol(ledger, status):
    short, long = target(horizon=15), target(horizon=60)
    first = make(ledger, status, targets=[short, long])
    first.start(START)
    fixed = [item for item in load(ledger, ModeChange) if item.reason.startswith("model:")]
    # 同じ銘柄に版が2つあっても、固定は最初の版だけ
    assert [(item.scope, item.reason.split(" ")[0]) for item in fixed] == [
        (SYMBOL, f"model:{short.version}|same")
    ]
    assert first.manager.state.model_of(SYMBOL)[1] == short.version
    # 再起動では、同じ版を固定し直さない
    make(ledger, status, targets=[short, long]).start(START + MINUTE_MS)
    assert len([i for i in load(ledger, ModeChange) if i.reason.startswith("model:")]) == 1
    # 版を変えて起動すれば、固定し直す
    make(ledger, status, targets=[long]).start(START + 2 * MINUTE_MS)
    again = [item for item in load(ledger, ModeChange) if item.reason.startswith("model:")]
    assert len(again) == 2 and restore(again).model_of(SYMBOL)[1] == long.version


# {
#   "責務": {"テスト": "取消要求は実の注文を止め、業者がない間は取消を完了にしないことを確かめる"},
#   "引数": {"ledger": "記録(フィクスチャ)", "status": "状態の保存(フィクスチャ)"},
#   "戻り値": []
# }
def test_revocation_request_stops_real_orders_and_waits_for_a_connection(ledger, status):
    runtime = make(ledger, status)
    runtime.start(START)
    run(runtime, START, START + MINUTE_MS)
    at = START + MINUTE_MS
    save(
        ledger,
        [ModeChange(at, scope, "practice", make_reason("approve")) for scope in ("all", SYMBOL)],
    )
    status.add_request("revoke_approval", {"scope": SYMBOL, "close_now": "1"}, at)
    run(runtime, at + MINUTE_MS, at + MINUTE_MS)
    result = status.requests()[0]
    # 業者に接続できない間は決済を始められないので、取消は進めず取消中のままにする(取消済みにしない)
    assert result.status == "done" and "承認の取消中" in result.result
    assert "取消済み" not in result.result
    # 接続がない時は建玉の有無を確かめられないので、「ない」とは書かず業者の画面で確認を案内する
    assert "実の建玉を確認も決済もできません" in result.result
    assert "業者の画面で確認" in result.result
    assert "実の建玉はありません" not in result.result
    state = restore(load(ledger, ModeChange))
    # 取消中は承認の記録が残り、実の新規注文は止まっている(取消済みではないので評価へ戻さない)
    assert state.scope(SYMBOL).revoke == "requested" and state.mode(SYMBOL) == "practice"
    assert runtime.manager.can_trade_real(SYMBOL) is False


def test_an_unwritable_revocation_stops_the_real_trader(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    save(
        ledger,
        [ModeChange(START, scope, "practice", make_reason("approve")) for scope in ("all", SYMBOL)],
    )
    runtime.tick(START + MINUTE_MS)
    stopped = []
    runtime.real_trader = SimpleNamespace(emergency_stop=lambda *args: stopped.append(args[0]))

    def broken(*args):
        raise LedgerWriteError("disk")

    monkeypatch.setattr("fx_trader.modes.manager.save", broken)
    status.add_request("revoke_approval", {"scope": SYMBOL}, START + 2 * MINUTE_MS)
    runtime.tick(START + 2 * MINUTE_MS)
    assert "ledger_failed" in stopped
    assert runtime.manager.can_trade_real(SYMBOL) is False


def test_unreadable_mode_records_stop_real_orders(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    save(
        ledger,
        [ModeChange(START, scope, "practice", make_reason("approve")) for scope in ("all", SYMBOL)],
    )
    runtime.tick(START + MINUTE_MS)
    assert runtime.manager.can_trade_real(SYMBOL) is True

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("broken")

    monkeypatch.setattr("fx_trader.runtime.runtime.load", broken)
    runtime._reload_modes()
    assert runtime.manager.can_trade_real(SYMBOL) is False


def test_approval_of_a_revoking_symbol_does_not_use_the_holdout(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    save(
        ledger,
        [
            ModeChange(START, SYMBOL, "practice", make_reason("approve")),
            ModeChange(START, SYMBOL, "evaluation", make_reason("stop", ["G1"])),
            ModeChange(START, SYMBOL, "evaluation", make_reason("revoke", ["request"])),
        ],
    )
    runtime._reload_modes()
    claimed = []
    holdout = SimpleNamespace(ledger_id="id", period="p")
    data = SimpleNamespace(holdouts={SYMBOL: holdout})
    monkeypatch.setattr(runtime, "_promotion_data", lambda slot: data)
    runtime.promotion = SimpleNamespace(claim_holdout=lambda *args: claimed.append(args))
    ok, message = runtime._approve(runtime._main, SYMBOL, START + MINUTE_MS)
    assert not ok and "取り消し中" in message
    assert claimed == []


def test_one_approval_request_writes_one_mode_change(ledger, status, monkeypatch):
    runtime = make(ledger, status)
    runtime.start(START)
    status.add_request("approve", {"scope": SYMBOL}, START)
    for minute in (1, 2, 3):
        runtime.tick(START + minute * MINUTE_MS // 4)
    # 承認は記録が1件だけで、実践の記録は書かない(実践は基準を満たした日末の自動の判定)
    permits = [
        change
        for change in load(ledger, ModeChange)
        if change.scope == SYMBOL and change.reason.startswith("permit")
    ]
    assert len(permits) == 1
    assert not [
        change
        for change in load(ledger, ModeChange)
        if change.scope == SYMBOL and change.mode == "practice"
    ]
    assert [item.status for item in status.requests()] == ["done"]


def lagged(lag_ms: int):
    """判断時刻より lag_ms 古い時刻の予測を返す部品を作る(鮮度の検査の試験用)"""
    base = predictor()

    def predict(item, now_ms):
        return replace(base(item, now_ms), ts_ms=now_ms - lag_ms)

    return predict


def test_a_prediction_older_than_the_two_minute_limit_is_never_entered(ledger, status):
    runtime = make(ledger, status, predict=lagged(3 * MINUTE_MS))
    assert runtime.start(START) == []
    run(runtime, START, START + HOUR_MS)
    reasons = {item.reason for item in load(ledger, Decision)}
    assert "stale_prediction" in reasons
    assert "ok" not in reasons
    assert not load(ledger, Trade)


def test_a_direction_is_kept_until_the_label_end_of_its_prediction_time(ledger, status):
    # 保持期限は判断時刻ではなく、予想の時刻＋時間幅で決まる(予想の時刻が1分前の時に差が出る)
    runtime = make(ledger, status, predict=lagged(MINUTE_MS))
    assert runtime.start(START) == []
    run(runtime, START, START + 2 * MINUTE_MS)
    ends = {item.ts_ms + item.horizon_min * MINUTE_MS for item in load(ledger, Prediction)}
    untils = {until for slot in runtime.slots.values() for until, _ in slot.directions.values()}
    assert untils
    assert untils <= ends
