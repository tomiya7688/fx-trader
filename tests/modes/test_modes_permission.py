"""承認(permit)の記録と、取引してよいかの判定を分けるテスト。

承認だけでは can_trade_real、may_enter、live_gate のどれも真にならないことを固定する。
確認期間は、他の条件が全部揃った日末の判定でだけ使い、同じ版では1回だけ使うことを確かめる。
"""

from dataclasses import replace

import pytest
from modes_data import (
    D0,
    ELIGIBLE_NOW,
    HOLDOUT,
    SPAN,
    SYMBOL,
    at,
    cfg,
    change,
    long_data,
    trade,
)

from fx_trader.ledger.journal import save
from fx_trader.ledger.records import ACCOUNT_MAIN, SCOPE_ALL, ModeChange
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.state import make_reason
from fx_trader.runtime.live import _user_approved
from fx_trader.storage import Store
from fx_trader.trading.broker import LiveGate

OTHER = "EUR_JPY"
SYMBOLS = [SYMBOL, OTHER]
MODEL = change(at(D0, 1), "all", "evaluation", make_reason("model", ["v1|same"]))
# 旧の記録: 承認が実践へ直接変えていた時代の台帳
LEGACY = [
    change(at(D0, 2), "all", "practice", make_reason("approve")),
    change(at(D0, 2), SYMBOL, "practice", make_reason("approve")),
]
END = at(D0 + 2 + SPAN + HOLDOUT, 0)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "db" / "fx.sqlite3") as opened:
        yield opened


def make(store, *records):
    if records:
        save(store, list(records))
    return ModeManager.open(store, cfg(order_confirmed=True), SYMBOLS)


def recorder(answer=True):
    # 確認期間を使う関数の代わり。呼ばれた記録を残す
    calls = []

    def claim(symbol, version, period, today):
        calls.append((symbol, version, period, today))
        return answer

    return calls, claim


def no_trading(manager):
    # 承認だけでは、実の取引のどの門も開かない
    gate = manager.live_gate(LiveGate(enabled=True))
    return (
        manager.can_trade_real(SYMBOL) is False
        and manager.may_enter("real", SYMBOL) is False
        and gate.approved_symbols == frozenset()
    )


# ---- 承認だけでは取引できない


def test_a_permitted_symbol_and_whole_never_trade_for_real(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    manager.permit_global(ELIGIBLE_NOW + 1)
    assert manager.mode(SYMBOL) == "evaluation" and manager.mode(SCOPE_ALL) == "evaluation"
    assert no_trading(manager)


def test_a_permitted_symbol_stays_out_of_real_trading_when_criteria_are_not_met(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    # 取引がない: 基準を満たさない。承認は残り、取引はしない
    empty = replace(long_data(D0 + 1), trades=[])
    calls, claim = recorder()
    assert manager.on_day_end(END, empty, promotion=empty, claim=claim) == []
    assert calls == []
    assert manager.state.scope(SYMBOL).approved is True
    assert no_trading(manager)


def test_the_live_entry_gate_needs_the_permit_and_the_real_trading_check_both(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    manager.permit_global(ELIGIBLE_NOW + 1)
    # 承認の記録は利用者の承認として数える。取引の可否は別に判定し、承認だけでは真にならない
    assert _user_approved(store, SYMBOL) is True
    assert no_trading(manager)


def test_predictions_and_virtual_decisions_do_not_need_approval(store):
    manager = make(store, MODEL)
    # 承認をしていない銘柄でも、仮想の口座の建ては許される
    assert manager.may_enter("virtual", SYMBOL) is True
    assert manager.may_enter("real", SYMBOL) is False


def test_legacy_practice_records_still_read_as_approved_and_practicing(store):
    manager = make(store, MODEL, *LEGACY)
    assert manager.mode(SYMBOL) == "practice"
    state = manager.state.scope(SYMBOL)
    assert state.approved is True and state.permitted is False
    assert manager.can_trade_real(SYMBOL) is True


# ---- 基準を満たした時の自動の昇格と、確認期間の使用


def test_a_permitted_symbol_is_promoted_only_when_criteria_pass_and_holdout_is_spent_once(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    manager.permit_global(ELIGIBLE_NOW + 1)
    promo = long_data(D0 + 1)
    calls, claim = recorder()
    changes = manager.on_day_end(END, promo, promotion=promo, claim=claim)
    # 銘柄の基準を満たし、全体も実践の銘柄があれば実践になる
    assert [(item.scope, item.mode) for item in changes] == [
        (SYMBOL, "practice"),
        (SCOPE_ALL, "practice"),
    ]
    assert len(calls) == 1 and calls[0][0] == SYMBOL
    assert manager.can_trade_real(SYMBOL) is True
    assert _user_approved(store, SYMBOL) is True


def test_a_failed_holdout_is_spent_and_the_version_is_not_promoted_later(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    promo = long_data(D0 + 1)
    # 確認期間の結果を崩して不合格にする。使用は1回だけ行われる
    held = promo.holdouts[SYMBOL]
    losing = [trade(day, -100, seq=0) for day in range(held.first_day, held.last_day + 1)]
    bad = replace(promo, holdouts={SYMBOL: replace(held, trades=losing)})
    calls, claim = recorder()
    assert manager.on_day_end(END, bad, promotion=bad, claim=claim) == []
    assert len(calls) == 1
    # 次の日は、台帳から確認期間が消えた状態(使用済み)で判定する。再び使わず昇格しない
    spent = replace(promo, holdouts={})
    later = END + 24 * 3_600_000
    assert manager.on_day_end(later, spent, promotion=spent, claim=claim) == []
    assert len(calls) == 1
    assert manager.mode(SYMBOL) == "evaluation"


def test_the_holdout_is_not_spent_while_the_holdout_period_is_still_open(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, at(D0 + 1, 1))
    promo = long_data(D0 + 1)
    calls, claim = recorder()
    early = day_end_of(D0 + SPAN + HOLDOUT - 10)
    assert manager.on_day_end(early, promo, promotion=promo, claim=claim) == []
    assert calls == []


def test_the_holdout_is_not_spent_when_the_claim_is_refused(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    promo = long_data(D0 + 1)
    calls, claim = recorder(answer=False)
    assert manager.on_day_end(END, promo, promotion=promo, claim=claim) == []
    assert len(calls) == 1
    assert manager.mode(SYMBOL) == "evaluation"


def test_no_promotion_without_promotion_data_or_claim(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    promo = long_data(D0 + 1)
    assert manager.on_day_end(END, promo) == []
    assert manager.on_day_end(END, promo, promotion=promo) == []
    assert manager.mode(SYMBOL) == "evaluation" and no_trading(manager)


def test_an_active_emergency_blocks_the_promotion_until_it_is_released(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, at(D0 + 1, 1))
    manager.emergency("price_gap", "x", at(D0 + 2, 1))
    promo = long_data(D0 + 1)
    calls, claim = recorder()
    assert manager.on_day_end(END, promo, promotion=promo, claim=claim) == []
    assert calls == []
    assert manager.mode(SYMBOL) == "evaluation" and no_trading(manager)


def test_a_permit_survives_an_emergency_and_resumes_after_its_release(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, at(D0 + 1, 1))
    manager.emergency("price_gap", "x", at(D0 + 2, 1))
    promo = long_data(D0 + 1)
    calls, claim = recorder()
    assert manager.on_day_end(END, promo, promotion=promo, claim=claim) == []
    assert calls == [] and manager.state.scope(SYMBOL).approved is True
    manager.release_emergency(at(D0 + 3, 1))
    # 解除の後は、承認の記録が残っていれば、基準を満たした時に自動で実践になる
    changes = manager.on_day_end(END, promo, promotion=promo, claim=claim)
    assert [(item.scope, item.mode) for item in changes] == [(SYMBOL, "practice")]
    assert len(calls) == 1


def test_a_symbol_still_asks_the_real_gate_after_a_permit_and_a_promotion_is_separate(store):
    manager = make(store, MODEL)
    manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    manager.permit_global(ELIGIBLE_NOW + 1)
    assert manager.state.scope(SCOPE_ALL).permitted is True
    # 全体の承認だけでは、銘柄が実践でなければ全体も実践にならない
    promo = long_data(D0 + 1)
    assert manager.on_day_end(END, promo, promotion=promo, claim=None) == []
    assert manager.mode(SCOPE_ALL) == "evaluation"


def day_end_of(day):
    # その取引日が終わる、次の日の7時
    return at(day + 1, 0)


def test_the_permit_record_is_saved_as_a_mode_change_of_the_main_account(store):
    manager = make(store, MODEL)
    (item,) = manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    assert isinstance(item, ModeChange)
    assert item.account_id == ACCOUNT_MAIN
    assert item.mode == "evaluation" and item.reason.startswith("permit")
