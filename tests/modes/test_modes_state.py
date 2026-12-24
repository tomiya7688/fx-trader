import pytest
from modes_data import D0, SYMBOL, at, change

from fx_trader.modes.state import (
    ModeState,
    ModeStateError,
    make_reason,
    parse_reason,
    restore,
)


def test_reason_round_trip_with_codes_and_note():
    text = make_reason("stop", ["G1", "G2"], "日の損失 100000円")
    assert text == "stop:G1+G2 日の損失 100000円"
    assert parse_reason(text) == ("stop", ["G1", "G2"], "日の損失 100000円")
    assert parse_reason("approve:") == ("approve", [], "")
    with pytest.raises(ModeStateError):
        parse_reason("nonsense")
    with pytest.raises(ModeStateError):
        parse_reason("jump:G1")


def test_everything_starts_in_evaluation_and_nothing_is_real():
    state = ModeState()
    assert state.mode("all") == "evaluation"
    assert state.mode(SYMBOL) == "evaluation"
    assert state.can_trade_real(SYMBOL) is False
    assert state.scope(SYMBOL).approved is False


def test_approve_then_stop_keeps_the_approval():
    state = restore(
        [
            change(at(D0), SYMBOL, "practice", make_reason("approve")),
            change(at(D0 + 1), "all", "practice", make_reason("approve")),
        ]
    )
    assert state.can_trade_real(SYMBOL) is True
    state.apply(change(at(D0 + 2), SYMBOL, "evaluation", make_reason("stop", ["S1"])))
    assert state.mode(SYMBOL) == "evaluation"
    scope = state.scope(SYMBOL)
    assert scope.approved is True and scope.reasons == ("S1",) and scope.since_ms == at(D0 + 2)
    assert scope.stops_ms == (at(D0 + 2),)
    assert state.can_trade_real(SYMBOL) is False


def test_real_trading_needs_both_global_and_symbol_to_be_practice():
    state = restore([change(at(D0), SYMBOL, "practice", make_reason("approve"))])
    assert state.can_trade_real(SYMBOL) is False
    state.apply(change(at(D0), "all", "practice", make_reason("approve")))
    assert state.can_trade_real(SYMBOL) is True
    assert state.can_trade_real("EUR_JPY") is False


def test_emergency_goes_to_evaluation_only_by_release_and_never_directly_to_practice():
    state = restore([change(at(D0), "all", "practice", make_reason("approve"))])
    state.apply(change(at(D0 + 1), "all", "emergency", make_reason("emergency", ["price_gap"])))
    assert state.mode("all") == "emergency"
    with pytest.raises(ModeStateError):
        state.apply(change(at(D0 + 2), "all", "practice", make_reason("approve")))
    with pytest.raises(ModeStateError):
        state.apply(change(at(D0 + 2), "all", "practice", make_reason("resume", ["auto"])))
    state.apply(change(at(D0 + 3), "all", "evaluation", make_reason("release")))
    assert state.mode("all") == "evaluation"
    assert "emergency" in state.blocked("all")


def test_a_symbol_cannot_enter_emergency():
    with pytest.raises(ModeStateError):
        ModeState().apply(change(at(D0), SYMBOL, "emergency", make_reason("emergency", ["x"])))


def test_stop_needs_practice_and_resume_needs_a_past_approval():
    with pytest.raises(ModeStateError):
        ModeState().apply(change(at(D0), SYMBOL, "evaluation", make_reason("stop", ["S1"])))
    with pytest.raises(ModeStateError):
        ModeState().apply(change(at(D0), SYMBOL, "practice", make_reason("resume", ["auto"])))


def test_emergency_intervals_record_data_causes():
    state = restore(
        [
            change(at(D0), "all", "emergency", make_reason("emergency", ["price_gap"])),
            change(at(D0 + 1), "all", "evaluation", make_reason("release")),
            change(at(D0 + 2), "all", "emergency", make_reason("emergency", ["position_mismatch"])),
        ]
    )
    first, second = state.emergencies
    assert (first.start_ms, first.end_ms, first.data_cause) == (at(D0), at(D0 + 1), True)
    assert (second.start_ms, second.end_ms, second.data_cause) == (at(D0 + 2), None, False)
    assert state.excluded(at(D0, 5)) is True
    assert state.excluded(at(D0 + 1, 5)) is False
    assert state.excluded(at(D0 + 3)) is False


def test_notes_must_match_the_current_mode():
    state = ModeState()
    state.apply(change(at(D0), SYMBOL, "evaluation", make_reason("hit", ["S1"])))
    with pytest.raises(ModeStateError):
        state.apply(change(at(D0), SYMBOL, "practice", make_reason("hit", ["S1"])))


def test_hits_in_evaluation_add_reasons_but_in_practice_do_not():
    state = restore(
        [
            change(at(D0), SYMBOL, "practice", make_reason("approve")),
            change(at(D0 + 1), SYMBOL, "practice", make_reason("hit", ["S2"])),
        ]
    )
    assert state.scope(SYMBOL).reasons == ()
    state.apply(change(at(D0 + 2), SYMBOL, "evaluation", make_reason("stop", ["S1"])))
    state.apply(change(at(D0 + 3), SYMBOL, "evaluation", make_reason("hit", ["S2"])))
    assert state.scope(SYMBOL).reasons == ("S1", "S2")


def test_global_hits_are_kept_with_their_time():
    state = restore([change(at(D0, 5), "all", "evaluation", make_reason("hit", ["G1", "G7"]))])
    assert state.global_hits == [(at(D0, 5), "G1"), (at(D0, 5), "G7")]


def test_model_fix_applies_to_a_symbol_or_to_all_and_changed_methods_block_auto_resume():
    state = restore(
        [
            change(at(D0), SYMBOL, "practice", make_reason("approve")),
            change(at(D0 + 1), SYMBOL, "evaluation", make_reason("stop", ["S1"])),
            change(at(D0 + 2), "all", "evaluation", make_reason("model", ["v2|same"])),
        ]
    )
    assert state.model_of(SYMBOL) == (at(D0 + 2), "v2")
    assert state.blocked(SYMBOL) == []
    state.apply(change(at(D0 + 3), "all", "evaluation", make_reason("model", ["v3|changed"])))
    assert state.model_of(SYMBOL) == (at(D0 + 3), "v3")
    assert state.blocked(SYMBOL) == ["model"]
    # 利用者の承認で、ブロックは外れる
    state.apply(change(at(D0 + 4), SYMBOL, "practice", make_reason("approve")))
    assert state.blocked(SYMBOL) == []


def test_review_blocks_until_the_user_approves_again():
    state = restore(
        [
            change(at(D0), SYMBOL, "practice", make_reason("approve")),
            change(at(D0 + 1), SYMBOL, "evaluation", make_reason("stop", ["S1"])),
            change(at(D0 + 2), SYMBOL, "evaluation", make_reason("review", ["repeat_stop"])),
        ]
    )
    assert state.blocked(SYMBOL) == ["review"]
    assert state.in_review(SYMBOL) is True
    state.apply(change(at(D0 + 3), SYMBOL, "practice", make_reason("approve")))
    assert state.in_review(SYMBOL) is False


def test_unreadable_history_resets_everything_to_evaluation():
    state = restore(
        [
            change(at(D0), "all", "practice", make_reason("approve")),
            change(at(D0), SYMBOL, "practice", make_reason("approve")),
            change(at(D0 + 1), SYMBOL, "practice", "壊れた理由"),
        ]
    )
    assert state.resets == 1
    assert state.mode("all") == "evaluation" and state.mode(SYMBOL) == "evaluation"
    assert state.can_trade_real(SYMBOL) is False
    assert state.scope(SYMBOL).approved is False


def test_an_impossible_sequence_also_resets():
    state = restore(
        [
            change(at(D0), "all", "emergency", make_reason("emergency", ["x"])),
            change(at(D0 + 1), "all", "practice", make_reason("approve")),
        ]
    )
    assert state.resets == 1
    # 状態を捨てても、緊急停止は消さない
    assert state.mode("all") == "emergency" and state.mode(SYMBOL) == "evaluation"


def test_changes_after_a_reset_still_apply():
    state = restore(
        [
            change(at(D0), SYMBOL, "practice", "壊れた理由"),
            change(at(D0 + 1), SYMBOL, "practice", make_reason("approve")),
        ]
    )
    assert state.resets == 1 and state.mode(SYMBOL) == "practice"


@pytest.mark.parametrize(
    "scope, mode, reason",
    [
        ("all", "practice", make_reason("hit", ["G1"])),
        ("all", "practice", make_reason("model", ["v2|same"])),
        ("all", "evaluation", make_reason("review", ["x"])),
        ("all", "evaluation", make_reason("stop", ["G1"])),
    ],
)
def test_a_stale_record_after_an_emergency_keeps_it_and_the_approvals(scope, mode, reason):
    # 画面の緊急停止の追記の後に、古い状態を見た取引の処理の記録が届く行き違い
    state = restore(
        [
            change(at(D0), "all", "practice", make_reason("approve")),
            change(at(D0), SYMBOL, "practice", make_reason("approve")),
            change(at(D0, 5), "all", "emergency", make_reason("emergency", ["user_stop"])),
            change(at(D0, 6), scope, mode, reason),
        ]
    )
    assert state.resets == 0 and state.mode("all") == "emergency"
    assert state.blocked("all")[0] == "emergency"
    assert state.scope(SYMBOL).approved is True


@pytest.mark.parametrize("reason", ["壊れた理由", make_reason("resume", ["auto"])])
def test_a_reset_never_clears_an_emergency(reason):
    state = restore(
        [
            change(at(D0), "all", "emergency", make_reason("emergency", ["price_gap"])),
            change(at(D0, 4), "all", "practice", reason),
        ]
    )
    assert state.resets == 1 and state.mode("all") == "emergency"
    assert state.blocked("all") == ["emergency"] and state.excluded(at(D0, 5))
    state.apply(change(at(D0, 6), "all", "evaluation", make_reason("release")))
    assert state.mode("all") == "evaluation"
