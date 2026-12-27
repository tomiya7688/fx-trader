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
    open_every_day,
    results,
    trade,
    winning_trades,
)

from fx_trader.ledger.journal import LedgerWriteError, load, save
from fx_trader.ledger.records import SCOPE_ALL, ModeChange, Order
from fx_trader.modes.manager import ModeError, ModeManager, closes_real
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.state import changes_for, make_reason, parse_reason
from fx_trader.storage import Store

OTHER = "EUR_JPY"
SYMBOLS = [SYMBOL, OTHER]
MODEL = change(at(D0, 1), "all", "evaluation", make_reason("model", ["v1|same"]))
PRACTICE = [
    change(at(D0, 2), "all", "practice", make_reason("approve")),
    change(at(D0, 2), SYMBOL, "practice", make_reason("approve")),
]


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "db" / "fx.sqlite3") as opened:
        yield opened


def make(store, *records, config=None, symbols=SYMBOLS):
    if records:
        save(store, list(records))
    return ModeManager.open(store, config or cfg(order_confirmed=True), symbols)


def data(trades=(), pairs=()):
    return ModeData(list(trades), list(pairs), open_every_day())


def kinds(changes):
    return [(item.scope, item.mode, parse_reason(item.reason)[0:2]) for item in changes]


def _claim_ok(symbol, version, period, today):
    # 確認期間を使えた、という台帳の応答の代わり
    return True


def day_end(day):
    # その取引日が終わる、次の日の7時
    return at(day + 1, 0)


# ---- 全体の停止ルール(価格が更新されるたび)


def test_real_loss_at_g1_boundary_stops_the_whole_and_records_it(store):
    manager = make(store, MODEL, *PRACTICE)
    assert manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, -9_999, "real")])) == []
    changes = manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, -100_000, "real")]))
    assert kinds(changes) == [("all", "evaluation", ("stop", ["G1", "G2"]))]
    assert manager.mode() == "evaluation" and manager.can_trade_real(SYMBOL) is False
    assert load(store, ModeChange)[-1] == changes[0]
    assert closes_real(changes) == ["all"]


def test_unrealized_loss_counts_toward_the_daily_total(store):
    manager = make(store, MODEL, *PRACTICE)
    real = data([trade(D0 + 1, -5_000, "real")])
    assert manager.on_tick(at(D0 + 1, 5), real, {"real": -4_999.0}) == []
    changes = manager.on_tick(at(D0 + 1, 5), real, {"real": -5_000.0})
    assert kinds(changes) == [("all", "evaluation", ("stop", ["G2"]))]


def test_a_big_real_profit_stops_g7_and_g8(store):
    manager = make(store, MODEL, *PRACTICE)
    assert manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, 30_000, "real")])) == []
    changes = manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, 500_001, "real")]))
    assert parse_reason(changes[0].reason)[1] == ["G7", "G8"]


def test_only_the_virtual_account_hitting_a_rule_leaves_real_trading_untouched(store):
    manager = make(store, MODEL, *PRACTICE)
    loss = data([trade(D0 + 1, -100_000, "virtual")])
    changes = manager.on_tick(at(D0 + 1, 5), loss)
    assert kinds(changes) == [("all", "practice", ("hit", ["G1", "G2"]))]
    assert manager.mode() == "practice" and manager.can_trade_real(SYMBOL) is True
    assert closes_real(changes) == []
    assert manager.state.global_hits == [(at(D0 + 1, 5), "G1"), (at(D0 + 1, 5), "G2")]
    # 同じ日の同じ該当は、1回だけ記録する
    assert manager.on_tick(at(D0 + 1, 6), loss) == []
    assert len(load(store, ModeChange)) == len(PRACTICE) + 2


def test_in_evaluation_a_virtual_hit_is_only_recorded_and_virtual_trading_continues(store):
    manager = make(store)
    changes = manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, -10_000, "virtual")]))
    assert kinds(changes) == [("all", "evaluation", ("hit", ["G2"]))]
    assert manager.mode() == "evaluation"
    assert manager.may_enter("virtual", SYMBOL) is True


def test_a_price_update_rule_uses_the_trading_day_of_the_clock(store):
    manager = make(store, MODEL, *PRACTICE)
    # 前の取引日の損失は、今日の損益に入らない
    old = data([trade(D0, -100_000, "real")])
    assert manager.on_tick(at(D0 + 1, 5), old) == []


# ---- 全体の停止ルール(取引日の終わり)


def test_g3_low_day_win_rate_stops_at_the_day_end(store):
    manager = make(store, MODEL, *PRACTICE)
    # 10取引日で勝ちが3日(日勝率のWilson上限が0.6未満)。3連敗だけでは止めない
    days = [trade(D0 + i, 1 if i < 3 else -1, "real") for i in range(10)]
    assert manager.on_day_end(day_end(D0 + 2), data(days[:3])) == []
    assert manager.on_day_end(day_end(D0 + 8), data(days[:9])) == []
    changes = manager.on_day_end(day_end(D0 + 9), data(days))
    assert kinds(changes) == [("all", "evaluation", ("stop", ["G3"]))]


def test_g4_g5_two_big_loss_days_stop(store):
    manager = make(store, MODEL, *PRACTICE)
    big = [trade(D0 + 1, -5_000, "real"), trade(D0 + 2, -5_000, "real")]
    changes = manager.on_day_end(day_end(D0 + 2), data(big))
    assert parse_reason(changes[0].reason)[1] == ["G5"]


def test_g6_low_accuracy_day_stops_when_practicing_and_is_recorded_when_evaluating(store):
    manager = make(store, MODEL, *PRACTICE)
    changes = manager.on_day_end(day_end(D0 + 1), data(pairs=results(D0 + 1, 4, 6)))
    assert kinds(changes) == [("all", "evaluation", ("stop", ["G6"]))]
    again = manager.on_day_end(day_end(D0 + 1), data(pairs=results(D0 + 1, 4, 6)))
    assert kinds(again) == [("all", "evaluation", ("hit", ["G6"]))]
    assert manager.on_day_end(day_end(D0 + 1), data(pairs=results(D0 + 1, 4, 6))) == []


def test_g6_with_nine_results_does_nothing(store):
    manager = make(store, MODEL, *PRACTICE)
    assert manager.on_day_end(day_end(D0 + 1), data(pairs=results(D0 + 1, 3, 6))) == []


# ---- 銘柄の停止ルール


def test_s1_stops_only_the_practicing_symbol(store):
    manager = make(store, MODEL, *PRACTICE)
    pairs = results(D0 + 1, 13, 17)
    changes = manager.on_result(at(D0 + 2, 1), data(pairs=pairs))
    assert kinds(changes) == [(SYMBOL, "evaluation", ("stop", ["S1"]))]
    assert manager.mode() == "practice" and manager.mode(SYMBOL) == "evaluation"
    assert closes_real(changes) == [SYMBOL]


def test_s1_boundary_and_other_symbols_results_are_separate(store):
    manager = make(store, MODEL, *PRACTICE)
    assert manager.on_result(at(D0 + 2, 1), data(pairs=results(D0 + 1, 14, 16))) == []
    elsewhere = results(D0 + 1, 13, 17, symbol=OTHER)
    # 評価の銘柄は記録だけ。実践の銘柄には影響しない
    changes = manager.on_result(at(D0 + 2, 1), data(pairs=elsewhere))
    assert kinds(changes) == [(OTHER, "evaluation", ("hit", ["S1"]))]
    assert manager.mode(SYMBOL) == "practice"


def test_s2_stops_a_symbol_whose_recent_trades_lose(store):
    manager = make(store, MODEL, *PRACTICE)
    trades = [trade(D0 + 1, v, seq=i) for i, v in enumerate([300, 299, -1000] + [0] * 27)]
    changes = manager.on_result(at(D0 + 2, 1), data(trades))
    assert kinds(changes) == [(SYMBOL, "evaluation", ("stop", ["S2"]))]


def test_s3_stops_at_the_day_end(store):
    manager = make(store, MODEL, *PRACTICE)
    changes = manager.on_day_end(day_end(D0 + 1), data(pairs=results(D0 + 1, 3, 7)))
    # 同じ結果で、全体のG6にも当てはまる。銘柄だけを見る
    assert (SYMBOL, "evaluation", ("stop", ["S3"])) in kinds(changes)
    assert manager.mode(SYMBOL) == "evaluation" and manager.mode(OTHER) == "evaluation"


def test_a_symbol_rule_in_evaluation_adds_a_reason_without_changing_the_mode(store):
    manager = make(store, MODEL, *PRACTICE, change(at(D0 + 1, 1), SYMBOL, "evaluation", "stop:S3"))
    changes = manager.on_result(at(D0 + 2, 1), data(pairs=results(D0 + 1, 13, 17)))
    assert kinds(changes) == [(SYMBOL, "evaluation", ("hit", ["S1"]))]
    assert manager.state.scope(SYMBOL).reasons == ("S3", "S1")


# ---- 緊急停止


def test_emergency_stops_real_trading_but_keeps_virtual_evaluation_running(store):
    manager = make(store, MODEL, *PRACTICE)
    changes = manager.emergency("price_gap", "価格が60秒届きません", at(D0 + 1, 5))
    assert kinds(changes) == [("all", "emergency", ("emergency", ["price_gap"]))]
    assert manager.can_trade_real(SYMBOL) is False
    assert manager.may_enter("real", SYMBOL) is False
    assert manager.may_enter("virtual", SYMBOL) is True
    # 同じ理由は重ねて記録しない
    assert manager.emergency("price_gap", "again", at(D0 + 1, 6)) == []
    assert closes_real(changes) == []


def test_emergency_can_start_from_evaluation_too(store):
    manager = make(store)
    manager.emergency("position_mismatch", "不一致", at(D0, 5))
    assert manager.mode() == "emergency"


def test_virtual_hits_continue_to_be_recorded_during_an_emergency(store):
    manager = make(store, MODEL, *PRACTICE)
    manager.emergency("price_gap", "x", at(D0 + 1, 1))
    changes = manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, -10_000, "virtual")]))
    assert kinds(changes) == [("all", "emergency", ("hit", ["G2"]))]


def test_sync_emergency_takes_the_trader_alerts(store):
    from types import SimpleNamespace

    from fx_trader.trading.records import Alert

    trader = SimpleNamespace(
        emergencies=[
            Alert(at(D0, 5), "critical", "position_mismatch", "建玉が違います"),
            Alert(at(D0, 5), "critical", "unknown_order", "不明の注文", SYMBOL),
        ]
    )
    manager = make(store, MODEL, *PRACTICE)
    changes = manager.sync_emergency(trader, at(D0 + 1, 1))
    assert [parse_reason(c.reason)[1] for c in changes] == [
        ["position_mismatch"],
        ["unknown_order"],
    ]
    assert manager.mode() == "emergency"
    assert manager.sync_emergency(trader, at(D0 + 1, 2)) == []


def test_user_stop_is_an_emergency_and_release_goes_to_evaluation_only(store):
    manager = make(store, MODEL, *PRACTICE)
    manager.user_stop(at(D0 + 1, 1))
    assert manager.mode() == "emergency"
    (release,) = manager.release_emergency(at(D0 + 1, 2))
    assert (release.mode, parse_reason(release.reason)[0]) == ("evaluation", "release")
    assert manager.mode() == "evaluation" and manager.can_trade_real(SYMBOL) is False
    with pytest.raises(ModeError):
        manager.release_emergency(at(D0 + 1, 3))


def test_price_gap_check_starts_an_emergency_but_not_during_maintenance(store):
    manager = make(store, MODEL, *PRACTICE)
    now = at(D0 + 1, 3)
    assert manager.check_price_gap(SYMBOL, "gmo_fx", now - 59_000, now, lambda ts: True) == []
    # bitFlyerのメンテナンス中は、緊急停止にしない(日本時間4時5分)
    maintenance = at(D0 + 1, 21 + 5 / 60)
    assert (
        manager.check_price_gap(
            SYMBOL, "bitflyer", maintenance - 300_000, maintenance, lambda t: True
        )
        == []
    )
    assert manager.mode() == "practice"
    changes = manager.check_price_gap(SYMBOL, "gmo_fx", now - 60_000, now, lambda ts: True)
    assert kinds(changes) == [("all", "emergency", ("emergency", ["price_gap"]))]


# ---- 昇格(承認)


def eligible_data(version="v1"):
    return long_data(version=version)


def test_candidates_list_eligible_symbols_but_nothing_is_approved_automatically(store):
    manager = make(store, MODEL)
    found = manager.candidates(ELIGIBLE_NOW, eligible_data())
    assert found[SYMBOL].eligible is True and found[OTHER].eligible is False
    assert manager.on_day_end(at(D0 + 1 + SPAN + HOLDOUT, 0), eligible_data()) == []
    assert manager.mode(SYMBOL) == "evaluation" and manager.may_enter("real", SYMBOL) is False


def test_permitting_a_symbol_records_approval_without_conditions_and_starts_no_real_trading(store):
    manager = make(store, MODEL)
    # 基準を満たさなくても、承認の記録は残る。モードは評価のまま
    (permitted,) = manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    assert (permitted.scope, permitted.mode) == (SYMBOL, "evaluation")
    assert manager.state.scope(SYMBOL).approved is True
    assert manager.mode(SYMBOL) == "evaluation"
    assert manager.can_trade_real(SYMBOL) is False and manager.may_enter("real", SYMBOL) is False
    with pytest.raises(ModeError):
        manager.permit_symbol("XXX_YYY", ELIGIBLE_NOW)


def test_permitting_the_whole_records_approval_and_keeps_evaluation(store):
    manager = make(store, MODEL)
    after = ELIGIBLE_NOW + 3_600_000
    (permitted,) = manager.permit_global(after)
    assert (permitted.scope, permitted.mode) == ("all", "evaluation")
    assert manager.state.scope("all").approved is True
    assert manager.can_trade_real(SYMBOL) is False and manager.can_trade_real(OTHER) is False


def test_a_practicing_symbol_cannot_be_approved_again_and_emergency_blocks_global_approval(store):
    manager = make(store, MODEL, *PRACTICE)
    with pytest.raises(ModeError):
        manager.permit_symbol(SYMBOL, ELIGIBLE_NOW)
    manager.emergency("price_gap", "x", at(D0 + 1, 1))
    with pytest.raises(ModeError):
        manager.permit_global(at(D0 + 1, 2))


# ---- 自動の再開


def test_global_resumes_after_an_excess_profit_stop_with_three_days_and_thirty_trades(store):
    stop = change(at(D0 + 1, 5), "all", "evaluation", make_reason("stop", ["G7"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    days = range(D0 + 2, D0 + 5)
    # 3取引日(D0+2からD0+4)と30件で、D0+5の7時に戻る
    assert manager.on_day_end(day_end(D0 + 3), data(winning_trades(days))) == []
    short = data(winning_trades(days, per_day=9))
    assert manager.on_day_end(day_end(D0 + 4), short) == []
    changes = manager.on_day_end(day_end(D0 + 4), data(winning_trades(days)))
    assert kinds(changes) == [("all", "practice", ("resume", ["auto"]))]
    assert manager.can_trade_real(SYMBOL) is True


def test_symbol_resumes_after_an_accuracy_stop_with_ten_days_and_one_hundred_trades(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    nine = data(winning_trades(range(D0 + 2, D0 + 11)))
    assert manager.on_day_end(day_end(D0 + 10), nine) == []
    ten = data(winning_trades(range(D0 + 2, D0 + 12)))
    changes = manager.on_day_end(day_end(D0 + 11), ten)
    assert kinds(changes) == [(SYMBOL, "practice", ("resume", ["auto"]))]


def test_a_pnl_stop_needs_twenty_days_and_one_hundred_trades_to_resume(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S2"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    assert manager.on_day_end(day_end(D0 + 11), data(winning_trades(range(D0 + 2, D0 + 12)))) == []
    changes = manager.on_day_end(day_end(D0 + 21), data(winning_trades(range(D0 + 2, D0 + 22))))
    assert kinds(changes) == [(SYMBOL, "practice", ("resume", ["auto"]))]


def test_a_reason_added_during_evaluation_makes_the_period_longer(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    added = change(at(D0 + 2, 5), SYMBOL, "evaluation", make_reason("hit", ["S2"]))
    manager = make(store, MODEL, *PRACTICE, stop, added)
    assert manager.on_day_end(day_end(D0 + 11), data(winning_trades(range(D0 + 2, D0 + 12)))) == []
    trades = data(winning_trades(range(D0 + 2, D0 + 22)))
    changes = manager.on_day_end(day_end(D0 + 21), trades)
    assert kinds(changes) == [(SYMBOL, "practice", ("resume", ["auto"]))]


def test_a_never_approved_symbol_is_never_resumed_automatically(store):
    manager = make(store, MODEL, *PRACTICE)
    changes = manager.on_day_end(day_end(D0 + 25), eligible_data())
    assert [c for c in changes if c.scope == OTHER] == []
    assert manager.mode(OTHER) == "evaluation"


def test_the_stop_day_and_earlier_results_do_not_count_toward_resuming(store):
    stop = change(at(D0 + 10, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    # 停止の前の取引ばかり。停止の翌日から数えると0日
    before = data(winning_trades(range(D0 + 1, D0 + 11)))
    assert manager.on_day_end(day_end(D0 + 13), before) == []


def test_a_new_model_version_discards_the_old_versions_results(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    trades = winning_trades(range(D0 + 2, D0 + 12), version="v1")
    manager.fix_model("v2", at(D0 + 2, 1), symbol=SYMBOL)
    assert manager.on_day_end(day_end(D0 + 11), data(trades)) == []
    fresh = winning_trades(range(D0 + 3, D0 + 13), version="v2")
    changes = manager.on_day_end(day_end(D0 + 12), data(fresh))
    assert kinds(changes) == [(SYMBOL, "practice", ("resume", ["auto"]))]


def test_the_period_does_not_resume_while_the_order_confirmation_is_missing(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    manager = make(store, MODEL, *PRACTICE, stop, config=cfg())
    assert manager.on_day_end(day_end(D0 + 11), data(winning_trades(range(D0 + 2, D0 + 12)))) == []


def test_after_an_emergency_the_whole_is_not_resumed_automatically(store):
    records = [
        change(at(D0 + 1, 1), "all", "emergency", make_reason("emergency", ["position_mismatch"])),
        change(at(D0 + 1, 2), "all", "evaluation", make_reason("release")),
    ]
    manager = make(store, MODEL, *PRACTICE, *records)
    trades = data(winning_trades(range(D0 + 2, D0 + 40)))
    assert manager.on_day_end(day_end(D0 + 39), trades) == []
    assert manager.mode() == "evaluation"
    # 利用者の承認の記録の後は、緊急停止の後でも、基準を満たせば自動で実践に戻す
    manager.permit_global(day_end(D0 + 39))
    manager.on_day_end(day_end(D0 + 40), trades)
    assert manager.mode() == "practice"


def test_after_a_data_emergency_the_virtual_results_in_it_are_not_used(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    records = [
        change(at(D0 + 3, 0), "all", "emergency", make_reason("emergency", ["price_gap"])),
        change(at(D0 + 4, 0), "all", "evaluation", make_reason("release")),
    ]
    manager = make(store, MODEL, *PRACTICE, stop, *records)
    trades = data(winning_trades(range(D0 + 2, D0 + 12)))
    # D0+3の10件が除かれて90件。100件に届かない
    assert manager.on_day_end(day_end(D0 + 11), trades) == []


def test_a_changed_method_model_is_not_resumed_automatically_until_the_user_approves(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    manager.fix_model("v2", at(D0 + 2, 1), method_changed=True)
    trades = long_data(D0 + 3, version="v2")
    end = day_end(D0 + 3 + SPAN + HOLDOUT)
    assert manager.on_day_end(end, trades) == []
    assert manager.state.blocked(SYMBOL) == ["model"]
    manager.permit_symbol(SYMBOL, end)
    changes = manager.on_day_end(end, trades, promotion=trades, claim=_claim_ok)
    assert kinds(changes) == [(SYMBOL, "practice", ("resume", ["auto"]))]


def test_a_retrained_same_method_model_resumes_automatically(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    assert manager.needs_retrain(SYMBOL) is True
    manager.fix_model("v2", at(D0 + 2, 1), method_changed=False)
    assert manager.needs_retrain(SYMBOL) is False
    trades = data(winning_trades(range(D0 + 3, D0 + 14), version="v2"))
    changes = manager.on_day_end(day_end(D0 + 13), trades)
    assert kinds(changes) == [(SYMBOL, "practice", ("resume", ["auto"]))]


def test_the_model_cannot_be_changed_while_the_symbol_trades_for_real(store):
    manager = make(store, MODEL, *PRACTICE)
    with pytest.raises(ModeError):
        manager.fix_model("v2", at(D0 + 1, 1), symbol=SYMBOL)
    with pytest.raises(ModeError):
        manager.fix_model("v2", at(D0 + 1, 1))
    manager.fix_model("v2", at(D0 + 1, 1), symbol=OTHER)
    assert manager.state.model_of(OTHER) == (at(D0 + 1, 1), "v2")


# ---- 見直しが必要な状態


def stops(first_day, second_day):
    return [
        change(at(first_day, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"])),
        change(at(first_day + 1, 5), SYMBOL, "practice", make_reason("resume", ["auto"])),
        change(at(second_day, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"])),
    ]


def test_two_stops_within_sixty_open_days_need_a_review_and_stop_auto_resume(store):
    manager = make(store, MODEL, *PRACTICE, *stops(D0 + 1, D0 + 61))
    changes = manager.on_day_end(day_end(D0 + 61), data())
    assert kinds(changes) == [(SYMBOL, "evaluation", ("review", ["repeat_stop"]))]
    assert manager.state.in_review(SYMBOL) is True
    # 条件を満たしても、自動では戻らない
    trades = long_data(D0 + 62)
    end = day_end(D0 + 62 + SPAN + HOLDOUT)
    assert manager.on_day_end(end, trades) == []
    # 利用者の承認で戻り、見直しの状態は外れる
    manager.permit_symbol(SYMBOL, end)
    manager.on_day_end(end, trades, promotion=trades, claim=_claim_ok)
    assert manager.state.in_review(SYMBOL) is False


def test_the_sixty_one_day_gap_is_not_a_repeat(store):
    manager = make(store, MODEL, *PRACTICE, *stops(D0 + 1, D0 + 62))
    assert manager.on_day_end(day_end(D0 + 62), data()) == []


def test_not_recovering_for_forty_open_days_needs_a_review(store):
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    assert manager.on_day_end(day_end(D0 + 40), data()) == []
    changes = manager.on_day_end(day_end(D0 + 41), data())
    assert kinds(changes) == [(SYMBOL, "evaluation", ("review", ["no_recovery"]))]
    assert manager.on_day_end(day_end(D0 + 42), data()) == []


def test_the_whole_is_reviewed_too(store):
    stop = change(at(D0 + 1, 5), "all", "evaluation", make_reason("stop", ["G1"]))
    manager = make(store, MODEL, *PRACTICE, stop)
    changes = manager.on_day_end(day_end(D0 + 41), data())
    assert ("all", "evaluation", ("review", ["no_recovery"])) in kinds(changes)


# ---- 再起動と保存


def test_state_is_restored_after_a_restart(store):
    manager = make(store, MODEL, *PRACTICE)
    manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, -100_000, "real")]))
    manager.on_result(at(D0 + 2, 1), data(pairs=results(D0 + 1, 13, 17)))
    reopened = ModeManager.open(store, cfg(order_confirmed=True), SYMBOLS)
    assert reopened.mode() == "evaluation" and reopened.mode(SYMBOL) == "evaluation"
    assert reopened.state.scope("all").reasons == ("G1", "G2")
    assert reopened.state.scope(SYMBOL).approved is True
    assert reopened.can_trade_real(SYMBOL) is False


def test_a_fresh_start_is_evaluation_and_a_restart_never_gives_practice_by_itself(store):
    manager = make(store)
    assert manager.mode() == "evaluation" and manager.mode(SYMBOL) == "evaluation"
    assert manager.may_enter("real", SYMBOL) is False
    again = ModeManager.open(store, cfg(), SYMBOLS)
    assert again.mode() == "evaluation"


def test_an_unreadable_record_starts_in_evaluation(store):
    save(store, [*PRACTICE, change(at(D0 + 1, 1), SYMBOL, "practice", "壊れた理由")])
    manager = ModeManager.open(store, cfg(), SYMBOLS)
    assert manager.mode() == "evaluation" and manager.mode(SYMBOL) == "evaluation"
    assert manager.may_enter("real", SYMBOL) is False


def test_an_unreadable_ledger_starts_in_evaluation(store, monkeypatch):
    save(store, list(PRACTICE))

    def broken(*args, **kwargs):
        raise ValueError("壊れています")

    monkeypatch.setattr("fx_trader.modes.manager.load", broken)
    manager = ModeManager.open(store, cfg(), SYMBOLS)
    assert manager.mode() == "evaluation" and manager.state.resets == 1
    assert manager.may_enter("real", SYMBOL) is False


def test_a_failed_save_leaves_the_state_unchanged(store, monkeypatch):
    manager = make(store, MODEL, *PRACTICE)

    def broken(*args, **kwargs):
        raise LedgerWriteError("保存できません")

    monkeypatch.setattr("fx_trader.modes.manager.save", broken)
    with pytest.raises(LedgerWriteError):
        manager.on_tick(at(D0 + 1, 5), data([trade(D0 + 1, -100_000, "real")]))
    assert manager.mode() == "practice"


def test_every_change_carries_a_time_and_a_reason(store):
    manager = make(store, MODEL, *PRACTICE)
    manager.emergency("price_gap", "価格が届きません", at(D0 + 1, 1))
    manager.release_emergency(at(D0 + 1, 2))
    for item in load(store, ModeChange):
        assert item.ts_ms > 0 and item.reason


# ---- 設定の変更


def test_a_config_change_while_practicing_starts_the_next_trading_day(store):
    manager = make(store, MODEL, *PRACTICE)
    now = at(D0 + 1, 5)
    manager.schedule_config(cfg(order_confirmed=True, g1_loss_yen=50_000.0), now)
    loss = data([trade(D0 + 1, -50_000, "real")])
    # 同じ取引日は、前の設定(G1は10万円)。G2だけが当てはまる
    assert parse_reason(manager.on_tick(now, loss)[0].reason)[1] == ["G2"]


def test_a_config_change_applies_at_once_when_nothing_is_practicing(store):
    manager = make(store)
    manager.schedule_config(cfg(g2_loss_share=0.5), at(D0 + 1, 5))
    assert manager.on_tick(at(D0 + 1, 6), data([trade(D0 + 1, -10_000, "virtual")])) == []


def test_pending_config_becomes_active_on_the_next_trading_day(store):
    manager = make(store, MODEL, *PRACTICE)
    manager.schedule_config(cfg(order_confirmed=True, g2_loss_share=0.5), at(D0 + 1, 5))
    loss = data([trade(D0 + 2, -10_000, "real")])
    assert manager.on_tick(at(D0 + 2, 1), loss) == []


def test_after_the_user_stops_it_does_not_come_back_without_approval(store):
    manager = make(store, MODEL, *PRACTICE)
    manager.user_stop(at(D0 + 1, 1))
    manager.release_emergency(at(D0 + 1, 2))
    trades = data(winning_trades(range(D0 + 2, D0 + 30)))
    assert manager.on_day_end(day_end(D0 + 29), trades) == []
    assert manager.mode() == "evaluation"
    assert manager.state.blocked(SCOPE_ALL) == ["emergency"]


def test_consecutive_rejected_real_orders_start_an_emergency(store):
    manager = make(store, MODEL, *PRACTICE)
    orders = [
        Order(f"o{i}", "real", SYMBOL, "fx", "buy", 1000.0, 1.0, "entry", "rejected", i, None, None)
        for i in range(3)
    ]
    assert manager.check_orders(orders[:2], at(D0 + 1, 1)) == []
    changes = manager.check_orders(orders, at(D0 + 1, 1))
    assert kinds(changes) == [("all", "emergency", ("emergency", ["order_failures"]))]


def test_each_account_restores_only_its_own_mode_changes(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as store:
        first = ModeManager.open(store, cfg(), [SYMBOL], "trend-01")
        second = ModeManager.open(store, cfg(), [SYMBOL], "random-01")
        main = ModeManager.open(store, cfg(), [SYMBOL])
        first.emergency("user_stop", "停止", at(D0, 2))
        assert first.mode() == "emergency"
        # 他の口座は、同じ保存先でも影響を受けない
        assert second.mode() == "evaluation" and main.mode() == "evaluation"
        rows = load(store, ModeChange)
        assert [item.account_id for item in rows] == ["trend-01"]
        assert changes_for(rows, "trend-01") == rows and changes_for(rows, "main") == []
        # 再起動で、口座ごとに復元できる
        assert ModeManager.open(store, cfg(), [SYMBOL], "trend-01").mode() == "emergency"
        assert ModeManager.open(store, cfg(), [SYMBOL], "random-01").mode() == "evaluation"
        assert ModeManager.open(store, cfg(), [SYMBOL]).mode() == "evaluation"
        second.emergency("price_gap", "価格", at(D0, 3))
        second.release_emergency(at(D0, 4))
        assert ModeManager.open(store, cfg(), [SYMBOL], "random-01").mode() == "evaluation"
        assert ModeManager.open(store, cfg(), [SYMBOL], "trend-01").mode() == "emergency"


def test_a_stopped_symbol_is_not_resumed_automatically_during_an_emergency(store):
    # 緊急停止の間は、評価の銘柄も自動で実践に戻さない(設計: 緊急停止の後は自動で戻らない)
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    emergency = change(
        at(D0 + 11, 0), "all", "emergency", make_reason("emergency", ["position_mismatch"])
    )
    manager = make(store, MODEL, *PRACTICE, stop, emergency)
    ten = data(winning_trades(range(D0 + 2, D0 + 12)))
    changes = manager.on_day_end(day_end(D0 + 11), ten)
    assert [item for item in changes if item.scope == SYMBOL] == []
    assert manager.state.mode(SYMBOL) == "evaluation"


def test_a_practicing_symbol_does_not_block_the_global_resume_after_an_old_emergency(store):
    # 銘柄は実践のまま。全体の緊急停止は解除して承認し直し、その後の全体の停止だけを戻す
    records = [
        change(at(D0 + 1, 1), "all", "emergency", make_reason("emergency", ["position_mismatch"])),
        change(at(D0 + 1, 2), "all", "evaluation", make_reason("release")),
        change(at(D0 + 2, 0), "all", "practice", make_reason("approve")),
        change(at(D0 + 3, 5), "all", "evaluation", make_reason("stop", ["G7"])),
    ]
    manager = make(store, MODEL, *PRACTICE, *records)
    assert manager.state.mode(SYMBOL) == "practice"
    days = range(D0 + 4, D0 + 7)
    # 全体の停止は3取引日と30件で満たす。古い緊急停止を銘柄の再開判定に持ち込まない
    changes = manager.on_day_end(day_end(D0 + 6), data(winning_trades(days)))
    assert kinds(changes) == [("all", "practice", ("resume", ["auto"]))]
    assert manager.mode() == "practice"
    assert manager.can_trade_real(SYMBOL) is True
