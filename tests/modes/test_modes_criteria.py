# {
#   "責務": {"test_modes_criteria": "基準C1〜C10の関数と昇格の判定を合成データで確かめる"},
#   "補足": ["実際の価格は読まない。値はすべて手で計算できる合成データ"]
# }
from dataclasses import replace

from modes_data import (
    D0,
    ELIGIBLE_NOW,
    SPAN,
    SYMBOL,
    at,
    cfg,
    change,
    long_data,
    trade,
)

from fx_trader.ledger import records as led
from fx_trader.modes import criteria as c
from fx_trader.modes.promotion import STRICT_CHECKS, Holdout, evaluate_candidate
from fx_trader.modes.state import make_reason, restore

MODEL = change(at(D0, 1), "all", "evaluation", make_reason("model", ["v1|same"]))
REQUIREMENT = (20, 200)
BUDGET = 100_000.0


# {
#   "責務": {"test_version_id_is_the_same_for_the_same_design": "版IDは内容だけで決まる"},
#   "戻り値": []
# }
def test_version_id_is_the_same_for_the_same_design():
    first = c.version_id({"a": 1, "b": [2, 3]})
    assert first == c.version_id({"b": [2, 3], "a": 1})
    assert len(first) == 16 and first != c.version_id({"a": 2, "b": [2, 3]})


def test_year_of_follows_the_japanese_calendar_of_the_trading_day():
    # D0は2026-11-30。D0+31が12月31日、D0+32が1月1日
    assert c.year_of(D0 + 31) == 2026 and c.year_of(D0 + 32) == 2027


def test_c1_needs_a_positive_newey_west_lower_bound():
    status, lower = c.c1_status([10, 12, 8, 11] * 50, 1.96)
    assert status == "pass" and lower > 0
    assert c.c1_status([0.0] * 200, 1.96)[0] == "fail"
    assert c.c1_status([-5.0, 1.0] * 100, 1.96)[0] == "fail"
    assert c.c1_status([5.0], 1.96) == ("missing", None)


def test_c2_needs_the_span_in_calendar_days():
    assert c.c2_status(D0 + 1, D0 + 365, 365) == "pass"
    assert c.c2_status(D0 + 1, D0 + 364, 365) == "fail"
    assert c.c2_status(None, D0 + 400, 365) == "missing"


def test_c3_needs_a_positive_majority_of_years_and_no_single_dominant_year():
    days = list(range(D0 + 1, D0 + SPAN + 1))
    daily = {day: 10.0 for day in days}
    assert c.c3_status(days, daily, days[0], days[-1])[0] == "pass"
    # 1年だけでは、その年が合計の全部になるので不合格
    one_year = list(range(D0 + 1, D0 + 101))
    assert (
        c.c3_status(one_year, {d: 10.0 for d in one_year}, one_year[0], one_year[-1])[0] == "fail"
    )
    # 後半が負なら不合格
    half = {day: (10.0 if day < days[len(days) // 2] else -1.0) for day in days}
    assert c.c3_status(days, half, days[0], days[-1])[0] == "fail"
    assert c.c3_status([], {}, D0, D0) == ("missing", {})


def test_c4_drawdown_must_be_within_ten_percent_of_the_budget():
    assert c.c4_status([10_000.0, -10_000.0], BUDGET, 0.10) == ("pass", 10_000.0)
    assert c.c4_status([10_000.0, -10_001.0], BUDGET, 0.10)[0] == "fail"
    assert c.c4_status([], BUDGET, 0.10) == ("missing", None)


def test_c5_is_the_share_of_paths_that_reach_zero_and_is_reproducible():
    assert c.c5_status([100.0] * 30, BUDGET, 0.01, 5, 1000, 0)[0] == "pass"
    assert c.c5_status([-20_000.0] * 10, BUDGET, 0.01, 5, 1000, 0) == ("fail", 1.0)
    first = c.c5_status([1.0, -3.0, 2.0] * 20, BUDGET, 0.01, 5, 1000, 7)
    assert first == c.c5_status([1.0, -3.0, 2.0] * 20, BUDGET, 0.01, 5, 1000, 7)
    assert c.c5_status([], BUDGET, 0.01, 5, 1000, 0) == ("missing", None)


def test_c6_is_missing_without_the_trial_registry_and_passes_only_a_strong_sharpe():
    varied = [100.0 + (i % 3) for i in range(300)]
    assert c.c6_status(varied, None, 0.01, 0.05) == ("missing", None)
    assert c.c6_status(varied, 10, None, 0.05) == ("missing", None)
    assert c.c6_status([5.0] * 300, 10, 0.01, 0.05)[0] == "missing"  # 分散0は計算できない
    assert c.c6_status(varied, 10, 0.01, 0.05)[0] == "pass"
    noisy = [(-1.0) ** i * (i % 5) for i in range(300)]
    assert c.c6_status(noisy, 10, 0.01, 0.05)[0] == "fail"


def test_c7_needs_two_accounts_and_both_must_pass():
    assert c.c7_status({}) == "missing"
    assert c.c7_status({"main": True}) == "missing"
    assert c.c7_status({"main": True, "paper": False}) == "fail"
    assert c.c7_status({"main": True, "paper": True}) == "pass"


def test_c8_compares_cost_with_the_gross_pnl_before_cost():
    # 費用の前の損益は、費用の後の損益に費用を足したもの。(90+10)+(90+10)=200、費用20、率0.1
    assert c.c8_status([10.0, 10.0], [90.0, 90.0], 0.5) == ("pass", 0.1)
    # 費用100、費用の前の損益100、率1
    assert c.c8_status([100.0], [0.0], 0.5) == ("fail", 1.0)
    # 分母が0以下なら不合格
    assert c.c8_status([1.0], [-1.0], 0.5) == ("fail", None)
    assert c.c8_status([], [], 0.5) == ("missing", None)


def test_c10_must_not_lower_the_win_rate_or_the_profit_of_the_whole():
    calendar = set(range(1, 11))
    winning = {day: 100.0 for day in calendar}
    losing = {day: -100.0 for day in calendar}
    # 実践中がない時の足す前は現金(0円)。利益が正なら通る
    assert c.c10_status((calendar, winning), [])[0] == "pass"
    assert c.c10_status((calendar, losing), [])[0] == "fail"
    # 勝つ銘柄に、負ける候補を足すと、勝った日の割合が下がる
    assert c.c10_status((calendar, losing), [(calendar, winning)])[0] == "fail"
    assert c.c10_status((set(), {}), [(calendar, winning)])[0] == "missing"


def test_strict_is_off_for_resume_and_adds_no_criteria():
    data = long_data()
    found = evaluate_candidate(
        cfg(order_confirmed=True), restore([MODEL]), SYMBOL, ELIGIBLE_NOW, data, REQUIREMENT, None
    )
    assert found.criteria == {}
    assert not set(found.checks) & set(STRICT_CHECKS)
    assert "c9_holdout" not in found.checks


def test_strict_reports_each_missing_criterion_and_does_not_make_it_eligible():
    base = long_data()
    no_registry = replace(base, trials=None, var_sr=None, holdouts={})
    found = evaluate_candidate(
        cfg(order_confirmed=True),
        restore([MODEL]),
        SYMBOL,
        ELIGIBLE_NOW,
        no_registry,
        REQUIREMENT,
        None,
        strict=True,
    )
    assert found.eligible is False
    assert found.criteria["c6_multiple"] == "missing"
    assert found.criteria["c9_holdout"] == "missing"
    assert found.criteria["c1_hac"] == "pass" and found.criteria["c4_drawdown"] == "pass"
    assert found.checks["c9_holdout"] is False


def test_strict_passes_when_every_criterion_is_met():
    found = evaluate_candidate(
        cfg(order_confirmed=True),
        restore([MODEL]),
        SYMBOL,
        ELIGIBLE_NOW,
        long_data(),
        REQUIREMENT,
        None,
        strict=True,
    )
    assert found.eligible is True, found.criteria
    assert set(found.criteria.values()) == {"pass"}


def test_a_holdout_from_another_version_fails_c9():
    base = long_data()
    other = replace(
        base,
        holdouts={
            SYMBOL: Holdout(
                "v0", base.holdouts[SYMBOL].first_day, base.holdouts[SYMBOL].last_day, []
            )
        },
    )
    found = evaluate_candidate(
        cfg(order_confirmed=True),
        restore([MODEL]),
        SYMBOL,
        ELIGIBLE_NOW,
        other,
        REQUIREMENT,
        None,
        strict=True,
    )
    assert found.criteria["c9_holdout"] == "fail"


def test_the_evaluation_window_ends_before_the_holdout_starts():
    base = long_data()
    found = evaluate_candidate(
        cfg(order_confirmed=True),
        restore([MODEL]),
        SYMBOL,
        ELIGIBLE_NOW,
        base,
        REQUIREMENT,
        None,
        strict=True,
    )
    assert found.end_day == base.holdouts[SYMBOL].first_day - 1
    assert found.trades == SPAN


def test_the_promotion_settings_are_checked_when_the_config_is_made():
    import pytest

    from fx_trader.config import ConfigError

    assert cfg().promote_max_drawdown_share == 0.10 and cfg().promote_span_days == 365
    for bad in (
        {"promote_max_drawdown_share": 0.0},
        {"promote_ruin_share": 1.0},
        {"promote_cost_share": 0.0},
        {"promote_bootstrap_runs": 0},
        {"promote_bootstrap_seed": -1},
        {"promote_hac_z": float("nan")},
    ):
        with pytest.raises(ConfigError):
            cfg(**bad)


# {
#   "責務": {"test_c3_two_years_need_exact_tie": "2暦年は年の利益が等しい時だけ合格"},
#   "戻り値": []
# }
def test_c3_two_calendar_years_pass_only_on_an_exact_tie():
    # 暦の2026年(12月の31日)と2027年の取引日から、それぞれ30日と31日を使う
    span = range(D0 + 1, D0 + 120)
    in_2026 = [day for day in span if c.year_of(day) == 2026]
    in_2027 = [day for day in span if c.year_of(day) == 2027]
    even = in_2026[-30:] + in_2027[:30]
    uneven = in_2026[-30:] + in_2027[:31]
    # 年の利益が等しい(各300円)時だけ、最大の年がちょうど半分になり合格する
    assert c.c3_status(even, {day: 10.0 for day in even}, even[0], even[-1])[0] == "pass"
    # 2027年が1日多い(310円対300円)と、最大の年が半分を超えて不合格
    assert c.c3_status(uneven, {day: 10.0 for day in uneven}, uneven[0], uneven[-1])[0] == "fail"


# {
#   "責務": {"test_c6_spa_needs_best_and_significant": "SPAは候補が最良で有意な時だけ合格にする"},
#   "戻り値": []
# }
def test_c6_spa_needs_the_candidate_to_be_the_best_and_significant():
    steps = [1.3 if i % 2 else 0.7 for i in range(300)]
    worse = [-1.0 + 0.3 * (-1) ** i for i in range(300)]
    good = [list(steps), list(worse)]
    status, p = c.c6_spa_status(list(zip(*good, strict=True)), 0, 0.05, 200, 5, 0)
    assert status == "pass" and p is not None and p <= 0.05
    # 候補が最良でなければ、有意でも不合格
    other = [list(worse), list(steps)]
    assert c.c6_spa_status(list(zip(*other, strict=True)), 0, 0.05, 200, 5, 0)[0] == "fail"
    assert c.c6_spa_status(None, 0, 0.05, 200, 5, 0) == ("missing", None)
    assert c.c6_spa_status([[1.0, 2.0]], 0, 0.05, 200, 5, 0) == ("missing", None)


# {
#   "責務": {"test_c6_uses_only_the_fixed_method": "C6は固定した手法の判定だけを使う"},
#   "戻り値": []
# }
def test_c6_uses_only_the_fixed_method():
    assert c.c6_by_method("dsr", "pass", "missing") == "pass"
    assert c.c6_by_method("dsr", "missing", "pass") == "missing"
    assert c.c6_by_method("dsr", "fail", "pass") == "fail"
    assert c.c6_by_method("spa", "pass", "fail") == "fail"
    assert c.c6_by_method("spa", "pass", "missing") == "missing"
    assert c.c6_by_method("spa", "missing", "pass") == "pass"
    assert c.c6_by_method("unknown", "pass", "pass") == "missing"


# {
#   "責務": {"test_strict_ignores_keyless_trades": "鍵が無い取引は昇格で数えない"},
#   "戻り値": []
# }
def test_strict_ignores_trades_without_the_fixed_version():
    from dataclasses import replace as swap

    base = long_data()
    keyless = swap(base, trades=[swap(item, prediction_key=None) for item in base.trades])
    found = evaluate_candidate(
        cfg(order_confirmed=True),
        restore([MODEL]),
        SYMBOL,
        ELIGIBLE_NOW,
        keyless,
        REQUIREMENT,
        None,
        strict=True,
    )
    assert found.eligible is False
    assert found.criteria["c1_hac"] == "missing" and found.trades == 0


# {
#   "責務": {"_strict_marks": "版を固定した状態で、昇格の判定の結果を返す"},
#   "引数": {"data": "成績の元"},
#   "戻り値": {"candidate": "判定の結果"}
# }
def _strict_marks(data):
    return evaluate_candidate(
        cfg(order_confirmed=True),
        restore([MODEL]),
        SYMBOL,
        ELIGIBLE_NOW,
        data,
        REQUIREMENT,
        None,
        strict=True,
    )


def test_c7_uses_the_paper_account_and_missing_is_not_a_pass():
    base = long_data()
    assert _strict_marks(base).criteria["c7_both_accounts"] == "pass"
    losing = [replace(item, pnl=-item.pnl) for item in base.paper_trades]
    assert _strict_marks(replace(base, paper_trades=losing)).criteria["c7_both_accounts"] == "fail"
    other_version = [replace(item, prediction_key="1|x|15|v0") for item in base.paper_trades]
    keyless = [replace(item, prediction_key=None) for item in base.paper_trades]
    for paper in (None, [], other_version, keyless):
        found = _strict_marks(replace(base, paper_trades=paper))
        assert found.criteria["c7_both_accounts"] == "missing"
        assert found.eligible is False


def test_two_runtime_accounts_do_not_stand_in_for_the_paper_account():
    base = long_data()
    second = [replace(item, account_id="sub") for item in base.trades]
    found = _strict_marks(replace(base, trades=[*base.trades, *second], paper_trades=None))
    assert found.criteria["c7_both_accounts"] == "missing"


def test_paper_trades_are_not_counted_by_the_other_criteria():
    base = long_data()
    with_paper = _strict_marks(base)
    without = _strict_marks(replace(base, paper_trades=None))
    assert (with_paper.trades, with_paper.total) == (without.trades, without.total)
    others = [name for name in with_paper.criteria if name != "c7_both_accounts"]
    assert [with_paper.criteria[n] for n in others] == [without.criteria[n] for n in others]


def test_paper_trades_in_the_holdout_period_are_not_used_by_c7():
    base = long_data()
    holdout = base.holdouts[SYMBOL]
    late = [trade(holdout.first_day, -10_000_000, version="v1")]
    late = [replace(item, account_id="paper") for item in late]
    found = _strict_marks(replace(base, paper_trades=[*base.paper_trades, *late]))
    assert found.criteria["c7_both_accounts"] == "pass"


# {
#   "責務": {"判定": "main以外の口座の取引も版が一致すれば判定に入る"},
#   "処理": [
#     "main口座と同じ取引を、口座の識別子つきの鍵(版はv1)にして判定する",
#     "判定の結果は、main口座の取引で判定した結果と一致しなければならない"
#   ],
#   "補足": ["修正前は鍵の末尾の口座名を版として読み、取引が0件になっていた"]
# }
def test_non_main_runtime_account_trades_match_their_version():
    base = long_data()
    keyed = [
        replace(
            item,
            account_id="sub",
            prediction_key=led.prediction_key(item.entry_ms, SYMBOL, 15, "v1", "sub"),
        )
        for item in base.trades
    ]
    main = _strict_marks(base)
    found = _strict_marks(replace(base, trades=keyed))
    assert main.trades > 0
    assert (found.trades, found.criteria) == (main.trades, main.criteria)


# {
#   "責務": {"判定": "版が違う取引は除く"},
#   "処理": ["版v0の鍵の取引を、版v1の判定に入れて0件になることを確かめる"]
# }
def test_non_main_runtime_account_trades_of_another_version_are_excluded():
    base = long_data()
    keyed = [
        replace(
            item,
            account_id="sub",
            prediction_key=led.prediction_key(item.entry_ms, SYMBOL, 15, "v0", "sub"),
        )
        for item in base.trades
    ]
    found = _strict_marks(replace(base, trades=keyed))
    assert found.trades == 0 and found.criteria["c1_hac"] == "missing"
