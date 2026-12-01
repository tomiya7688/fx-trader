import pytest
from modes_data import D0, SYMBOL, cfg, result, results, trade

from fx_trader.modes.rules import (
    daily_pnl,
    global_accuracy_day_end,
    global_live,
    global_pnl_day_end,
    judged_results,
    symbol_day_end,
    symbol_live,
)


def days(*values):
    return {D0 + i: float(v) for i, v in enumerate(values)}


@pytest.mark.parametrize(
    ("pnl", "codes"),
    [
        (-99_999.0, ["G2"]),
        (-100_000.0, ["G1", "G2"]),
        (-9_999.0, []),
        (-10_000.0, ["G2"]),
        (30_000.0, []),
        (30_001.0, ["G8"]),
        (500_000.0, ["G8"]),
        (500_001.0, ["G7", "G8"]),
        (0.0, []),
    ],
)
def test_live_rules_at_their_boundaries(pnl, codes):
    # 基準予算100,000円: G1は10万円、G2は10%、G7は50万円、G8は30%(超えた時)
    assert global_live(cfg(), pnl) == codes


def test_live_rules_follow_the_budget_and_limits():
    config = cfg(budget_yen=200_000.0, g1_loss_yen=150_000.0)
    assert global_live(config, -19_999.0) == []
    assert global_live(config, -20_000.0) == ["G2"]
    assert global_live(config, -150_000.0) == ["G1", "G2"]
    assert global_live(config, 60_001.0) == ["G8"]


def test_g3_fires_on_a_low_day_win_rate_by_the_wilson_upper_bound():
    config = cfg()
    # 直近10取引日で勝ちが3日(上限が0.6未満)なら該当、4日なら該当しない
    assert global_pnl_day_end(config, days(*([1] * 3 + [-1] * 7)), D0 + 9) == ["G3"]
    assert global_pnl_day_end(config, days(*([1] * 4 + [-1] * 6)), D0 + 9) == []
    # 10日に満たなければ判定しない。3日連続の負けだけでは該当しない
    assert global_pnl_day_end(config, days(-1, -1, -1), D0 + 2) == []
    assert global_pnl_day_end(config, days(*([1] * 7 + [-1] * 3)), D0 + 9) == []
    # 古い負けは窓の外
    assert global_pnl_day_end(config, days(*([-1] * 7 + [1] * 10)), D0 + 16) == []


def test_g3_false_alarm_rate_is_small_when_true_win_rate_is_80_percent():
    from math import comb

    config = cfg()
    # 10日で勝ちが3日以下の確率(日勝率80%が真)。旧ルール(3連敗)の約0.8%より小さい
    wrong = sum(comb(10, k) * 0.8**k * 0.2 ** (10 - k) for k in range(4))
    assert wrong < 0.002
    # 3日勝ち(該当)と4日勝ち(非該当)の境目が、上の計算の前提と一致している
    assert global_pnl_day_end(config, days(*([1] * 3 + [-1] * 7)), D0 + 9) == ["G3"]


def test_g3_skips_days_without_trades_and_needs_the_judged_day_to_be_traded():
    config = cfg()
    # 取引のない日は数えない。D0から1日おきに、勝ち3日と負け7日の10取引日
    values = [1.0] * 3 + [-1.0] * 7
    daily = {D0 + 2 * i: v for i, v in enumerate(values)}
    assert global_pnl_day_end(config, daily, D0 + 18) == ["G3"]
    # 判定する日に取引がなければ、何も判定しない
    assert global_pnl_day_end(config, daily, D0 + 19) == []


def test_g4_and_g5_need_two_big_loss_days_in_a_row_at_the_boundary():
    config = cfg()
    assert global_pnl_day_end(config, days(-30_000, -30_000), D0 + 1) == ["G4", "G5"]
    assert global_pnl_day_end(config, days(-30_000, -29_999), D0 + 1) == ["G5"]
    assert global_pnl_day_end(config, days(-5_000, -5_000), D0 + 1) == ["G5"]
    assert global_pnl_day_end(config, days(-5_000, -4_999), D0 + 1) == []
    assert global_pnl_day_end(config, days(-30_000, 100, -30_000), D0 + 2) == []
    three = global_pnl_day_end(config, days(-30_000, -30_000, -30_000), D0 + 2)
    assert three == ["G4", "G5"]


def test_g6_needs_ten_judged_results_and_an_accuracy_below_the_limit():
    config = cfg()
    assert global_accuracy_day_end(config, results(D0, 3, 6), D0) == []
    assert global_accuracy_day_end(config, results(D0, 4, 6), D0) == ["G6"]
    assert global_accuracy_day_end(config, results(D0, 5, 5), D0) == []
    # 20件で9件はちょうど45%。未満ではないので該当しない
    assert global_accuracy_day_end(config, results(D0, 9, 11), D0) == []
    assert global_accuracy_day_end(config, results(D0, 8, 12), D0) == ["G6"]


def test_no_change_and_low_confidence_results_are_not_counted():
    config = cfg()
    pairs = results(D0, 3, 6) + [result(D0, None, seq=50)]
    # 変化なしは件数に入れない。9件のまま
    assert global_accuracy_day_end(config, pairs, D0) == []
    assert global_accuracy_day_end(config, results(D0, 0, 10, prob_up=0.57), D0) == []
    assert global_accuracy_day_end(config, results(D0, 0, 10, prob_up=0.58), D0) == ["G6"]
    # 他の日の結果は数えない
    assert global_accuracy_day_end(config, results(D0, 0, 10), D0 + 1) == []


def test_judged_results_keep_only_directional_confident_non_flat_results():
    pairs = results(D0, 2, 2) + [result(D0, None, seq=9), result(D0, True, prob_up=0.5, seq=10)]
    kept = judged_results(pairs, 0.58)
    assert len(kept) == 4
    resolved = [outcome.resolved_ms for _, outcome in kept]
    assert resolved == sorted(resolved)


def test_s1_looks_at_the_latest_thirty_judged_results_and_waits_for_thirty():
    config = cfg()
    assert symbol_live(config, SYMBOL, [], results(D0, 5, 24)) == []
    assert symbol_live(config, SYMBOL, [], results(D0, 13, 17)) == ["S1"]
    assert symbol_live(config, SYMBOL, [], results(D0, 14, 16)) == []
    # 古い悪い結果は、直近の30件に入らない
    old = results(D0 - 1, 0, 10)
    assert symbol_live(config, SYMBOL, [], old + results(D0, 20, 10)) == []
    assert symbol_live(config, "EUR_JPY", [], results(D0, 13, 17)) == []


def trades_with_pnls(values, account="virtual", day=D0):
    return [trade(day, value, account=account, seq=i) for i, value in enumerate(values)]


def test_s2_profit_factor_below_point_nine_over_thirty_trades():
    config = cfg()
    # 利益900、損失1000。0.9はちょうどなので該当しない
    even = trades_with_pnls([300, 300, 300, -1000] + [0] * 26)
    assert symbol_live(config, SYMBOL, even, []) == []
    worse = trades_with_pnls([300, 300, 299, -1000] + [0] * 26)
    assert symbol_live(config, SYMBOL, worse, []) == ["S2"]
    assert symbol_live(config, SYMBOL, worse[:29], []) == []
    # 損失の合計が0なら該当しない
    assert symbol_live(config, SYMBOL, trades_with_pnls([5] * 30), []) == []


def test_s2_counts_virtual_and_real_trades_separately():
    config = cfg()
    bad = [300, 299, -1000] + [0] * 27
    mixed = trades_with_pnls(bad, "real") + trades_with_pnls([10] * 30, "virtual", D0 + 1)
    assert symbol_live(config, SYMBOL, mixed, []) == ["S2"]
    # 実が29件では判定しない
    short = trades_with_pnls(bad[:29], "real") + trades_with_pnls([10] * 30, "virtual", D0 + 1)
    assert symbol_live(config, SYMBOL, short, []) == []


def test_s3_needs_ten_results_and_an_accuracy_below_forty_percent():
    config = cfg()
    assert symbol_day_end(config, SYMBOL, results(D0, 3, 7), D0) == ["S3"]
    assert symbol_day_end(config, SYMBOL, results(D0, 4, 6), D0) == []
    assert symbol_day_end(config, SYMBOL, results(D0, 1, 8), D0) == []
    assert symbol_day_end(config, "EUR_JPY", results(D0, 3, 7), D0) == []


def test_daily_pnl_groups_by_account_symbol_and_exit_day():
    trades = [
        trade(D0, 100, "virtual", seq=0),
        trade(D0, -30, "virtual", seq=1),
        trade(D0 + 1, 5, "virtual"),
        trade(D0, 999, "real"),
        trade(D0, 7, "virtual", symbol="EUR_JPY"),
    ]
    assert daily_pnl(trades, "virtual") == {D0: 77.0, D0 + 1: 5.0}
    assert daily_pnl(trades, "virtual", SYMBOL) == {D0: 70.0, D0 + 1: 5.0}
    assert daily_pnl(trades, "real") == {D0: 999.0}
    # 7時前の決済は前の取引日に入る
    early = trade(D0 + 1, 3, hours=-1)
    assert daily_pnl([early], "virtual") == {D0: 3.0}
