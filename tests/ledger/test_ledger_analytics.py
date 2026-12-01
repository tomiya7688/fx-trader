from datetime import UTC, date, datetime

import pytest
from ledger_data import DAY_MS, T0, judged_set, prediction, trade, virtual_trades

from fx_trader.ledger.analytics import (
    abstain_share,
    account_ids,
    by_account,
    traded_day_summary,
    direction_metrics,
    group_metrics,
    join_outcomes,
    period_pnl,
    pnl_by_symbol_day,
    trade_day_pnls,
    trade_metrics,
    trading_date,
)
from fx_trader.ledger.records import Decision, judge_outcome
from fx_trader.models import to_ms
from fx_trader.predict.metrics import bootstrap_interval


def test_trading_day_changes_at_seven_jst():
    # 日本時間の6時59分は前の取引日、7時は次の取引日
    before = to_ms(datetime(2026, 11, 29, 21, 59, tzinfo=UTC))
    assert trading_date(before) == date(2026, 11, 29)
    assert trading_date(before + 60_000) == date(2026, 11, 30)


def test_direction_metrics_match_hand_calculation():
    metrics = direction_metrics(judged_set())
    assert metrics["count"] == 5
    assert metrics["directional"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["no_change"] == 1
    assert metrics["abstained"] == 1
    assert metrics["mae_price"] == pytest.approx(0.2875)
    assert metrics["mae_rate"] == pytest.approx(0.2875 / 150.0)
    assert metrics["coverage"] == pytest.approx(0.8)
    assert metrics["achievement"] == pytest.approx(1.0)
    assert metrics["brier"] == pytest.approx(0.18375)
    table = {row["low"]: row for row in metrics["calibration"]}
    assert table[0.75]["count"] == 2 and table[0.75]["accuracy"] == 1.0
    assert table[0.6]["count"] == 1 and table[0.6]["accuracy"] == 0.0
    assert table[0.55]["count"] == 0 and table[0.55]["accuracy"] is None


def test_zero_rows_show_a_count_and_no_rates():
    metrics = direction_metrics([])
    assert metrics["count"] == 0
    for key in ("accuracy", "mae_price", "mae_rate", "coverage", "achievement", "brier"):
        assert metrics[key] is None
    only_no_change = [(p, judge_outcome(p, 150.0, T0 + 1)) for p in [prediction()]]
    metrics = direction_metrics(only_no_change)
    assert (metrics["count"], metrics["directional"], metrics["accuracy"]) == (1, 0, None)
    assert metrics["no_change"] == 1


def test_groups_by_symbol_day_hour_and_band():
    pairs = judged_set("USD_JPY") + judged_set("EUR_JPY", start_ms=T0 + DAY_MS)
    by_symbol = {row["group"]: row for row in group_metrics(pairs, "symbol")}
    assert set(by_symbol) == {"EUR_JPY", "USD_JPY"}
    assert by_symbol["USD_JPY"]["count"] == 5
    by_day = {row["group"]: row["count"] for row in group_metrics(pairs, "day")}
    assert by_day == {"2026-11-30": 5, "2026-12-01": 5}
    by_hour = {row["group"]: row["count"] for row in group_metrics(pairs, "hour")}
    assert by_hour == {"10": 2, "11": 2, "12": 2, "13": 2, "14": 2}
    bands = {row["group"]: row for row in group_metrics(judged_set(), "band")}
    assert set(bands) == {"60%-65%", "75%-100%"}
    assert bands["60%-65%"]["count"] == 2 and bands["60%-65%"]["accuracy"] == 0.0
    assert bands["75%-100%"]["count"] == 2 and bands["75%-100%"]["accuracy"] == 1.0
    with pytest.raises(ValueError):
        group_metrics(pairs, "week")


def test_join_outcomes_skips_predictions_without_a_result():
    pairs = judged_set()
    waiting = prediction(ts_ms=T0 + 99)
    joined = join_outcomes([*(p for p, _ in pairs), waiting], [o for _, o in pairs])
    assert len(joined) == 5
    assert all(p.key == o.prediction_key for p, o in joined)


def test_trade_metrics_match_hand_calculation():
    metrics = trade_metrics(virtual_trades())
    assert metrics["count"] == 4
    assert metrics["win_rate"] == 0.5
    assert metrics["profit_factor"] == pytest.approx(1.25)
    assert metrics["no_loss"] is False
    assert metrics["mean_pnl"] == pytest.approx(25.0)
    assert metrics["total"] == pytest.approx(100.0)
    assert metrics["pnl_accuracy"] == pytest.approx(0.1)
    assert metrics["days"] == 3
    assert metrics["max_drawdown"] == pytest.approx(300.0)
    assert metrics["interval"] == bootstrap_interval([200.0, 200.0, -300.0])


def test_no_loss_is_not_a_ratio():
    metrics = trade_metrics([trade(account="real", pnl=1000.0)])
    assert metrics["profit_factor"] is None
    assert metrics["no_loss"] is True
    assert metrics["win_rate"] == 1.0


def test_pnl_accuracy_needs_an_expected_profit():
    metrics = trade_metrics([trade(expected_pnl=None), trade(trade_id="t2", expected_pnl=0.0)])
    assert metrics["pnl_accuracy"] is None


def test_empty_trades_show_a_count_only():
    metrics = trade_metrics([])
    assert metrics["count"] == 0
    for key in ("win_rate", "profit_factor", "mean_pnl", "pnl_accuracy", "interval"):
        assert metrics[key] is None
    assert metrics["max_drawdown"] == 0.0


def test_virtual_and_real_are_never_combined():
    with pytest.raises(ValueError):
        trade_metrics([trade(), trade(trade_id="t2", account="real")])


def test_pnl_by_symbol_and_day_separates_accounts():
    real = trade(trade_id="r1", account="real", asset="crypto", symbol="BTC_JPY", pnl=1000.0)
    rows = pnl_by_symbol_day([*virtual_trades(), real])
    virtual = [r for r in rows if r["account"] == "virtual"]
    assert [(r["day"], r["count"], r["pnl"]) for r in virtual] == [
        ("2026-11-30", 2, 200.0),
        ("2026-12-01", 1, 200.0),
        ("2026-12-02", 1, -300.0),
    ]
    assert {r["symbol"] for r in virtual} == {"USD_JPY"}
    assert [(r["account"], r["symbol"], r["pnl"]) for r in rows if r["account"] == "real"] == [
        ("real", "BTC_JPY", 1000.0)
    ]


def test_periods_split_by_account_and_asset():
    late = to_ms(datetime(2026, 12, 31, 21, 0, tzinfo=UTC))  # 日本時間2027年1月1日6時
    trades = [
        trade(trade_id="a", pnl=100.0),
        trade(trade_id="b", pnl=50.0, exit_ms=T0 + DAY_MS),
        trade(trade_id="c", pnl=70.0, asset="crypto", symbol="BTC_JPY", exit_ms=T0 + DAY_MS),
        trade(trade_id="d", pnl=-20.0, exit_ms=late, entry_ms=late - 1),
        trade(trade_id="e", pnl=5.0, exit_ms=late + 60_000 * 60, entry_ms=late),
    ]
    months = {(r["asset"], r["period"]): r["pnl"] for r in period_pnl(trades, "month")}
    assert months == {
        ("fx", "2026-11"): 100.0,
        ("fx", "2026-12"): 30.0,
        ("crypto", "2026-12"): 70.0,
        ("fx", "2027-01"): 5.0,
    }
    years = {(r["asset"], r["period"]): (r["count"], r["pnl"]) for r in period_pnl(trades, "year")}
    assert years[("fx", "2026")] == (3, 130.0)
    assert years[("crypto", "2026")] == (1, 70.0)
    assert years[("fx", "2027")] == (1, 5.0)
    with pytest.raises(ValueError):
        period_pnl(trades, "week")


def test_by_account_filters_records_pairs_and_trades_by_the_account_id():
    trades = [trade(trade_id="a"), trade(trade_id="b", account_id="trend-01", pnl=-50.0)]
    assert [t.trade_id for t in by_account(trades, "main")] == ["a"]
    assert [t.trade_id for t in by_account(trades, "trend-01")] == ["b"]
    assert by_account(trades, "nobody") == []
    assert by_account(trades, None) == trades
    pairs = judged_set()
    other = [(prediction(account_id="trend-01"), pairs[0][1])]
    assert by_account([*pairs, *other], "trend-01") == other
    assert len(by_account([*pairs, *other], "main")) == len(pairs)


def test_account_ids_lists_the_ids_in_order_with_main_first_when_present():
    trades = [trade(account_id="trend-01"), trade(), trade(account_id="random-01")]
    assert account_ids(trades) == ["main", "random-01", "trend-01"]
    assert account_ids([]) == []


def test_metrics_of_one_account_exclude_the_other_accounts_trades():
    trades = [
        *virtual_trades(),
        trade(trade_id="x", account_id="trend-01", pnl=1000.0, exit_ms=T0 + 5),
    ]
    assert trade_metrics(by_account(trades, "main"))["total"] == -100.0 + 300.0 + 200.0 - 300.0
    assert trade_metrics(by_account(trades, "trend-01"))["total"] == 1000.0
    rows = pnl_by_symbol_day(by_account(trades, "trend-01"))
    assert sum(row["pnl"] for row in rows) == 1000.0
    assert sum(row["pnl"] for row in period_pnl(by_account(trades, "trend-01"), "month")) == 1000.0


def test_abstain_share_counts_declined_decisions_by_reason():
    made = prediction()
    decisions = [
        Decision(made.key, "virtual", T0, True, "期待値が基準以上"),
        Decision(made.key, "virtual", T0, False, "見送り: 基準未達"),
        Decision(made.key, "virtual", T0, False, "見送り: 基準未達"),
        Decision(made.key, "virtual", T0, False, "見送り: データ不足"),
    ]
    result = abstain_share(decisions)
    assert result["total"] == 4 and result["entered"] == 1 and result["abstained"] == 3
    assert result["share"] == 0.75
    assert result["by_reason"] == [("見送り: 基準未達", 2), ("見送り: データ不足", 1)]
    empty = abstain_share([])
    assert empty["total"] == 0 and empty["share"] is None and empty["by_reason"] == []


def test_traded_day_summary_counts_win_loss_flat_and_streak():
    pnls = {1: 300.0, 2: -100.0, 3: -50.0, 4: 0.0, 5: 20.0, 6: -10_000.0}
    summary = traded_day_summary(pnls, open_days=8, loss_limit_yen=10_000.0)
    assert (summary["days"], summary["win_days"], summary["loss_days"]) == (6, 2, 3)
    assert summary["flat_days"] == 1
    # 勝ち2、負け3。引き分けは分母に入れない
    assert summary["win_rate"] == pytest.approx(2 / 5)
    # 判定の正本(guard)と同じ定義(引き分けも分母)の割合は、勝ち2÷6日
    from fx_trader.predict.guard import win_day_summary

    assert summary["win_rate_all_days"] == pytest.approx(2 / 6)
    assert summary["win_rate_all_days"] == pytest.approx(
        win_day_summary(list(pnls.values()), 0.8, 1.645)["ratio"]
    )
    # 建てなかった2日は別に併記し、稼働日に対する割合は下がる
    assert summary["idle_days"] == 2
    assert summary["win_rate_open"] == pytest.approx(2 / 8)
    assert summary["limit_breaches"] == 1
    assert summary["worst_day"] == -10_000.0
    assert summary["max_loss_streak"] == 2


def test_traded_day_summary_empty_and_invalid():
    empty = traded_day_summary({})
    assert empty["days"] == 0 and empty["win_rate"] is None and empty["worst_day"] is None
    assert empty["idle_days"] is None and empty["limit_breaches"] is None
    with pytest.raises(ValueError):
        traded_day_summary({1: 1.0, 2: 1.0}, open_days=1)
    with pytest.raises(ValueError):
        traded_day_summary({1: 1.0}, loss_limit_yen=0.0)
    with pytest.raises(ValueError):
        traded_day_summary({1: float("nan")})


def test_trade_day_pnls_split_at_seven_jst_for_short_holds():
    # 日本時間2026-12-01の6時59分59秒と7時0分1秒に決済した、数秒保有の取引
    seven = to_ms(datetime(2026, 11, 30, 22, 0, tzinfo=UTC))
    early = trade(trade_id="a", entry_ms=seven - 4000, exit_ms=seven - 1000, pnl=10.0)
    late = trade(trade_id="b", entry_ms=seven - 1000, exit_ms=seven + 1000, pnl=-3.0)
    pnls = trade_day_pnls([early, late])
    assert pnls == {date(2026, 11, 30): 10.0, date(2026, 12, 1): -3.0}
    with pytest.raises(ValueError):
        trade_day_pnls([early, trade(trade_id="c", account="real")])
