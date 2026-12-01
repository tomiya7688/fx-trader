import json

import numpy as np
import pytest

from fx_trader.predict.backtest import Trade
from fx_trader.predict.features import Features
from fx_trader.predict.metrics import (
    accuracy,
    bootstrap_interval,
    brier,
    calibration_table,
    coverage,
    daily_performance,
    daily_totals,
    max_drawdown,
    meets_criteria,
    trade_summary,
    vote_signals,
)

CRITERIA = ("interval_low_positive", "win_days", "beats_baseline")
VOTE_NAMES = ("ma_cross", "macd_hist", "donchian", "ret_15", "rsi", "stoch", "bollinger")


def trade(exit_ms, pnl_rate):
    return Trade(0, exit_ms, 1, 100.0, 100.0, pnl_rate, "horizon")


def day_of(ms):
    return ms // 1000


def votes(*rows, names=VOTE_NAMES):
    matrix = np.array([[row.get(name, 0.0) for name in names] for row in rows], dtype=np.float32)
    matrix = matrix.reshape(len(rows), len(names))
    positions = np.arange(len(rows), dtype=np.int64)
    return vote_signals(Features(positions, matrix, names, positions))


def test_accuracy():
    count, rate = accuracy([1, 1, -1, 0], [1, -1, -1, 1])
    assert count == 3
    assert rate == pytest.approx(2 / 3)


def test_accuracy_excludes_flat_direction():
    assert accuracy(np.array([1, -1], dtype=np.int8), np.array([0, -1], dtype=np.int8)) == (1, 1.0)


def test_empty():
    assert accuracy([], []) == (0, None)
    assert accuracy([0, 1], [1, 0]) == (0, None)
    assert brier([], []) is None
    assert brier([0.7], [0]) is None
    assert coverage([], [], []) is None
    assert bootstrap_interval([]) is None
    assert trade_summary([], day_of) == {
        "count": 0,
        "win_rate": None,
        "profit_factor": None,
        "mean_pnl_rate": None,
        "max_drawdown": 0.0,
    }
    # 損失が0なら、利益÷損失は出せない
    assert trade_summary([trade(0, 0.5), trade(1, 0.0)], day_of)["profit_factor"] is None


def test_brier():
    # 変化なしの行は除く
    score = brier([0.8, 0.3, 0.9], [1, -1, 0])
    assert score == pytest.approx((0.2**2 + 0.3**2) / 2)
    assert type(score) is float


def test_calibration_table():
    table = calibration_table([0.5, 0.55, 0.59, 0.6, 1.0], [True, True, False, True, True])
    assert [(row["low"], row["high"]) for row in table] == [
        (0.55, 0.60),
        (0.60, 0.65),
        (0.65, 0.70),
        (0.70, 0.75),
        (0.75, 1.0),
    ]
    # 下端より小さい値は数えず、最後の区間は上端を含む
    assert [row["count"] for row in table] == [2, 1, 0, 0, 1]
    assert table[0]["mean_confidence"] == pytest.approx(0.57)
    assert table[0]["accuracy"] == 0.5
    assert table[2]["mean_confidence"] is None
    assert table[2]["accuracy"] is None
    assert table[4]["accuracy"] == 1.0
    assert all(type(row["count"]) is int for row in table)


def test_coverage():
    share = coverage([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, -1.0])
    assert share == 0.5
    assert type(share) is float


def test_drawdown():
    assert max_drawdown([2.0, -3.0, -1.0, 5.0]) == 4.0
    # 最初の損失も、起点の0からの下落に数える
    assert max_drawdown([-3.0, 1.0]) == 3.0
    assert max_drawdown([1.0, 2.0]) == 0.0
    assert max_drawdown([]) == 0.0


def test_daily_totals():
    # 決済の日ごとに合計し、日の順に並べる
    trades = [trade(2000, 1.0), trade(0, 2.0), trade(2500, 3.0), trade(1000, -4.0)]
    assert daily_totals(trades, day_of) == [2.0, -4.0, 4.0]


def test_trade_summary():
    trades = [trade(3000, 5.0), trade(0, 2.0), trade(1000, -3.0), trade(2000, -1.0)]
    summary = trade_summary(trades, day_of)
    assert summary == {
        "count": 4,
        "win_rate": 0.5,
        "profit_factor": 1.75,
        "mean_pnl_rate": 0.75,
        "max_drawdown": 4.0,
    }


def test_trade_summary_drawdown_is_daily():
    # 同じ日の中の下落は数えない
    trades = [trade(0, 5.0), trade(1, -4.0), trade(1000, -2.0)]
    summary = trade_summary(trades, day_of)
    assert summary["max_drawdown"] == 2.0
    assert summary["win_rate"] == pytest.approx(1 / 3)


def test_bootstrap():
    values = [2.0, -3.0, -1.0, 5.0, 0.5, -0.5]
    first = bootstrap_interval(values, seed=3)
    assert first == bootstrap_interval(values, seed=3)
    assert first != bootstrap_interval(values, seed=4)
    low, high = first
    assert min(values) <= low < high <= max(values)
    assert type(low) is float and type(high) is float
    narrow = bootstrap_interval(values, level=0.5, seed=3)
    assert low < narrow[0] <= narrow[1] < high
    low, high = bootstrap_interval([0.1] * 7)
    assert high - low == 0.0
    assert low == pytest.approx(0.1)


def test_vote():
    result = votes(
        {"ma_cross": 1.0, "macd_hist": 0.5, "donchian": 0.1, "ret_15": -0.01},
        # 同数
        {"ma_cross": 1.0, "macd_hist": -2.0},
        {"ret_15": -0.01},
        {},
    )
    assert result.tolist() == [1, 0, -1, 0]
    assert result.dtype == np.int8


@pytest.mark.parametrize("name", ["rsi", "stoch", "bollinger"])
def test_vote_against_extremes(name):
    # 中心から0.2を超えた時だけ、逆向きに投票する
    result = votes({name: 0.3}, {name: -0.3}, {name: 0.2}, {name: -0.2}, {name: 0.1})
    assert result.tolist() == [-1, 1, 0, 0, 0]


def test_vote_finds_columns_by_name():
    names = ("adx", *reversed(VOTE_NAMES))
    result = votes({"adx": -9.0, "ma_cross": 1.0}, names=names)
    assert result.tolist() == [1]


def test_vote_without_rows():
    result = votes()
    assert result.tolist() == []
    assert result.dtype == np.int8


def test_days_without_trades_count_as_zero():
    # 開いた日は0から4。勝ちの取引は0日目と2日目だけ
    trades = [trade(0, 1.0), trade(2000, 2.0), trade(2500, 1.0)]
    performance = daily_performance(trades, day_of, [0, 1, 2, 3, 4])
    assert performance["days"] == 5
    assert performance["win_day_ratio"] == 0.4
    assert performance["traded_day_ratio"] == 0.4
    assert performance["mean"] == pytest.approx(0.8)
    assert performance["total"] == 4.0
    assert performance["daily"] == [[0, 1.0], [1, 0.0], [2, 3.0], [3, 0.0], [4, 0.0]]


def test_daily_metrics():
    # 4日目は取引がない
    pnl = {0: 1.0, 1: -2.0, 2: -1.0, 4: -1.0, 5: 3.0}
    trades = [trade(day * 1000, value) for day, value in pnl.items()]
    performance = daily_performance(trades, day_of, range(6))
    assert [value for _, value in performance["daily"]] == [1.0, -2.0, -1.0, 0.0, -1.0, 3.0]
    assert performance["worst"] == -2.0
    # 0の日は損失の連続を切る
    assert performance["longest_losing_streak"] == 2
    assert performance["max_drawdown"] == 4.0
    assert performance["total"] == 0.0
    assert performance["mean"] == 0.0
    assert performance["win_day_ratio"] == pytest.approx(2 / 6)
    assert performance["traded_day_ratio"] == pytest.approx(5 / 6)


def test_daily_interval_includes_days_without_trades():
    trades = [trade(0, 1.0), trade(2000, 2.0)]
    performance = daily_performance(trades, day_of, range(5))
    assert performance["interval"] == bootstrap_interval([1.0, 0.0, 2.0, 0.0, 0.0])
    assert performance["interval"] != bootstrap_interval([1.0, 2.0])


def test_exit_day_outside_open_days_is_counted():
    trades = [trade(7000, -1.0), trade(1000, 2.0)]
    performance = daily_performance(trades, day_of, [2, 1])
    assert performance["daily"] == [[1, 2.0], [2, 0.0], [7, -1.0]]
    assert performance["days"] == 3
    assert performance["win_day_ratio"] == pytest.approx(1 / 3)
    assert performance["traded_day_ratio"] == pytest.approx(2 / 3)


def test_daily_performance_without_trades():
    performance = daily_performance([], day_of, [3, 4])
    assert performance["days"] == 2
    assert performance["win_day_ratio"] == 0.0
    assert performance["traded_day_ratio"] == 0.0
    assert performance["interval"] == (0.0, 0.0)
    assert performance["worst"] == 0.0
    assert performance["total"] == 0.0


def test_daily_performance_returns_python_types():
    # NumPyの日の番号と、1回しか読めない並びを受け付ける
    open_days = (day for day in np.array([0, 1, 1], dtype=np.int64))
    trades = [trade(0, np.float64(1.0))]
    performance = daily_performance(trades, lambda ms: np.int64(day_of(ms)), open_days)
    assert performance["days"] == 2
    assert all(type(day) is int and type(value) is float for day, value in performance["daily"])
    for name in ("days", "longest_losing_streak"):
        assert type(performance[name]) is int
    for name in ("win_day_ratio", "mean", "worst", "max_drawdown", "traded_day_ratio", "total"):
        assert type(performance[name]) is float
    assert json.loads(json.dumps(performance))["daily"] == [[0, 1.0], [1, 0.0]]


def test_no_open_days():
    performance = daily_performance([], day_of, [])
    assert performance == {
        "days": 0,
        "win_day_ratio": None,
        "win_day_interval": None,
        "mean": None,
        "interval": None,
        "worst": None,
        "longest_losing_streak": 0,
        "max_drawdown": 0.0,
        "traded_day_ratio": None,
        "total": 0.0,
        "daily": [],
    }
    assert meets_criteria(performance, -1.0, 0.8)["adopted"] is False


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({}, None),
        # 割合がちょうど下限の値は満たす
        ({"win_day_ratio": 0.8}, None),
        # 記録を読み直した区間は一覧になる
        ({"interval": [0.1, 0.5]}, None),
        ({"interval": (0.0, 0.5)}, "interval_low_positive"),
        ({"interval": (-0.1, 0.5)}, "interval_low_positive"),
        ({"interval": None}, "interval_low_positive"),
        ({"win_day_ratio": 0.79}, "win_days"),
        ({"win_day_ratio": None}, "win_days"),
        # 多数決と同じ合計は、上回っていない
        ({"total": 1.0}, "beats_baseline"),
        ({"total": 0.5}, "beats_baseline"),
    ],
)
def test_each_criterion_blocks_adoption(changes, failed):
    performance = {"interval": (0.1, 0.5), "win_day_ratio": 0.9, "total": 2.0} | changes
    expected = {name: name != failed for name in CRITERIA}
    result = meets_criteria(performance, 1.0, 0.8)
    assert result == expected | {"adopted": failed is None}
    assert all(type(value) is bool for value in result.values())


def test_four_winning_days_of_five_meet_the_ratio():
    trades = [trade(day * 1000, 1.0) for day in range(4)]
    performance = daily_performance(trades, day_of, range(5))
    assert meets_criteria(performance, 0.0, 0.8)["win_days"] is True


def test_meets_criteria_random_p95_is_optional_and_gates_adoption():
    performance = {"interval": (0.1, 0.2), "win_day_ratio": 0.9, "total": 2.0, "mean": 0.01}
    plain = meets_criteria(performance, 1.0, 0.8)
    assert "beats_random" not in plain and plain["adopted"] is True
    above = meets_criteria(performance, 1.0, 0.8, random_p95=0.005)
    assert above["beats_random"] is True and above["adopted"] is True
    below = meets_criteria(performance, 1.0, 0.8, random_p95=0.01)
    assert below["beats_random"] is False and below["adopted"] is False
    missing = meets_criteria(performance | {"mean": None}, 1.0, 0.8, random_p95=0.0)
    assert missing["beats_random"] is False


# 日に分けた値がある取引は、決済した日でなく、分けた日に足す
def test_daily_totals_uses_parts():
    split = Trade(0, 2500, 1, 100.0, 100.0, 0.5, "horizon", ((1, 2.0), (2, -1.5)))
    trades = [trade(1500, 1.0), split, trade(2600, 4.0)]
    assert daily_totals(trades, day_of) == [3.0, 2.5]
    performance = daily_performance(trades, day_of, [0])
    assert performance["daily"] == [[0, 0.0], [1, 3.0], [2, 2.5]]
    assert performance["total"] == 5.5
    # 取引を決済した日の割合は、決済した日で数える
    assert performance["traded_day_ratio"] == pytest.approx(2 / 3)
    only = daily_performance([split], day_of, [])
    assert only["daily"] == [[1, 2.0], [2, -1.5]]
    assert only["traded_day_ratio"] == 0.5
    assert trade_summary([split], day_of)["max_drawdown"] == 1.5


def test_expected_calibration_error():
    from fx_trader.predict.metrics import expected_calibration_error

    # 自信0.9で全部的中なら、ずれは0.1
    assert expected_calibration_error([0.9, 0.9], [True, True]) == pytest.approx(0.1)
    # 自信と的中の割合が同じなら、ずれは0
    assert expected_calibration_error([0.75] * 4, [True, True, True, False]) == pytest.approx(0.0)
    assert expected_calibration_error([], []) is None
    # 1.0ちょうども最後の区間に入る
    assert expected_calibration_error([1.0], [True]) == pytest.approx(0.0)


def test_brier_skill():
    from fx_trader.predict.metrics import brier_skill

    # 上げ率だけで答える基準(0.5)と同じ確率なら0
    assert brier_skill([0.5] * 4, [1, 1, -1, -1]) == pytest.approx(0.0)
    # 完全に当たれば1
    assert brier_skill([1.0, 0.0], [1, -1]) == pytest.approx(1.0)
    # 変化なしの行だけ、片側だけなら基準が作れない
    assert brier_skill([0.7], [0]) is None
    assert brier_skill([0.7, 0.6], [1, 1]) is None
    # 基準より悪い
    assert brier_skill([0.0, 1.0], [1, -1]) < 0


def test_selective_accuracy_orders_by_confidence():
    from fx_trader.predict.metrics import selective_accuracy

    table = selective_accuracy(
        [0.9, 0.8, 0.7, 0.6], [True, True, False, False], shares=(1.0, 0.5, 0.25)
    )
    assert [row["count"] for row in table] == [4, 2, 1]
    assert [row["accuracy"] for row in table] == [0.5, 1.0, 1.0]
    assert table[1]["min_confidence"] == 0.8
    assert selective_accuracy([], []) == []


def test_pinball_loss():
    from fx_trader.predict.metrics import pinball_loss

    # 実績が予想より1上なら、分位点×1。下なら(1-分位点)×1
    assert pinball_loss([0.0], [1.0], 0.9) == pytest.approx(0.9)
    assert pinball_loss([0.0], [-1.0], 0.9) == pytest.approx(0.1)
    assert pinball_loss([], [], 0.5) is None
    with pytest.raises(ValueError):
        pinball_loss([0.0], [0.0], 1.0)


def test_conformal_margin_restores_target_coverage():
    from fx_trader.predict.metrics import conformal_margin

    generator = np.random.default_rng(0)
    change = generator.normal(size=2000)
    # 狭すぎる範囲(約50%しか入らない)を、補正の期間で80%に広げる
    low, high = np.full(2000, -0.67), np.full(2000, 0.67)
    margin = conformal_margin(low[:1000], high[:1000], change[:1000], 0.8)
    assert margin > 0
    assert coverage(low[1000:] - margin, high[1000:] + margin, change[1000:]) == pytest.approx(
        0.8, abs=0.05
    )
    # 範囲が広すぎる時は負(狭める)
    assert conformal_margin([-5.0] * 50, [5.0] * 50, change[:50], 0.8) < 0
    assert conformal_margin([], [], [], 0.8) is None


def test_wilson_interval():
    from fx_trader.predict.metrics import wilson_interval

    low, high = wilson_interval(80, 100, 0.9)
    assert low < 0.8 < high
    assert low == pytest.approx(0.7267, abs=0.002)
    # 日数が少ないと、同じ80%でも下側が大きく下がる
    assert wilson_interval(8, 10)[0] < low
    assert wilson_interval(0, 0) is None
    assert wilson_interval(0, 5)[0] == 0.0
    with pytest.raises(ValueError):
        wilson_interval(6, 5)


def test_daily_performance_reports_win_day_interval():
    performance = daily_performance([trade(1000, 1.0)], day_of, [0, 1, 2, 3])
    low, high = performance["win_day_interval"]
    assert 0.0 <= low < performance["win_day_ratio"] < high <= 1.0
    assert daily_performance([], day_of, [])["win_day_interval"] is None


def test_block_bootstrap_widens_interval_for_autocorrelated_days():
    # 連続して同じ符号の日が続く系列では、ブロックで選ぶと区間が広がる
    values = ([1.0] * 10 + [-1.0] * 10) * 5
    narrow = bootstrap_interval(values, seed=1)
    wide = bootstrap_interval(values, seed=1, block=10)
    assert wide[1] - wide[0] > narrow[1] - narrow[0]
    # block=1は従来と同じ結果
    assert bootstrap_interval(values, seed=1, block=1) == narrow
    assert bootstrap_interval([1.0, 2.0], block=5) is not None
    with pytest.raises(ValueError):
        bootstrap_interval(values, block=0)
