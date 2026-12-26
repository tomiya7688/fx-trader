# ruff: noqa: E501
"""月次の売買2案(10か月線の出し入れ・12か月の乗り換え)の純粋な計算の試験。"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict import monthly_rules as mr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import monthly_rules_run as run  # noqa: E402


# {"責務": "ISOの日付の列を日番号の配列にする", "処理": "1970-01-01からの日数にする", "引数": {"texts": "日付"}, "戻り値": "日番号の配列"}
def _days(*texts: str) -> np.ndarray:
    return np.array([(dt.date.fromisoformat(t) - dt.date(1970, 1, 1)).days for t in texts])


# {"責務": "平日だけの日番号の列を作る", "処理": "開始日から平日をn個取る", "引数": {"n": "本数"}, "戻り値": "日番号の配列"}
def _weekdays(n: int) -> np.ndarray:
    out, day = [], dt.date(2020, 1, 1)
    while len(out) < n:
        if day.weekday() < 5:
            out.append((day - dt.date(1970, 1, 1)).days)
        day += dt.timedelta(days=1)
    return np.array(out)


# {"責務": "後の月の行が無い月は月末にしないことを確かめる", "処理": "2か月と端数の列で月末の添字を見る", "引数": [], "戻り値": []}
def test_last_month_is_not_confirmed() -> None:
    days = _days("2026-07-30", "2026-07-31", "2026-08-03", "2026-08-28")
    assert mr.month_end_indices(days).tolist() == [1]


# {"責務": "10か月線の信号が、翌月の行から前の月末の値で決まることを確かめる", "処理": "2本の平均の手計算と比べる", "引数": [], "戻り値": []}
def test_ma_target_uses_previous_month_end() -> None:
    days = _days("2026-01-30", "2026-02-27", "2026-03-02", "2026-03-31", "2026-04-01")
    closes = np.array([100.0, 110.0, 1.0, 50.0, 999.0])
    # 2月末: 110 > (100+110)/2 で持つ。3月末: 50 < (110+50)/2 で現金
    target = mr.ma_target(days, closes, 2)
    assert target.tolist() == [mr.UNKNOWN, mr.UNKNOWN, 0, 0, mr.CASH]


# {"責務": "乗り換えの信号が最大の騰落を選び、0以下なら現金になることを確かめる", "処理": "2資産・1か月の手計算と比べる", "引数": [], "戻り値": []}
def test_momentum_target_picks_best_or_cash() -> None:
    days = _days("2026-01-30", "2026-02-27", "2026-03-31", "2026-04-01")
    closes = np.array([[100.0, 100.0], [105.0, 120.0], [100.0, 110.0], [1.0, 1.0]])
    target = mr.momentum_target(days, closes, 1)
    assert target.tolist() == [mr.UNKNOWN, mr.UNKNOWN, 1, mr.CASH]


# {"責務": "当日以後の値を変えても当日の建玉が変わらないことを確かめる(先読みの禁止)", "処理": "乱数の系列で、各月の最初の行以後を差し替えて比べる", "引数": [], "戻り値": []}
def test_no_lookahead_on_random_series() -> None:
    days = _weekdays(600)
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(days), 3)), axis=0))
    for build in (
        lambda d, c: mr.ma_target(d, c[:, 0], 10),
        lambda d, c: mr.momentum_target(d, c, 12),
    ):
        full = build(days, closes)
        mr.assert_no_lookahead(build, days, closes)
        for i in mr.month_end_indices(days) + 1:
            changed = closes.copy()
            changed[i:] = rng.uniform(1, 1000, changed[i:].shape)
            assert build(days, changed)[: i + 1].tolist() == full[: i + 1].tolist()


# {"責務": "先読みする信号を検査が見つけることを確かめる", "処理": "翌行の値を使う信号を渡して例外を期待する", "引数": [], "戻り値": []}
def test_assert_no_lookahead_detects_peeking() -> None:
    days = _weekdays(100)
    closes = 100 + np.sin(np.arange(100.0)) * 10

    # {"責務": "わざと未来を使う信号", "処理": "次の行の値の大小を返す", "引数": {"d": "日", "c": "終値"}, "戻り値": "信号"}
    def peek(d, c):
        return (np.concatenate((c[1:], [0.0])) > 100).astype(int)

    with pytest.raises(AssertionError):
        mr.assert_no_lookahead(peek, days, closes)


# {"責務": "寄りで売買し、片道の費用と期末の売りを引くことを確かめる", "処理": "手計算の口座と比べる", "引数": [], "戻り値": []}
def test_simulate_costs_and_final_liquidation() -> None:
    opens = np.array([[100.0], [200.0], [200.0]])
    closes = np.array([[110.0], [200.0], [220.0]])
    run = mr.simulate(opens, closes, np.array([0, mr.CASH, 0]), 1000.0, np.array([0.01]))
    units = 1000 / 101
    cash = units * 200 * 0.99
    again = cash / 202
    assert run.equity == pytest.approx([units * 110, cash, again * 220 * 0.99])
    assert run.trades == 3
    assert run.invested_days == 2


# {"責務": "単元に届かない時は現金のままで、翌月に買い直すことを確かめる", "処理": "刻み1で高い値段から安い値段へ変える", "引数": [], "戻り値": []}
def test_simulate_lot_retries_next_month() -> None:
    days = _days("2026-01-05", "2026-01-06", "2026-02-02")
    price = np.array([[2000.0], [500.0], [500.0]])
    run = mr.simulate(
        price, price, np.array([0, 0, 0]), 1000.0, np.array([0.0]), np.ones((3, 1)), days
    )
    assert run.units_by_day.tolist() == [0.0, 0.0, 2.0]


# {"責務": "最小数量未満の買付を行わないことを確かめる", "処理": "最小数量を上回る時だけ買い、下回る時は現金のままにする", "引数": [], "戻り値": []}
def test_simulate_minimum_blocks_small_buy() -> None:
    opens = np.array([[100.0], [100.0]])
    closes = np.array([[100.0], [100.0]])
    target = np.array([0, 0])
    small = mr.simulate(
        opens, closes, target, 1000.0, np.array([0.0]), None, None, np.array([[15.0], [15.0]])
    )
    assert small.trades == 0
    assert small.equity.tolist() == [1000.0, 1000.0]
    assert small.invested_days == 0
    enough = mr.simulate(
        opens, closes, target, 1000.0, np.array([0.0]), None, None, np.array([[5.0], [5.0]])
    )
    assert enough.units_by_day.tolist() == [10.0, 10.0]
    assert enough.trades == 1


# {"責務": "共通の評価最終日が口座ごとの最後の日の最小になることを確かめる", "処理": "最後の日が1日違う2本の日の列で、小さい方を取ることを比べる", "引数": [], "戻り値": []}
def test_common_last_day_is_minimum() -> None:
    a = _days("2026-08-26", "2026-08-27")
    b = _days("2026-08-27", "2026-08-28")
    assert mr.common_last_day([a, b, a]) == int(_days("2026-08-27")[0])


# {"責務": "現金の区間の集計が共通の最終日より後の行を使わないことを確かめる", "処理": "最終日の後で価格が大きく下がる列を渡し、最終日までの手計算と比べる", "引数": [], "戻り値": []}
def test_cash_parts_stops_at_common_last_day() -> None:
    days = _days("2026-08-24", "2026-08-25", "2026-08-26", "2026-08-27", "2026-08-28")
    opens = np.array([[100.0], [90.0], [80.0], [50.0], [40.0]])
    closes = np.array([[100.0], [90.0], [80.0], [50.0], [40.0]])
    target = np.array([0, mr.CASH, mr.CASH, mr.CASH, mr.CASH])
    legs = [(days, opens, closes, target, None, None, None)]
    last = int(_days("2026-08-26")[0])
    parts = run.cash_parts(legs, ["指数"], int(days[0]), last)
    assert parts["指数"]["現金の区間"] == 1
    assert parts["指数"]["避けた下げの対数騰落の合計"] == pytest.approx(np.log(80 / 90))
    assert parts["指数"]["逃した上げの対数騰落の合計"] == 0.0


# {"責務": "落ち込みと年の円を確かめる", "処理": "元手からの下げを含む手計算と比べる", "引数": [], "戻り値": []}
def test_summary_drawdown_from_capital() -> None:
    days = _days("2025-01-01", "2025-07-01", "2026-01-01")
    out = mr.summarize(days, np.array([900.0, 1200.0, 1100.0]), 1000.0)
    assert out["合計の円"] == pytest.approx(100.0)
    assert out["最大の落ち込みの円"] == pytest.approx(100.0)
    assert out["最悪の日の円"] == pytest.approx(-100.0)
    assert out["年の円"] == pytest.approx(100.0, rel=0.01)
    r = np.array([-0.1, 1 / 3, -1 / 12])
    years = 366 / 365.25
    assert out["年率シャープ"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(3 / years))


# {"責務": "現金の区間と持った資産の騰落の分解を手計算と比べる", "処理": "降りて戻る1区間と期末まで待つ1区間、2資産の乗り換えを確かめる", "引数": [], "戻り値": []}
def test_decomposition() -> None:
    opens = np.array([100.0, 90.0, 80.0, 120.0])
    closes = np.array([95.0, 85.0, 100.0, 132.0])
    target = np.array([0, mr.CASH, 0, mr.CASH])
    assert mr.cash_episodes(opens, closes, target) == pytest.approx(
        [np.log(80 / 90), np.log(132 / 120)]
    )
    two_opens = np.column_stack((opens, opens))
    two_closes = np.column_stack((closes, closes))
    got = mr.held_log_returns(two_opens, two_closes, np.array([0, 1, 1, mr.CASH]))
    assert got[0] == pytest.approx(np.log(95 / 100) + np.log(90 / 95))
    assert got[1] == pytest.approx(
        np.log(85 / 90) + np.log(80 / 85) + np.log(100 / 80) + np.log(120 / 100)
    )


# {"責務": "半分を割る確率の端の値を確かめる", "処理": "上がるだけと大きく下がるだけの列で0と1になる", "引数": [], "戻り値": []}
def test_half_probability_bounds() -> None:
    assert mr.half_probability(np.full(100, 0.01), 10, 50, 1) == 0.0
    assert mr.half_probability(np.full(100, -0.02), 10, 50, 1) == 1.0
