import datetime as dt
import json
import math

import numpy as np
import pytest

from fx_trader.predict.carry_forward import (
    Ledger,
    confirmed_vix,
    decide,
    input_problem,
    rate_ages,
    rate_diff_on,
    run_forward,
    summarize,
    swap_between,
    update,
)
from fx_trader.sources.gmo_swaps import SwapRow

DAY = dt.date(2026, 6, 1)


def _vix(n=400, last=None):
    dates = [DAY - dt.timedelta(days=n - i) for i in range(n)]
    values = list(np.linspace(10, 30, n) % 17 + 10)
    if last is not None:
        values[-1] = last
    return dates, values


def test_decide_ignores_future_values():
    dates, values = _vix()
    base = decide(DAY, dates, values, 0.07)
    # その日以後のVIXを足したり変えたりしても判断は変わらない
    later = [DAY + dt.timedelta(days=i) for i in range(5)]
    for extra in ([1000.0] * 5, [0.0] * 5):
        assert decide(DAY, dates + later, values + extra, 0.07) == base


def test_decide_rules():
    dates, values = _vix(last=11.0)
    assert decide(DAY, dates, values, 0.07)[0] is True
    assert decide(DAY, dates, values, 0.02)[0] is False
    assert decide(DAY, dates, values, None)[0] is False
    high_dates, high = _vix(last=50.0)
    hold, reason = decide(DAY, high_dates, high, 0.07)
    assert hold is False and "VIX高" in reason
    assert decide(DAY, dates[-50:], values[-50:], 0.07)[0] is False


def test_no_double_record(tmp_path):
    path = tmp_path / "l.csv"
    row, added = update(path, DAY, (True, "a"), 8.0, None, None)
    assert added
    again, added2 = update(path, DAY, (False, "b"), 9.0, None, None)
    assert not added2 and again == row
    assert len(Ledger(path).rows) == 1 and Ledger(path).rows[0].reason == "a"


def test_switch_cost_and_swap_days(tmp_path):
    path = tmp_path / "l.csv"
    # 持ち始め: 費用の半分(2bp)だけ
    first, _ = update(path, DAY, (True, "a"), 8.0, None, None, capital_yen=100_000)
    assert first.pnl_yen == pytest.approx(-20.0)
    # 持ち続け: 価格の変化とスワップ(3日分)。建玉は 100000/8 = 12500 通貨
    swap = SwapRow("MXN_JPY", DAY, 60.0, -80.0, 3)
    second, _ = update(path, DAY + dt.timedelta(days=1), (True, "b"), 8.08, None, swap)
    assert second.swap_days == 3 and second.swap_jpy_per_10k == 60.0
    assert second.pnl_yen == pytest.approx(12_500 * 0.08 + 60.0 * 1.25)
    assert second.pnl_rate == pytest.approx(second.pnl_yen / 100_000)
    # 手じまい: 前の日の保有の損益から費用の半分を引く
    third, _ = update(path, DAY + dt.timedelta(days=2), (False, "c"), 8.08, None, None)
    assert third.pnl_yen == pytest.approx(-20.0)
    # 持たない日が続く: 損益なし
    fourth, _ = update(path, DAY + dt.timedelta(days=3), (False, "d"), 7.0, None, swap)
    assert fourth.pnl_yen == 0.0 and fourth.swap_days == 0


def test_swap_between_sums_days():
    rows = [
        SwapRow("MXN_JPY", DAY, 20.0, -30.0, 1),
        SwapRow("MXN_JPY", DAY + dt.timedelta(days=1), 60.0, -90.0, 3),
        SwapRow("ZAR_JPY", DAY, 5.0, -9.0, 1),
    ]
    got = swap_between(rows, DAY, DAY + dt.timedelta(days=2))
    assert got.buy == 80.0 and got.days == 4
    assert swap_between(rows, DAY + dt.timedelta(days=5), DAY + dt.timedelta(days=6)) is None


def test_summarize(tmp_path):
    path = tmp_path / "l.csv"
    update(path, DAY, (True, "a"), 8.0, None, None)
    update(path, DAY + dt.timedelta(days=1), (True, "b"), 8.4, None, None)
    update(path, DAY + dt.timedelta(days=2), (True, "c"), 7.6, None, None)
    update(path, DAY + dt.timedelta(days=3), (False, "d"), 7.6, None, None)
    update(path, DAY + dt.timedelta(days=4), (False, "e"), 9.0, None, None)
    s = summarize(Ledger(path))
    assert s["days"] == 5 and s["held_days"] == 3
    # 損益のある日: 持ち始め、2日の保有、手じまい
    assert s["pnl_days"] == 4
    assert s["day_win"] == pytest.approx(0.25)
    # 建玉は毎日、元手÷前の価格に戻す(日の変化率×元手)
    down = 100_000 * (7.6 / 8.4 - 1)
    assert s["total_yen"] == pytest.approx(-20 + 5000 + down - 20)
    assert s["worst_day"] == pytest.approx(down / 100_000)
    assert s["max_drawdown_yen"] == pytest.approx(-down + 20)


def test_rate_diff_uses_previous_month():
    rates = {
        "MXN": ([dt.date(2026, 4, 1), dt.date(2026, 5, 1)], np.array([8.0, 7.0])),
        "JPY": ([dt.date(2026, 4, 1), dt.date(2026, 5, 1)], np.array([0.5, 0.5])),
    }
    # 5月の値は6月から使える
    assert rate_diff_on(rates, dt.date(2026, 5, 20)) == pytest.approx(0.075)
    assert rate_diff_on(rates, DAY) == pytest.approx(0.065)
    assert rate_diff_on({"MXN": rates["MXN"]}, DAY) is None


def _now(day):
    return int(dt.datetime(day.year, day.month, day.day, 8, tzinfo=dt.UTC).timestamp() * 1000)


def test_run_forward_without_network(tmp_path):
    path = tmp_path / "l.csv"
    dates, values = _vix(last=11.0)
    rates = {
        "MXN": ([dt.date(2026, 4, 1)], np.array([8.0])),
        "JPY": ([dt.date(2026, 4, 1)], np.array([0.5])),
    }
    calls = []

    def get(url):
        calls.append(url)
        data = [
            {"swapDate": 20260601, "swapBuy": "60", "swapSell": "-90", "swapDays": 1},
        ]
        return json.dumps({"status": 0, "data": data}).encode()

    out = []
    # 価格が無ければ記録しない
    assert run_forward(path, _now(DAY), None, (dates, values), rates, get, echo=out.append) == 1
    assert not path.exists()
    assert run_forward(path, _now(DAY), 8.0, (dates, values), rates, get, echo=out.append) == 0
    assert calls == []
    nxt = DAY + dt.timedelta(days=1)
    assert run_forward(path, _now(nxt), 8.0, (dates, values), rates, get, echo=out.append) == 0
    assert len(calls) == 1
    row = Ledger(path).get(nxt)
    assert row.swap_days == 1 and row.pnl_yen == pytest.approx(60 * 1.25)
    # 同じ日の2回目は変えない、乾いた実行は書かない
    assert run_forward(path, _now(nxt), 9.0, (dates, values), rates, get, echo=out.append) == 0
    assert Ledger(path).get(nxt) == row
    later = DAY + dt.timedelta(days=2)
    run_forward(path, _now(later), 8.0, (dates, values), rates, get, dry_run=True, echo=out.append)
    assert Ledger(path).get(later) is None


def _rates(month=dt.date(2026, 4, 1)):
    return {"MXN": ([month], np.array([8.0])), "JPY": ([month], np.array([0.5]))}


def test_input_problem_refuses_missing_or_stale():
    dates, values = _vix(last=11.0)
    now = _now(DAY)
    assert input_problem(DAY, now, (dates, values), _rates()) is None
    assert "VIX" in input_problem(DAY, now, ([], []), _rates())
    assert "VIXの履歴不足" in input_problem(DAY, now, (dates[-50:], values[-50:]), _rates())
    assert "VIXが古い" in input_problem(DAY, now, (dates[:-6], values[:-6]), _rates())
    assert "金利差" in input_problem(DAY, now, (dates, values), {})
    assert "古い金利" in input_problem(DAY, now, (dates, values), _rates(dt.date(2025, 11, 1)))


def test_confirmed_vix_drops_unfinished_session():
    dates, values = _vix(last=11.0)
    # 米国の引け(21:15 UTC)の前には、その日の足を使わない
    early = int(dt.datetime(2026, 5, 31, 20, tzinfo=dt.UTC).timestamp() * 1000)
    late = int(dt.datetime(2026, 5, 31, 22, tzinfo=dt.UTC).timestamp() * 1000)
    assert confirmed_vix((dates, values), early)[0][-1] == dt.date(2026, 5, 30)
    assert confirmed_vix((dates, values), late)[0][-1] == dt.date(2026, 5, 31)


def test_run_forward_does_not_record_bad_inputs(tmp_path):
    path = tmp_path / "l.csv"
    dates, values = _vix(last=11.0)
    out = []
    assert run_forward(path, _now(DAY), 8.0, ([], []), _rates(), None, echo=out.append) == 1
    assert run_forward(path, _now(DAY), 8.0, (dates, values), {}, None, echo=out.append) == 1
    assert not path.exists()
    assert "記録しません" in out[-1]


def test_run_forward_skips_closed_market(tmp_path):
    path = tmp_path / "l.csv"
    dates, values = _vix(last=11.0)
    out = []
    code = run_forward(
        path, _now(DAY), None, (dates, values), _rates(), None, echo=out.append, market_open=False
    )
    assert code == 0 and not path.exists()
    assert "休場" in out[-1]


def test_run_forward_waits_for_rollover(tmp_path):
    path = tmp_path / "l.csv"
    dates, values = _vix(last=11.0)
    early = int(dt.datetime(2026, 5, 31, 22, 30, tzinfo=dt.UTC).timestamp() * 1000)  # 7時半
    out = []
    assert run_forward(path, early, 8.0, (dates, values), _rates(), None, echo=out.append) == 0
    assert not path.exists() and "付与の前" in out[-1]


def test_run_forward_waits_for_swap_rows(tmp_path):
    path = tmp_path / "l.csv"
    dates, values = _vix(last=11.0)
    update(path, DAY, (True, "a"), 8.0, None, None)

    def empty(url):
        return json.dumps({"status": 0, "data": []}).encode()

    nxt = DAY + dt.timedelta(days=1)
    out = []
    assert run_forward(path, _now(nxt), 8.0, (dates, values), _rates(), empty, echo=out.append) == 1
    assert Ledger(path).get(nxt) is None
    assert "スワップ" in out[-1]


# 判断の日(2026-12-25)の金利の最後の月と経過日数を、記録の表示と古さの検査で使う
JUDGE_DAY = dt.date(2026, 12, 25)


def _judge_vix(n=400):
    dates = [JUDGE_DAY - dt.timedelta(days=n - i) for i in range(n)]
    values = [float(v) for v in np.linspace(10, 30, n) % 17 + 10]
    return dates, values


def test_rate_ages_uses_only_months_before_the_day():
    # 当月(2026-12-01)と今日より後の月は使わず、使った月の最後の日付と経過日数を返す
    rates = {
        "MXN": ([dt.date(2026, 10, 1), dt.date(2026, 12, 1)], np.array([7.0, 7.1])),
        "JPY": ([dt.date(2026, 9, 1), dt.date(2027, 1, 1)], np.array([0.5, 0.6])),
    }
    assert rate_ages(rates, JUDGE_DAY) == {
        "MXN": (dt.date(2026, 10, 1), 85),
        "JPY": (dt.date(2026, 9, 1), 115),
    }


def test_run_forward_shows_rate_ages_when_recorded(tmp_path):
    path = tmp_path / "l.csv"
    rates = {
        "MXN": ([dt.date(2026, 10, 1), dt.date(2026, 12, 1)], np.array([7.0, 7.1])),
        "JPY": ([dt.date(2026, 9, 1)], np.array([0.5])),
    }
    out = []
    code = run_forward(path, _now(JUDGE_DAY), 8.0, _judge_vix(), rates, None, echo=out.append)
    assert code == 0
    text = "\n".join(out)
    assert "MXN 2026-10-01(85日前)" in text
    assert "JPY 2026-09-01(115日前)" in text
    assert "古い金利" not in text
    # 表示は最後の3行に残る(daily_forward の記録は末尾3行を保存する)
    assert "金利 MXN" in out[-2]


def test_run_forward_refuses_stale_rate_at_limit(tmp_path):
    # 183日は許容、184日は「古い金利」として記録しない
    ok_path, stale_path = tmp_path / "ok.csv", tmp_path / "stale.csv"
    ok_day = JUDGE_DAY - dt.timedelta(days=183)
    stale_day = JUDGE_DAY - dt.timedelta(days=184)
    out = []
    ok = {"MXN": ([ok_day], np.array([7.0])), "JPY": ([ok_day], np.array([0.5]))}
    assert run_forward(ok_path, _now(JUDGE_DAY), 8.0, _judge_vix(), ok, None, echo=out.append) == 0
    stale = {"MXN": ([stale_day], np.array([7.0])), "JPY": ([ok_day], np.array([0.5]))}
    assert (
        run_forward(stale_path, _now(JUDGE_DAY), 8.0, _judge_vix(), stale, None, echo=out.append)
        == 1
    )
    assert not stale_path.exists()
    assert "古い金利" in out[-1] and "MXN" in out[-1] and "記録しません" in out[-1]


def test_ledger_header_stays_eight_columns(tmp_path):
    # 台帳の列は増やさない(本番の8列の台帳を読めなくしないため)
    path = tmp_path / "l.csv"
    update(path, DAY, (True, "a"), 8.0, None, None)
    assert path.read_text(encoding="utf-8").splitlines()[0] == (
        "day,hold,reason,price_jpy,swap_jpy_per_10k,swap_days,pnl_rate,pnl_yen"
    )


# {
#   "責務": {
#     "test_run_forward_ignores_non_finite_outside_used_days":
#       "記録に使わない日の非有限なスワップで、その日の記録を止めない"
#   },
#   "処理": ["前の日の行は正常、判断の日の行をNaNにした表で記録し、記録されることを確かめる"],
#   "引数": {"tmp_path": "一時の台帳の保存先"},
#   "戻り値": []
# }
def test_run_forward_ignores_non_finite_outside_used_days(tmp_path):
    path = tmp_path / "l.csv"
    dates, values = _vix(last=11.0)
    update(path, DAY, (True, "a"), 8.0, None, None)
    nxt = DAY + dt.timedelta(days=1)

    def body(url):
        rows = [
            {
                "swapDate": int(DAY.strftime("%Y%m%d")),
                "swapSell": "-1",
                "swapBuy": "2",
                "swapDays": 1,
            },
            {
                "swapDate": int(nxt.strftime("%Y%m%d")),
                "swapSell": "-1",
                "swapBuy": "nan",
                "swapDays": 1,
            },
        ]
        return json.dumps({"status": 0, "data": rows}).encode()

    out = []
    assert run_forward(path, _now(nxt), 8.0, (dates, values), _rates(), body, echo=out.append) == 0
    assert Ledger(path).get(nxt) is not None


# {
#   "責務": {
#     "test_run_forward_accepts_non_finite_sell_on_used_day":
#       "台帳が使わない売りがNaNでも記録し、NaNを台帳に書かない"
#   },
#   "処理": [
#     "使う日の買いは有限、売りだけNaNの行を置いて記録し、0を返すことを確かめる",
#     "記録の買いと損益は有限で、台帳の本文にnanが無いことを確かめる"
#   ],
#   "引数": {"tmp_path": "一時の台帳の保存先"},
#   "戻り値": []
# }
def test_run_forward_accepts_non_finite_sell_on_used_day(tmp_path):
    path = tmp_path / "l.csv"
    dates, values = _vix(last=11.0)
    update(path, DAY, (True, "a"), 8.0, None, None)
    nxt = DAY + dt.timedelta(days=1)

    def body(url):
        rows = [
            {
                "swapDate": int(DAY.strftime("%Y%m%d")),
                "swapSell": "nan",
                "swapBuy": "2",
                "swapDays": 1,
            },
        ]
        return json.dumps({"status": 0, "data": rows}).encode()

    out = []
    assert run_forward(path, _now(nxt), 8.0, (dates, values), _rates(), body, echo=out.append) == 0
    row = Ledger(path).get(nxt)
    assert row is not None and row.swap_jpy_per_10k == 2.0
    assert math.isfinite(row.pnl_yen)
    assert "nan" not in path.read_text(encoding="utf-8").lower()


# {
#   "責務": {"test_update_refuses_non_finite_result": "有限でない結果を書かず止まることを確かめる"},
#   "処理": [
#     "前の日に持った行を作る",
#     "前の価格が極小(建玉の数が無限大になる有限値)、または今の価格が無限大の日を加える",
#     "ValueErrorを確かめ、台帳のファイルが変わらないことを確かめる"
#   ],
#   "引数": {"tmp_path": "一時の台帳", "price_prev": "前の日の価格", "price_today": "今の価格"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("price_today", "price_prev"),
    [(8.0, 1e-310), (float("inf"), 8.0)],
)
def test_update_refuses_non_finite_result(tmp_path, price_today, price_prev):
    path = tmp_path / "l.csv"
    update(path, DAY, (True, "a"), 8.0, None, None)
    before = path.read_bytes()
    nxt = DAY + dt.timedelta(days=1)
    with pytest.raises(ValueError):
        update(path, nxt, (True, "b"), price_today, price_prev, None)
    assert path.read_bytes() == before
    assert Ledger(path).get(nxt) is None
