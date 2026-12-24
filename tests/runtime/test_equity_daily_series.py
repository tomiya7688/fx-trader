# 株・ETFの日足の円の列のテスト: 後の足の変更で前の日は変わらず、費用が引かれ、建てられない日は0円
import tomllib
from pathlib import Path

import numpy as np
import pytest

from fx_trader.runtime.equity_daily_series import (
    CUTOFF_DAY,
    EquityDays,
    daily_rows,
    round_trip_cost,
    trade_yen,
)

ROOT = Path(__file__).resolve().parents[2]
JP = {
    "fee_per_side": 0.0005,
    "fx_per_side": 0.0,
    "spread_rate": 0.0003,
    "lot": 100,
    "currency": "JPY",
}


# {
#   "責務": {"_days": "連続する営業日の文字列を作る"},
#   "処理": ["2026-01-05から、日付を1日ずつ増やす。テスト用の簡単な並び"],
#   "引数": {"count": "日数"},
#   "戻り値": {"days": "日付の一覧"}
# }
def _days(count: int) -> tuple[str, ...]:
    import datetime as dt

    start = dt.date(2026, 1, 5)
    return tuple((start + dt.timedelta(days=i)).isoformat() for i in range(count))


# {
#   "責務": {"_series": "テスト用の1銘柄の日足を作る"},
#   "処理": ["寄値を100円、終値を寄値より上の値にし、予想の確率と荒さを与える"],
#   "引数": {
#     "count": "日数", "prob": "各日の予想の確率", "magnitude": "各日の荒さ",
#     "close_step": "終値の差"
#   },
#   "戻り値": {"series": "テスト用の銘柄の系列"}
# }
def _series(
    count: int, prob: float = 0.8, magnitude: float = 0.02, close_step: float = 1.0
) -> EquityDays:
    opens = np.full(count, 100.0)
    closes = opens + close_step
    return EquityDays(
        days=_days(count),
        opens=opens,
        closes=closes,
        prob=np.full(count, prob),
        magnitude=np.full(count, magnitude),
    )


# {
#   "責務": {
#     "test_round_trip_cost_comes_from_config": "往復の費用は設定の[equity_daily.markets.jp]から"
#   },
#   "処理": ["設定を読み、片道の手数料×2とスプレッドの和と一致することを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_round_trip_cost_comes_from_config():
    with (ROOT / "config" / "scoreboard.toml").open("rb") as file:
        market = tomllib.load(file)["equity_daily"]["markets"]["jp"]
    assert round_trip_cost(market) == pytest.approx(2 * 0.0005 + 2 * 0.0 + 0.0003)


# {
#   "責務": {"test_trade_pays_the_round_trip_cost": "約定の円は、値動きの損益から費用を引いた値"},
#   "処理": ["単元で買える数量を求め、費用を引いた円と、費用を引く前の円を比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_trade_pays_the_round_trip_cost():
    net = trade_yen(JP, open_px=100.0, close_px=110.0, alloc_jpy=100_000.0, fx_in=1.0, fx_out=1.0)
    # 1単元(100株)は1万円。10万円の割り当てで10単元買い、代金は10万円
    notional = 10 * 100 * 100.0
    gross = 10 * 100 * (110.0 - 100.0)
    assert net == pytest.approx(gross - notional * round_trip_cost(JP))


# {
#   "責務": {"test_unaffordable_day_is_zero": "1単元も買えない日は0円で、取引は数えない"},
#   "処理": ["割り当てが1単元の代金より小さい時、trade_yenはNoneを返し、日の行は0円になる"],
#   "引数": [],
#   "戻り値": []
# }
def test_unaffordable_day_is_zero():
    assert trade_yen(JP, 100.0, 110.0, alloc_jpy=5_000.0, fx_in=1.0, fx_out=1.0) is None
    series = _series(40)
    rows = dict(daily_rows(JP, {"7203.T": series}, capital=5_000.0))
    assert rows
    assert set(rows.values()) == {0.0}


# {
#   "責務": {"test_later_bars_do_not_change_earlier_rows": "後の足で前の日の円は変わらない"},
#   "処理": ["元の列の行を取り、後半の終値を大きく変えた列の行と、CUTOFFより前の日を比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_later_bars_do_not_change_earlier_rows():
    base = _series(60)
    changed = _series(60)
    changed.closes[30:] += 50.0
    before = dict(daily_rows(JP, {"7203.T": base}, capital=100_000.0))
    after = dict(daily_rows(JP, {"7203.T": changed}, capital=100_000.0))
    earlier = [day for day in before if day < base.days[30]]
    assert earlier
    for day in earlier:
        assert after[day] == pytest.approx(before[day])


# {
#   "責務": {"test_bars_from_cutoff_are_not_read": "保留期間の始め以降の日は行を作らない"},
#   "処理": ["CUTOFF_DAY より後の日を含む系列を作り、行の日付がすべて手前であると確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_bars_from_cutoff_are_not_read():
    import datetime as dt

    start = dt.date.fromisoformat(CUTOFF_DAY) - dt.timedelta(days=20)
    days = tuple((start + dt.timedelta(days=i)).isoformat() for i in range(40))
    series = EquityDays(
        days=days,
        opens=np.full(40, 100.0),
        closes=np.full(40, 101.0),
        prob=np.full(40, 0.9),
        magnitude=np.full(40, 0.02),
    )
    rows = daily_rows(JP, {"7203.T": series}, capital=100_000.0)
    assert rows
    assert all(day < CUTOFF_DAY for day, _ in rows)


# {
#   "責務": {"test_signal_needs_probability_and_size": "規則を満たさない日は建てず、行は0円"},
#   "処理": ["確率が0.5以下の系列を作り、取引の損益が全部0であることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_signal_needs_probability_and_size():
    rows = daily_rows(JP, {"7203.T": _series(40, prob=0.5)}, capital=100_000.0)
    assert rows
    assert {yen for _, yen in rows} == {0.0}


# {
#   "責務": {"test_usd_market_needs_a_rate": "米ドル建ては円換算の関数がなければ断る"},
#   "処理": ["USDの設定で換算の関数なしに呼び、ValueErrorになることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_usd_market_needs_a_rate():
    us = dict(JP, currency="USD", fx_per_side=0.0017, fee_per_side=0.00495, lot=1)
    with pytest.raises(ValueError, match="円換算"):
        daily_rows(us, {"SPY": _series(40)}, capital=100_000.0)
