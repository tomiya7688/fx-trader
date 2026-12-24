"""株・ETFの日足の取引（費用の門、版1）の部品のテスト。

確かめること:
- 判断日 t の取引は、t より後の足（寄値・終値）を書き換えても変わらない
- 単元の代金が元手に届かない時は建てず、件数を数える
- 1口座では同時に建てるのは1銘柄まで。建玉は元手を超えない
- 帰無（ずらした取引）は銘柄・保有を保ち、決済の日がずれる
- 買って持つだけの損益の合計は、株数 ×（最後の終値 − 開始の寄値）− 費用に等しい
"""

from __future__ import annotations

import numpy as np

from fx_trader.predict.trend_duration import TrendConfig
from fx_trader.predict.trend_equity_trade import (
    SymbolBars,
    build_panel,
    buy_and_hold_daily,
    shifted_book,
    simulate_book,
)

CFG = TrendConfig(lag=3, scale_window=10, horizon=5, rho=0.5, band=0.25, min_ref=2, cap=100)
N = 320
START_DAY = 19000  # 任意の基準日（UTC の日の番号）


def _bars(seed: int, n: int = N) -> SymbolBars:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.01, n) + np.sin(np.arange(n) / 20.0) * 0.008
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1])) * np.exp(rng.normal(0, 0.002, n))
    days = np.arange(START_DAY, START_DAY + n, dtype=np.int64)
    return SymbolBars(days=days, opens=open_, closes=close)


def _panel(bars_by_sym: dict[str, SymbolBars]):
    return build_panel(bars_by_sym, CFG, min_ref=2, cost_bp=0.0)


def _fx(n: int = N) -> np.ndarray:
    return np.ones(n)


# {
#   "責務": {"test_decisions_ignore_later_bars": "判断日より後の足を書き換えても、それまでに建てた取引は変わらない"},
#   "処理": [
#     "元の系列で取引を作り、判断の位置 cut より後（cut+2 以降）の寄値と終値を書き換える",
#     "書き換えた系列で取引を作り、建てた位置が cut+1 以前の取引が同じか比べる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_decisions_ignore_later_bars() -> None:
    bars = {"A": _bars(1), "B": _bars(2)}
    lot = {"A": 1.0, "B": 1.0}
    base = simulate_book(_panel(bars), lot, 1e9, _fx(), 0.0005, start=0)
    assert len(base) >= 3, "比べるための取引が少なすぎます"
    cut = base[len(base) // 2].entry
    changed = {}
    for s, b in bars.items():
        rng = np.random.default_rng(99)
        op = b.opens.copy()
        cl = b.closes.copy()
        op[cut + 2 :] *= np.exp(rng.normal(0, 0.05, len(op) - cut - 2))
        cl[cut + 2 :] *= np.exp(rng.normal(0, 0.05, len(cl) - cut - 2))
        changed[s] = SymbolBars(days=b.days, opens=op, closes=cl)
    alt = simulate_book(_panel(changed), lot, 1e9, _fx(), 0.0005, start=0)
    before = [(t.symbol, t.entry, t.exit, t.shares) for t in base if t.entry <= cut + 1]
    after = [(t.symbol, t.entry, t.exit, t.shares) for t in alt if t.entry <= cut + 1]
    assert before == after


# {
#   "責務": {"test_unaffordable_lot_is_not_traded": "単元の代金が元手に届かない時は建てず、件数を数える"},
#   "処理": ["単元を元手より大きくして取引を作り、取引が無く、単元が買えない件数が正であることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_unaffordable_lot_is_not_traded() -> None:
    bars = {"A": _bars(3)}
    stats: dict = {}
    trades = simulate_book(_panel(bars), {"A": 1.0}, 1.0, _fx(), 0.0005, start=0, stats=stats)
    assert trades == []
    assert stats.get("単元が買えない", 0) > 0


# {
#   "責務": {"test_one_position_and_no_leverage": "1口座では同時に1銘柄まで、建玉は元手を超えない"},
#   "処理": [
#     "2銘柄で取引を作り、次の建ては前の決済の日より後であることを確かめる",
#     "どの取引の建玉も元手以下であることを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_one_position_and_no_leverage() -> None:
    bars = {"A": _bars(4), "B": _bars(5)}
    pot = 1000.0
    trades = simulate_book(_panel(bars), {"A": 1.0, "B": 1.0}, pot, _fx(), 0.0005, start=0)
    assert len(trades) >= 2
    for prev, nxt in zip(trades, trades[1:], strict=False):
        assert nxt.entry > prev.exit
    assert all(t.notional_jpy <= pot + 1e-9 for t in trades)


# {
#   "責務": {"test_shifted_keeps_symbol_and_hold": "帰無は銘柄と保有を保ち、建てと決済の日を同じ数だけずらす"},
#   "処理": ["取引を5日ずらし、銘柄・保有・日の差が元と同じで、位置が5日ずれていることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_shifted_keeps_symbol_and_hold() -> None:
    bars = {"A": _bars(6)}
    panel = _panel(bars)
    trades = simulate_book(panel, {"A": 1.0}, 1e9, _fx(), 0.0005, start=0)
    assert trades
    moved, dropped = shifted_book(trades, panel, {"A": 1.0}, 1e9, _fx(), 0.0005, shift=5)
    assert len(moved) + dropped == len(trades)
    by_entry = {t.entry: t for t in trades}
    for mv in moved:
        tr = by_entry[mv.entry - 5]
        assert mv.symbol == tr.symbol
        assert mv.hold == tr.hold
        assert mv.exit == tr.exit + 5


# {
#   "責務": {"test_buy_and_hold_total": "買って持つだけの損益の合計は、株数×（最後の終値−開始の寄値）−費用に等しい"},
#   "処理": ["1銘柄・元手1000円・単元1株で買い、日ごとの損益の合計を、式の値と比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_buy_and_hold_total() -> None:
    bars = {"A": _bars(7)}
    panel = _panel(bars)
    start = 10
    rt = 0.001
    daily = buy_and_hold_daily(panel, {"A": 1.0}, 1000.0, _fx(), rt, start)
    open_s = panel.opens["A"][start]
    shares = int(np.floor(1000.0 / open_s))
    expected = shares * (panel.closes["A"][-1] - open_s) - shares * open_s * rt
    assert np.isclose(daily.sum(), expected, rtol=1e-9)
