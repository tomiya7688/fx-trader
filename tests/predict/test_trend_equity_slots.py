"""株・ETFの日足の取引（版2: 枠と1株単位）の部品のテスト。

確かめること:
- 同時に持つ取引は枠の数を超えず、1枠の代金（元手÷枠数）を超えて建てない
- 同じ銘柄を同時に2枠で持たない
- 株数は1株単位の整数で、建玉は株数 × 寄値 × 為替に等しい
- 判断日 t の取引は、t より後の足を書き換えても変わらない
- 買って持つだけは、全銘柄を元手の等配分で1株単位に買い、最後の終値で評価する
"""

from __future__ import annotations

import numpy as np

from fx_trader.predict.trend_duration import TrendConfig
from fx_trader.predict.trend_equity_trade import (
    SymbolBars,
    build_panel,
    buy_and_hold_equal_daily,
    simulate_book_slots,
)

CFG = TrendConfig(lag=3, scale_window=10, horizon=5, rho=0.5, band=0.25, min_ref=2, cap=100)
N = 320
START_DAY = 19000


def _bars(seed: int, n: int = N) -> SymbolBars:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.01, n) + np.sin(np.arange(n) / 20.0) * 0.008
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1])) * np.exp(rng.normal(0, 0.002, n))
    days = np.arange(START_DAY, START_DAY + n, dtype=np.int64)
    return SymbolBars(days=days, opens=open_, closes=close)


def _panel(bars_by_sym: dict[str, SymbolBars]):
    return build_panel(bars_by_sym, CFG, min_ref=2, cost_bp=0.0)


# {
#   "責務": {"test_slots_capacity_and_no_duplicate": "同時の取引は枠数を超えず、同じ銘柄は同時に1つだけ持つ"},
#   "処理": [
#     "3銘柄・2枠・元手10万円で取引を作る",
#     "各取引の期間が重なる時点で、同時の件数が2以下、同じ銘柄が重ならないことを確かめる",
#     "各取引の建玉が1枠の代金（5万円）以下であることを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_slots_capacity_and_no_duplicate() -> None:
    bars = {"A": _bars(11), "B": _bars(12), "C": _bars(13)}
    pot, slots = 100000.0, 2
    trades = simulate_book_slots(_panel(bars), pot, slots, np.ones(N), 0.0005, start=0, unit=1)
    assert len(trades) >= 3, "比べるための取引が少なすぎます"
    for t in range(N):
        live = [tr for tr in trades if tr.entry - 1 <= t < tr.exit]
        assert len(live) <= slots
        syms = [tr.symbol for tr in live]
        assert len(syms) == len(set(syms))
    slot_pot = pot / slots
    assert all(tr.notional_jpy <= slot_pot + 1e-9 for tr in trades)


# {
#   "責務": {"test_shares_are_whole_units": "株数は1株単位の整数で、建玉は株数×寄値×為替に等しい"},
#   "処理": ["1株単位で取引を作り、株数が整数で、建玉の式と一致することを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_shares_are_whole_units() -> None:
    bars = {"A": _bars(14)}
    panel = _panel(bars)
    trades = simulate_book_slots(panel, 20000.0, 1, np.ones(N), 0.0005, start=0, unit=1)
    assert trades
    for tr in trades:
        assert float(tr.shares).is_integer() and tr.shares >= 1
        assert np.isclose(tr.notional_jpy, tr.shares * panel.opens["A"][tr.entry])


# {
#   "責務": {"test_decisions_ignore_later_bars_slots": "枠の版でも、判断日より後の足を書き換えても、それまでの取引は変わらない"},
#   "処理": [
#     "元の系列で取引を作り、中央の建ての位置 cut を決める",
#     "cut+2 以降の寄値と終値を書き換え、建ての位置が cut+1 以前の取引が同じか比べる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_decisions_ignore_later_bars_slots() -> None:
    bars = {"A": _bars(15), "B": _bars(16)}
    base = simulate_book_slots(_panel(bars), 100000.0, 5, np.ones(N), 0.0005, start=0, unit=1)
    assert len(base) >= 3
    cut = base[len(base) // 2].entry
    changed = {}
    for s, b in bars.items():
        rng = np.random.default_rng(77)
        op = b.opens.copy()
        cl = b.closes.copy()
        op[cut + 2 :] *= np.exp(rng.normal(0, 0.05, len(op) - cut - 2))
        cl[cut + 2 :] *= np.exp(rng.normal(0, 0.05, len(cl) - cut - 2))
        changed[s] = SymbolBars(days=b.days, opens=op, closes=cl)
    alt = simulate_book_slots(_panel(changed), 100000.0, 5, np.ones(N), 0.0005, start=0, unit=1)
    before = [(t.symbol, t.entry, t.shares) for t in base if t.entry <= cut + 1]
    after = [(t.symbol, t.entry, t.shares) for t in alt if t.entry <= cut + 1]
    assert before == after


# {
#   "責務": {"test_buy_and_hold_equal_units": "買って持つだけは全銘柄を元手の等配分で1株単位に買い、最後の終値で評価する"},
#   "処理": [
#     "2銘柄・元手10万円で、各銘柄の株数を等配分の式で求める",
#     "日ごとの損益の合計が、株数×（最後の終値−開始の寄値）の和から費用を引いた値に等しいことを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_buy_and_hold_equal_units() -> None:
    bars = {"A": _bars(17), "B": _bars(18)}
    panel = _panel(bars)
    start, rt, pot = 10, 0.001, 100000.0
    daily = buy_and_hold_equal_daily(panel, pot, np.ones(N), rt, start, unit=1)
    alloc = pot / 2
    expected = 0.0
    for s in bars:
        open_s = panel.opens[s][start]
        shares = int(np.floor(alloc / open_s))
        expected += shares * (panel.closes[s][-1] - open_s) - shares * open_s * rt
    assert np.isclose(daily.sum(), expected, rtol=1e-9)
