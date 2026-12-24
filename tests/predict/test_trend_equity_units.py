"""流れの取引(株・ETF、1口座)の最小数量を分割の前の日だけ比で直す処理のテスト。

確かめること:
- 分割を知らなかった世界と知った後の世界で、分割より前の取引の円（代金・費用・損益）が一致する
- 株数は、分割より前に建てた取引だけ比の分多くなる(代金は同じ)
"""

from __future__ import annotations

import numpy as np

from fx_trader.predict.equity_units import min_unit_by_day
from fx_trader.predict.trend_duration import TrendConfig
from fx_trader.predict.trend_equity_trade import (
    SymbolBars,
    build_panel,
    simulate_book,
)

CFG = TrendConfig(lag=3, scale_window=10, horizon=5, rho=0.5, band=0.25, min_ref=2, cap=100)
START_DAY = 19000  # 任意の基準日（UTC の日の番号）


# {
#   "責務": {"test_split_inserted_keeps_yen": "分割を知った後も前の取引の円が変わらない"},
#   "処理": [
#     "調整済みの系列を作り、分割の前の価格を比の分だけ高くした世界を作る",
#     "分割より前の日だけに切り、両方の世界で流れの取引を作る",
#     "建てる日・決済の日・代金・費用・損益が一致し、株数は比の分だけ多いことを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_split_inserted_keeps_yen_before_split() -> None:
    rng = np.random.default_rng(11)
    n = 320
    steps = rng.normal(0.0, 0.012, n) + np.sin(np.arange(n) / 18.0) * 0.01
    adjusted = 100.0 * np.exp(np.cumsum(steps))
    open_adj = np.concatenate(([adjusted[0]], adjusted[:-1])) * np.exp(rng.normal(0, 0.002, n))
    days_all = np.arange(START_DAY, START_DAY + n, dtype=np.int64)
    split_at = 240
    ratio = 3.0
    split_day = int(days_all[split_at])
    raw_close = np.where(days_all < split_day, adjusted * ratio, adjusted)
    raw_open = np.where(days_all < split_day, open_adj * ratio, open_adj)
    cut = split_at
    unknown_world = {
        "A": SymbolBars(days=days_all[:cut], opens=raw_open[:cut], closes=raw_close[:cut])
    }
    known_world = {
        "A": SymbolBars(days=days_all[:cut], opens=open_adj[:cut], closes=adjusted[:cut])
    }
    fx = np.ones(cut)
    pot = 1_000_000.0
    before_panel = build_panel(unknown_world, CFG, min_ref=2, cost_bp=0.0)
    after_panel = build_panel(known_world, CFG, min_ref=2, cost_bp=0.0)
    before = simulate_book(before_panel, {"A": 1.0}, pot, fx, 0.002, start=0)
    units = min_unit_by_day(days_all[:cut], 1.0, [(split_day, ratio)])
    after = simulate_book(after_panel, {"A": units}, pot, fx, 0.002, start=0)
    assert len(before) == len(after) and len(before) > 0
    for b, a in zip(before, after, strict=True):
        assert (b.symbol, b.entry, b.exit) == (a.symbol, a.entry, a.exit)
        assert np.isclose(b.notional_jpy, a.notional_jpy)
        assert np.isclose(b.gross_jpy, a.gross_jpy)
        assert np.isclose(b.cost_jpy, a.cost_jpy)
        assert np.isclose(b.net_jpy, a.net_jpy)
        # 建てる日が分割より前の取引は、株数が比の分多い
        expected = b.shares * (ratio if b.entry < split_at else 1.0)
        assert np.isclose(a.shares, expected)
