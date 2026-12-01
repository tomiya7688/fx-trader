# ruff: noqa: E501
# 週末ギャップ判断のテスト: 既知の関係(ギャップ=0.5X、未解消分の再開後の戻り)で向きと損益が合うこと、未来を使わないこと
import numpy as np

from fx_trader.analysis import token_basis as tb
from fx_trader.strategies.weekend_gap import GapSettings, WeekendGapDecider


def test_learns_beta_and_trades_residual() -> None:
    rng = np.random.default_rng(3)
    d = WeekendGapDecider(GapSettings(min_n=20, thr_bp=1.0, cost_bp=0.0))
    nets = []
    for _ in range(300):
        x = rng.normal(0, 30)
        gap = 0.5 * x + rng.normal(0, 5)
        post = 0.5 * (0.5 * x - gap)  # 未解消分の半分が再開後に埋まる
        dec = d.decide(x, gap)
        n = d.settle(x, gap, dec, post)
        if n is not None:
            nets.append(n)
    assert len(nets) > 200 and np.mean(nets) > 0.5


def test_no_trade_before_min_n_and_matches_expanding_forecast() -> None:
    d = WeekendGapDecider(GapSettings(min_n=5, thr_bp=0.0))
    xs = [10.0, -5.0, 8.0, 3.0, -2.0, 7.0, 4.0]
    gs = [4.0, -2.0, 4.5, 1.0, -1.0, 3.0, 2.5]
    preds = []
    for x, g in zip(xs, gs, strict=True):
        dec = d.decide(x, g)
        preds.append(dec.beta * x if dec.side != 0 or np.isfinite(dec.beta) else np.nan)
        d.settle(x, g, dec, 0.0)
    ref, _ = tb.expanding_forecast(np.array(xs), np.array(gs), 5)
    assert np.isnan(preds[0]) and np.allclose(preds[5:], ref[5:])


def test_skips_when_nan() -> None:
    d = WeekendGapDecider()
    assert d.decide(float("nan"), 1.0).side == 0
