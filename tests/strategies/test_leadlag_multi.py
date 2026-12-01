# 複数の先行側の先行遅行の部品のテスト: jump・flowの両方で入り・出ができる、モードの誤り、平坦では取引しない
import numpy as np
import pytest

from fx_trader.strategies.leadlag_multi import MultiLeadLagEngine, MultiSettings

BASE = dict(window=5, trail=60, sigma_mult=6.0, delay=1, hold=10, max_wait=5, cooldown=2)


def _run(mode, jump_price=True, jump_flow=True, n=250, seed=0):
    rng = np.random.default_rng(seed)
    px = 100.0 * np.exp(np.cumsum(rng.normal(0, 1e-5, n)))
    if jump_price:
        px[120:] *= 1.002
    e = MultiLeadLagEngine(MultiSettings(mode=mode, **BASE))
    for t in range(n):
        up = jump_flow and 120 <= t < 124
        for src in ("a", "b"):
            buy = bool(rng.random() < 0.5) if not up else True
            e.on_leader(
                src,
                t + 0.1,
                float(px[t]),
                1000.0 * (50 if up else 1) * (0.9 + 0.2 * rng.random()),
                buy,
            )
        # GMOは3秒遅れて追う
        p = px[max(t - 3, 0)] if t < 123 else px[t]
        e.on_gmo(t + 0.2, float(p * 1.0001), 1)
        e.on_gmo(t + 0.4, float(p * 0.9999), -1)
    return e


def test_jump_mode_buys_after_leader_jump():
    e = _run("jump", jump_flow=False)
    assert len(e.trades) == 1 and e.trades[0].direction == 1 and e.trades[0].pnl_bp > 0


def test_flow_mode_buys_after_buy_surge_even_without_price_jump():
    e = _run("flow", jump_price=False)
    assert len(e.trades) >= 1 and e.trades[0].direction == 1


def test_flat_market_makes_no_trade_in_both_modes():
    assert not _run("jump", False, False).trades
    assert not _run("flow", False, False).trades


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        MultiLeadLagEngine(MultiSettings(mode="x", **BASE))
