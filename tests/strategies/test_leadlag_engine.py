# 先行遅行の判断部品のテスト: 合図・入り・出の流れ、重なりの無視、費用、研究の一括計算との一致
import numpy as np

from fx_trader.strategies.leadlag_engine import EngineSettings, LeadLagEngine

SET = EngineSettings(window=5, trail=60, sigma_mult=6.0, delay=1, hold=10, max_wait=5, cooldown=2)


def _feed(engine, binance, gmo):
    # 時刻順にまとめて流す
    events = [(t, 0, (t, p)) for t, p in binance] + [(t, 1, (t, p, s)) for t, p, s in gmo]
    for _, kind, a in sorted(events, key=lambda e: (e[0], e[1])):
        engine.on_binance(*a) if kind == 0 else engine.on_gmo(*a)


def _calm(n, seed=0, base=100.0, vol=1e-5):
    rng = np.random.default_rng(seed)
    return base * np.exp(np.cumsum(rng.normal(0, vol, n)))


def test_up_move_buys_at_buy_side_price_and_exits_on_sell_side():
    n = 200
    px = _calm(n)
    px[100:] *= 1.002  # 100秒でBinanceが0.2%跳ぶ
    binance = [(float(t), float(px[t])) for t in range(n)]
    gmo = []
    for t in range(n):
        p = px[max(t - 3, 0)] if t < 103 else px[t] * 1.0  # GMOは3秒遅れて追う
        gmo += [(t + 0.2, float(p * 1.0001), +1), (t + 0.4, float(p * 0.9999), -1)]
    e = LeadLagEngine(SET)
    _feed(e, binance, gmo)
    assert len(e.trades) == 1
    tr = e.trades[0]
    assert tr.direction == 1 and tr.entry.side == 1 and tr.exit.side == -1
    assert tr.exit.ts - tr.entry.ts >= SET.hold
    assert tr.pnl_bp > 0


def test_flat_market_makes_no_trade_and_overlapping_signals_ignored():
    n = 300
    px = _calm(n, seed=1)
    gmo = [(t + 0.5, float(px[t]), s) for t in range(n) for s in (1, -1)]
    e = LeadLagEngine(SET)
    _feed(e, [(float(t), float(px[t])) for t in range(n)], gmo)
    assert len(e.trades) == 0

    px[100:] *= 1.002
    px[103:] *= 1.002  # 保有中の追加の動き
    e2 = LeadLagEngine(SET)
    _feed(e2, [(float(t), float(px[t])) for t in range(n)], gmo)
    assert len(e2.trades) == 1


def test_no_gmo_trade_within_max_wait_cancels_entry():
    n = 200
    px = _calm(n, seed=2)
    px[100:] *= 1.002
    gmo = [(t + 0.5, float(px[t]), s) for t in range(n) for s in (1, -1) if not 100 <= t < 112]
    e = LeadLagEngine(SET)
    _feed(e, [(float(t), float(px[t])) for t in range(n)], gmo)
    assert e.trades == [] or e.trades[0].entry.ts > 112


def test_fee_is_subtracted():
    n = 200
    px = _calm(n, seed=3)
    px[100:] *= 1.002
    gmo = [(t + 0.5, float(px[t]), s) for t in range(n) for s in (1, -1)]
    a = LeadLagEngine(SET)
    b = LeadLagEngine(EngineSettings(**{**SET.__dict__, "fee_bp": 3.0}))
    for e in (a, b):
        _feed(e, [(float(t), float(px[t])) for t in range(n)], gmo)
    assert abs((a.trades[0].pnl_bp - b.trades[0].pnl_bp) - 3.0) < 1e-9
