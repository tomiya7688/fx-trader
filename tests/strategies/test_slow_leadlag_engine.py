# ruff: noqa: E501
# 遅れに強い先行遅行の判断部品のテスト: 合図・入り・出、複数の先行元の平均、費用、研究の一括計算(slow_lib)との一致
import sys
from pathlib import Path

import numpy as np

from fx_trader.strategies.slow_leadlag_engine import SlowLeadLagEngine, SlowSettings

SET = SlowSettings(
    sources=("A",), window=5, abs_bp=5.0, z_mult=4.0, trail=60, delay=2.0, hold=10.0, max_wait=20.0
)


def _calm(n, seed=0, base=100.0, vol=2e-5):
    rng = np.random.default_rng(seed)
    return base * np.exp(np.cumsum(rng.normal(0, vol, n)))


def _feed(engine, lead, gmo):
    ev = [(t, 0, (t, p, "A")) for t, p in lead] + [(t, 1, (t, p, s)) for t, p, s in gmo]
    for _, kind, a in sorted(ev, key=lambda e: (e[0], e[1])):
        engine.on_lead(*a) if kind == 0 else engine.on_gmo(*a)


def _scenario(n=300, jump_at=150, lag=8):
    px = _calm(n)
    px[jump_at:] *= 1.003  # 先行元が30bp跳ぶ
    lead = [(float(t) + 0.5, float(px[t])) for t in range(n)]
    gmo = []
    for t in range(n):
        p = px[max(t - lag, 0)]  # 追随側は8秒遅れて追う
        gmo += [(t + 0.2, float(p * 1.0001), +1), (t + 0.4, float(p * 0.9999), -1)]
    return lead, gmo


def test_up_move_enters_after_delay_on_buy_side_and_exits_on_sell_side():
    lead, gmo = _scenario()
    e = SlowLeadLagEngine(SET)
    _feed(e, lead, gmo)
    assert len(e.trades) == 1
    t = e.trades[0]
    assert t.direction == 1 and t.entry.side == 1 and t.exit.side == -1
    assert t.entry.ts >= 150 + 1 + 2.0  # 合図の秒が確定してから2秒後以降
    assert t.exit.ts >= t.entry.ts + 10.0
    assert t.pnl_bp > 0  # 追随側は遅れて上がるので、保有中に利益が出る


def test_fee_and_slip_are_subtracted():
    lead, gmo = _scenario()
    a = SlowLeadLagEngine(SET)
    b = SlowLeadLagEngine(SlowSettings(**{**SET.__dict__, "fee_bp": 3.0, "slip_bp": 1.0}))
    _feed(a, lead, gmo)
    _feed(b, lead, gmo)
    assert abs((a.trades[0].pnl_bp - b.trades[0].pnl_bp) - 7.0) < 1e-9


def test_no_signal_when_calm_and_when_wait_expired():
    n = 300
    px = _calm(n)
    lead = [(float(t) + 0.5, float(px[t])) for t in range(n)]
    gmo = [(t + 0.2, float(px[t]), 1 if t % 2 else -1) for t in range(n)]
    e = SlowLeadLagEngine(SET)
    _feed(e, lead, gmo)
    assert e.trades == []
    # 同じ向きの約定が来ない(売りだけ)なら、待つ上限を過ぎて見送り
    lead, gmo = _scenario()
    e = SlowLeadLagEngine(SET)
    _feed(e, lead, [g for g in gmo if g[2] < 0])
    assert e.trades == []


def test_two_sources_are_averaged_and_wait_for_both():
    s = SlowSettings(**{**SET.__dict__, "sources": ("A", "B")})
    e = SlowLeadLagEngine(s)
    e.on_lead(0.5, 100.0, "A")
    assert e._sec is None  # Bが届くまで動かない
    e.on_lead(0.6, 100.0, "B")
    assert e._sec == 0


def test_matches_research_batch():
    # 研究の一括計算(slow_lib)と、同じ合図・入り・出になること
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
    import slow_lib as sl

    lead, gmo = _scenario(n=400, jump_at=200)
    e = SlowLeadLagEngine(SET)
    _feed(e, lead, gmo)
    g = np.array([np.log(p) * 1e4 for _, p in lead])
    grid = g - g[0]
    gap = SET.window + SET.delay + SET.hold + 5
    si, dr, _, _ = sl.make_signals(grid, SET.window, SET.abs_bp, SET.z_mult, gap, T=SET.trail)
    t = np.array([x[0] for x in gmo])
    p = np.array([x[1] for x in gmo])
    sd = np.array([x[2] for x in gmo])
    tin, pnl, _, _, _ = sl.simulate_follow(
        0.0,
        si[si > 100],
        dr[si > 100],
        (t, p, sd, np.ones(len(t))),
        SET.delay,
        SET.hold,
        SET.max_wait,
    )
    assert len(tin) == len(e.trades) == 1
    assert abs(tin[0] - e.trades[0].entry.ts) < 1e-9
    assert abs(pnl[0] - e.trades[0].pnl_bp) < 1e-6
