# 先行遅行の改善の選択肢のテスト: 既定は挙動不変、合図の強さの下限・実効スプレッドの上限・早い出・大きさ・同時建玉の上限
import numpy as np

from fx_trader.strategies.leadlag_engine import ConcurrencyGuard, EngineSettings, LeadLagEngine

BASE = dict(window=5, trail=60, sigma_mult=6.0, delay=1, hold=10, max_wait=5, cooldown=2)


def _calm(n, seed=0, base=100.0, vol=1e-5):
    rng = np.random.default_rng(seed)
    return base * np.exp(np.cumsum(rng.normal(0, vol, n)))


def _scene(n=200, seed=0, spread=1e-4, back_at=None):
    # Binanceは100秒で0.2%跳ぶ。GMOは3秒遅れて追う。back_atがあれば、その秒にBinanceが元に戻る
    px = _calm(n, seed)
    px[100:] *= 1.002
    if back_at is not None:
        px[back_at:] /= 1.002
    binance = [(float(t), float(px[t])) for t in range(n)]
    gmo = []
    for t in range(n):
        p = px[max(t - 3, 0)] if t < 103 else px[t]
        gmo += [(t + 0.2, float(p * (1 + spread)), +1), (t + 0.4, float(p * (1 - spread)), -1)]
    return binance, gmo


def _run(settings_kw, scene, name="", guard=None):
    e = LeadLagEngine(EngineSettings(**{**BASE, **settings_kw}), name=name, guard=guard)
    _feed([e], *scene)
    return e


def _feed(engines, binance, gmo):
    events = [(t, 0, (t, p)) for t, p in binance] + [(t, 1, (t, p, s)) for t, p, s in gmo]
    for _, kind, a in sorted(events, key=lambda e: (e[0], e[1])):
        for e in engines:
            e.on_binance(*a) if kind == 0 else e.on_gmo(*a)


def test_defaults_do_not_change_behavior():
    sc = _scene()
    a = _run({}, sc)
    assert len(a.trades) == 1
    t = a.trades[0]
    assert t.reason == "hold" and t.size == 1.0 and t.exit.ts - t.entry.ts >= 10


def test_min_z_blocks_weak_signal():
    sc = _scene()
    z = _run({}, sc).trades[0].z
    assert z > 0
    assert _run({"min_z": z * 10}, sc).trades == []
    assert len(_run({"min_z": z * 0.5}, sc).trades) == 1


def test_wide_spread_blocks_entry():
    wide = _scene(spread=1e-3)  # 買い約定と売り約定の差が約20bp
    assert len(_run({}, wide).trades) == 1
    assert _run({"max_spread_bp": 5.0}, wide).trades == []
    assert len(_run({"max_spread_bp": 50.0}, wide).trades) == 1
    narrow = _scene(spread=1e-5)
    assert len(_run({"max_spread_bp": 5.0}, narrow).trades) == 1


def test_catch_filter_blocks_when_gmo_already_followed():
    # GMOが遅れて追う場面では追随残量が大きい。下限を極端に大きくすると見送る
    sc = _scene()
    assert len(_run({"min_catch_bp": 1.0}, sc).trades) == 1
    assert _run({"min_catch_bp": 1e6}, sc).trades == []
    # GMOがBinanceと同時に動く場面では、追随残量が小さく見送る
    n = 200
    px = _calm(n, seed=0)
    px[100:] *= 1.002
    binance = [(float(t), float(px[t])) for t in range(n)]
    gmo = []
    for t in range(n):
        q = px[min(t + 2, n - 1)]  # GMOがBinanceより先に動く(追う余地が無い)
        gmo += [(t + 0.2, float(q * 1.0001), +1), (t + 0.4, float(q * 0.9999), -1)]
    assert _run({"min_catch_bp": 5.0}, (binance, gmo)).trades == []


def test_target_exits_early():
    sc = _scene()
    t = _run({"target_bp": 5.0}, sc).trades[0]
    assert t.reason == "target" and t.exit.ts - t.entry.ts < 10 and t.pnl_bp >= 5.0


def test_stop_exits_early_on_loss():
    # Binanceが跳んだ後に、GMOが逆へ動く: 損切りで早く出る
    n = 200
    px = _calm(n, seed=1)
    px[100:] *= 1.002
    binance = [(float(t), float(px[t])) for t in range(n)]
    gmo = []
    for t in range(n):
        p = px[t] * (0.995 if t >= 104 else 1.0)
        gmo += [(t + 0.2, float(p * 1.0001), +1), (t + 0.4, float(p * 0.9999), -1)]
    t = _run({"stop_bp": 20.0}, (binance, gmo)).trades[0]
    assert t.reason == "stop" and t.pnl_bp <= -20.0


def test_revert_exits_early():
    sc = _scene(back_at=105)
    plain = _run({}, sc).trades[0]
    t = _run({"revert_bp": 5.0}, sc).trades[0]
    assert plain.reason == "hold"
    assert t.reason == "revert" and t.exit.ts < plain.exit.ts


def test_size_follows_signal_strength():
    sc = _scene()
    t = _run({"size_by_z": True, "size_ref_z": 6.0, "size_cap": 2.0}, sc).trades[0]
    assert abs(t.size - min(2.0, t.z / 6.0)) < 1e-12


def test_guard_limits_same_direction_positions():
    sc = _scene()
    free = [LeadLagEngine(EngineSettings(**BASE), name=n) for n in ("BTC", "ETH")]
    _feed(free, *sc)
    assert [len(e.trades) for e in free] == [1, 1]
    g = ConcurrencyGuard(limit=1)
    held = [LeadLagEngine(EngineSettings(**BASE), name=n, guard=g) for n in ("BTC", "ETH")]
    _feed(held, *sc)
    assert sorted(len(e.trades) for e in held) == [0, 1]
    assert g.open == {}  # 出たら記録は消える
