# 先行遅行の仮想取引(再生)のテスト: 取引・日勝率・受信の遅れ・GMOの通知の解析
import json

import numpy as np

from fx_trader.runtime.leadlag_paper import parse_gmo_trade, replay
from fx_trader.sources.binance_stream import Tick
from fx_trader.strategies.leadlag_engine import EngineSettings

SET = EngineSettings(window=5, trail=60, sigma_mult=6.0, delay=1, hold=10, max_wait=5, cooldown=2)


def _events(n=300, seed=0, jump_at=150, lag_ms=40):
    rng = np.random.default_rng(seed)
    px = 100.0 * np.exp(np.cumsum(rng.normal(0, 1e-5, n)))
    px[jump_at:] *= 1.002
    ev = []
    base = 1_750_000_000_000
    for t in range(n):
        ev.append(
            (
                base + t * 1000,
                0,
                "binance",
                Tick("trade", "BTCUSDT", base + t * 1000, base + t * 1000 + lag_ms, float(px[t])),
            )
        )
        # GMOは3秒遅れて追う
        g = float(px[max(t - 3, 0)] if t >= jump_at + 3 or t < jump_at else px[jump_at - 1])
        for k, side in enumerate(("BUY", "SELL")):
            ts = base + t * 1000 + 500 + k
            ev.append(
                (
                    ts,
                    1,
                    "gmo",
                    Tick(
                        "trade",
                        "BTC_JPY",
                        ts,
                        ts + 80,
                        g * (1.0001 if side == "BUY" else 0.9999),
                        0.01,
                        side,
                    ),
                )
            )
    ev.sort(key=lambda e: (e[0], e[1]))
    return [(s, t) for _, _, s, t in ev]


def test_replay_makes_a_trade_and_reports_daily_and_latency():
    paper = replay(_events(), SET)
    s = paper.summary()
    assert s["trades"] >= 1 and s["days"] >= 1
    assert s["latency"]["binance"]["p50_ms"] == 40.0 and s["latency"]["gmo"]["p95_ms"] == 80.0
    days, pnl = paper.daily_pnl()
    assert len(days) == len(pnl) and pnl.sum() == sum(t.pnl_bp for t in paper.trades)


def test_flat_market_makes_no_trade():
    paper = replay(_events(jump_at=10_000), SET)
    assert paper.summary()["trades"] == 0 and paper.summary()["daily"] is None


def test_parse_gmo_trade_and_ignores_other_messages():
    msg = json.dumps({"channel": "trades", "price": "15108309", "side": "BUY", "size": "0.01",
                      "timestamp": "2025-06-01T00:00:16.753Z", "symbol": "BTC_JPY"})  # fmt: skip
    t = parse_gmo_trade(msg, 1)
    assert t.price == 15108309.0 and t.side == "BUY" and t.symbol == "BTC_JPY"
    assert parse_gmo_trade(json.dumps({"channel": "ticker"}), 1) is None
    assert parse_gmo_trade("not json", 1) is None
