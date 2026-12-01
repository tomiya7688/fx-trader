# {
#   "責務": {
#     "leadlag_paper": "Binanceの約定とGMOの約定を受けて、先行遅行の判断部品(LeadLagEngine)で仮想の取引を続け、日ごとの損益・日勝率・受信の遅れを記録する(注文は送らない)"
#   },
#   "補足": [
#     "目的: 実際の受信の遅れと約定の価格で、日勝率が出るかを確かめる(ペーパー取引。docs/features/leadlag-refinement.md 8.7)",
#     "判断は研究と同じ部品です。入りの遅れは設定のdelay(秒)で、追加の遅延を足して模擬します",
#     "受信の遅れは、受信の時刻-約定の時刻(ミリ秒)を銘柄ごとに記録し、分位を出します(時計のずれは ClockSync で見る)",
#     "接続(run_live)は websockets で公開配信を受けます。クラウドでは接続の確認ができないため、再生(replay)でテストします"
#   ]
# }
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.streams import trading_day
from fx_trader.sources.binance_stream import Tick, parse_binance_message
from fx_trader.strategies.leadlag_engine import EngineSettings, LeadLagEngine, Trade

# GMOコインの公開の配信(約定)
GMO_WS_URL = "wss://api.coin.z.com/ws/public/v1"


# {
#   "責務": {"parse_gmo_trade": "GMOの公開配信の約定の通知を、ティックにする"},
#   "引数": {"message": "JSON文字列", "recv_ms": "受信の時刻(ミリ秒)"},
#   "戻り値": {"tick": "約定のティック。約定でなければNone"}
# }
def parse_gmo_trade(message: str, recv_ms: int) -> Tick | None:
    try:
        d = json.loads(message)
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("channel") != "trades" or "price" not in d:
        return None
    ts = datetime.fromisoformat(str(d["timestamp"]).replace("Z", "+00:00"))
    return Tick(
        kind="trade",
        symbol=str(d["symbol"]),
        ts_ms=int(ts.timestamp() * 1000),
        recv_ms=recv_ms,
        price=float(d["price"]),
        size=float(d.get("size", 0.0)),
        side=str(d.get("side", "")),
    )


# {
#   "責務": {"LeadLagPaper": "2つの約定の流れから、先行遅行の仮想取引を続け、記録する"},
#   "フィールド": {
#     "settings": "判断の設定", "trades": "出た取引", "latency_ms": "銘柄ごとの受信の遅れの標本",
#     "now_ms": "最後に見た受信の時刻"
#   }
# }
@dataclass
class LeadLagPaper:
    settings: EngineSettings = field(default_factory=EngineSettings)
    engine: LeadLagEngine = field(init=False)
    latency_ms: dict[str, list[float]] = field(default_factory=dict)
    now_ms: int = 0

    def __post_init__(self) -> None:
        self.engine = LeadLagEngine(self.settings)

    @property
    def trades(self) -> list[Trade]:
        return self.engine.trades

    # {
    #   "責務": {"on_binance": "Binanceのティック(約定)を判断部品へ渡す"},
    #   "引数": {"tick": "Tick"}
    # }
    def on_binance(self, tick: Tick) -> None:
        if tick.kind != "trade":
            return
        self._latency("binance", tick)
        self.engine.on_binance(self._ts(tick), tick.price)

    # {
    #   "責務": {"on_gmo": "GMOのティック(約定)を判断部品へ渡す"},
    #   "引数": {"tick": "Tick"}
    # }
    def on_gmo(self, tick: Tick) -> None:
        if tick.kind != "trade" or tick.side not in ("BUY", "SELL"):
            return
        self._latency("gmo", tick)
        self.engine.on_gmo(self._ts(tick), tick.price, 1 if tick.side == "BUY" else -1)

    def _ts(self, tick: Tick) -> float:
        return (tick.ts_ms if tick.ts_ms is not None else tick.recv_ms) / 1000.0

    def _latency(self, name: str, tick: Tick) -> None:
        self.now_ms = max(self.now_ms, tick.recv_ms)
        if tick.ts_ms is not None:
            self.latency_ms.setdefault(name, []).append(float(tick.recv_ms - tick.ts_ms))

    # {
    #   "責務": {"daily_pnl": "取引日(日本時間7:00境)ごとの損益(bp)を返す"},
    #   "戻り値": {"days": "取引日の番号の配列", "pnl": "日ごとの損益の配列"}
    # }
    def daily_pnl(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.trades:
            return np.array([], dtype=np.int64), np.array([])
        ts = np.array([int(t.exit.ts * 1000) for t in self.trades])
        d = trading_day(ts)
        ud, inv = np.unique(d, return_inverse=True)
        return ud, np.bincount(inv, np.array([t.pnl_bp for t in self.trades]))

    # {
    #   "責務": {"summary": "取引数・日勝率・受信の遅れの分位をまとめる(記録・画面用)"},
    #   "戻り値": {"summary": "辞書"}
    # }
    def summary(self) -> dict[str, Any]:
        days, pnl = self.daily_pnl()
        lat = {
            k: {
                "n": len(v),
                "p50_ms": float(np.percentile(v, 50)),
                "p95_ms": float(np.percentile(v, 95)),
                "p99_ms": float(np.percentile(v, 99)),
            }
            for k, v in self.latency_ms.items()
            if v
        }
        return {
            "trades": len(self.trades),
            "days": int(len(days)),
            "daily": daily_metrics(pnl, np.ones(len(pnl), dtype=bool)) if len(pnl) else None,
            "latency": lat,
            "now_ms": self.now_ms,
        }


# {
#   "責務": {"replay": "記録した(時刻順の)ティックを流して、仮想取引の結果を返す"},
#   "引数": {"events": "(出所('binance'か'gmo'), Tick)の列", "settings": "判断の設定"},
#   "戻り値": {"paper": "LeadLagPaper"}
# }
def replay(
    events: Iterable[tuple[str, Tick]], settings: EngineSettings | None = None
) -> LeadLagPaper:
    paper = LeadLagPaper(settings or EngineSettings())
    for source, tick in events:
        if source == "binance":
            paper.on_binance(tick)
        else:
            paper.on_gmo(tick)
    return paper


# {
#   "責務": {"run_live": "公開配信に接続して、duration秒だけ仮想取引を続ける(注文は送らない)"},
#   "引数": {"binance_symbol": "例 BTCUSDT", "gmo_symbol": "例 BTC_JPY", "duration_s": "続ける秒数", "settings": "判断の設定", "now_ms": "現在時刻の関数"},
#   "戻り値": {"paper": "LeadLagPaper"},
#   "エラー": {"ImportError": "websocketsが無い"},
#   "補足": ["クラウドでは接続できないことがあります。接続の失敗は呼ぶ側へ出します(握りつぶさない)"]
# }
async def run_live(binance_symbol, gmo_symbol, duration_s, settings=None, now_ms=None):
    import asyncio
    import time

    import websockets

    now = now_ms or (lambda: int(time.time() * 1000))
    paper = LeadLagPaper(settings or EngineSettings())
    end = now() + duration_s * 1000

    async def binance():
        url = f"wss://stream.binance.com:9443/ws/{binance_symbol.lower()}@aggTrade"
        async with websockets.connect(url) as ws:
            while now() < end:
                msg = await asyncio.wait_for(ws.recv(), timeout=30)
                for tick in parse_binance_message(msg, now()):
                    paper.on_binance(tick)

    async def gmo():
        async with websockets.connect(GMO_WS_URL) as ws:
            await ws.send(
                json.dumps({"command": "subscribe", "channel": "trades", "symbol": gmo_symbol})
            )
            while now() < end:
                msg = await asyncio.wait_for(ws.recv(), timeout=30)
                tick = parse_gmo_trade(msg, now())
                if tick is not None:
                    paper.on_gmo(tick)

    await asyncio.gather(binance(), gmo())
    return paper
