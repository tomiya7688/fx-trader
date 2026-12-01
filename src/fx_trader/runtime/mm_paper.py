# {
#   "責務": {
#     "mm_paper": "板貼りのペーパー取引。GMOの公開の板・約定とBinanceの約定を1件ずつ受け、MMEngineの指値を仮想に置き、約定の3つのモデル(strict・queue・touch)を同時に記録する。注文は送らない"
#   },
#   "補足": [
#     "目的: 研究の保守的な約定モデル(約定価格だけの代理)を、板の履歴(実際の待ち行列)で較正する。docs/features/market-making.md 節10",
#     "仮想の指値は、判断(MMEngineのAction)から latency_s 秒後に有効になる。有効になった時の板で、自分の価格の前の待ち(同じ価格の板の数量。自分が最良より内側なら0)を記録する",
#     "約定の判定: strict=価格が指値を超えて抜けた時だけ(研究と同じ)、queue=同じ価格の約定で前の待ちを消した残り(実測の待ちを使う)、touch=価格が指値に触れたら全量(楽観)。在庫・損益に反映するのはqueueだけで、他は記録だけ",
#     "記録はJSON行(record_sink)。受信の遅れの分位はleadlag_paperと同じ形で出せる。接続(run_live)はwebsocketsで公開配信(trades・orderbooks)を受ける。クラウドでは接続できないことがあり、再生(replay)でテストする"
#   ]
# }
import json
from dataclasses import dataclass, field
from typing import Any

from fx_trader.strategies.mm_engine import Action, MMEngine

# GMOコインの公開の配信(約定・板)。購読は1秒に1回まで(公式のAPI仕様)
GMO_WS_URL = "wss://api.coin.z.com/ws/public/v1"
MODELS = ("strict", "queue", "touch")


# {
#   "責務": {"VirtualOrder": "仮想の指値1本"},
#   "フィールド": {"side": "+1買い/-1売り", "price": "指値", "qty": "残り", "queue": "前の待ち(モデルqueue用)", "live_at": "有効になる時刻(秒)", "done": "モデルごとの約定済み数量"}
# }
@dataclass
class VirtualOrder:
    side: int
    price: float
    qty: float
    queue: float = 0.0
    live_at: float = 0.0
    done: dict = field(default_factory=lambda: dict.fromkeys(MODELS, 0.0))


# {
#   "責務": {"MMPaper": "板貼りの仮想取引。約定の流れを受けて、仮想の指値と約定の記録を続ける"},
#   "フィールド": {"engine": "判断部品", "latency_s": "判断から有効までの遅れ", "records": "記録(辞書の一覧)", "fills": "モデルごとの約定の一覧"}
# }
@dataclass
class MMPaper:
    engine: MMEngine
    latency_s: float = 0.5
    sink: Any = None
    records: list = field(default_factory=list)
    fills: dict = field(default_factory=lambda: {m: [] for m in MODELS})
    orders: dict = field(default_factory=dict)
    pending: list = field(default_factory=list)
    best: tuple = (0.0, 0.0)
    depth: dict = field(default_factory=lambda: {1: {}, -1: {}})

    def _log(self, rec: dict) -> None:
        self.records.append(rec)
        if self.sink is not None:
            self.sink.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # {
    #   "責務": {"on_binance": "Binanceの約定を毒性の追跡へ渡す"},
    #   "引数": {"ts": "UTC秒", "price": "価格"}
    # }
    def on_binance(self, ts: float, price: float) -> None:
        self.engine.tox.on_trade(ts, price)

    # {
    #   "責務": {"on_book": "GMOの板を受ける(最良と、価格ごとの数量)"},
    #   "引数": {"bids": "[(価格, 数量)]", "asks": "[(価格, 数量)]"}
    # }
    def on_book(self, ts: float, bids, asks) -> None:
        self.depth = {1: {float(p): float(q) for p, q in bids}, -1: {float(p): float(q) for p, q in asks}}
        if bids and asks:
            self.best = (max(self.depth[1]), min(self.depth[-1]))

    # {
    #   "責務": {"on_trade": "GMOの約定を受け、判断部品へ渡し、仮想の指値の約定を判定する"},
    #   "引数": {"ts": "UTC秒", "price": "価格", "size": "数量", "side": "+1=買い手主導/-1=売り手主導"}
    # }
    def on_trade(self, ts: float, price: float, size: float, side: int) -> None:
        self.engine.on_gmo(price, side)
        for o in list(self.orders.values()):
            if ts < o.live_at or o.qty <= 0 or side != -o.side:
                continue
            beyond = price < o.price if o.side > 0 else price > o.price
            same = price == o.price
            fq = {"strict": min(o.qty, size) if beyond else 0.0, "queue": 0.0, "touch": min(o.qty, size) if (beyond or same) else 0.0}
            if beyond:
                fq["queue"] = min(o.qty, size)
                o.queue = 0.0
            elif same:
                if o.queue > 0:
                    o.queue -= size
                    if o.queue < 0:
                        fq["queue"] = min(o.qty, -o.queue)
                        o.queue = 0.0
                else:
                    fq["queue"] = min(o.qty, size)
            for m in MODELS:
                if fq[m] > 0:
                    o.done[m] += fq[m]
                    self.fills[m].append((ts, o.side, o.price, fq[m]))
            if fq["queue"] > 0:  # 在庫に反映するのはqueueモデルだけ
                o.qty -= fq["queue"]
                self.engine.on_own_fill(o.side, fq["queue"])
                self._log({"ts": ts, "ev": "fill", "side": o.side, "price": o.price, "qty": fq["queue"], "models": {m: fq[m] for m in MODELS}})

    # {
    #   "責務": {"step": "判断を呼び、有効になる時刻が来た注文を板に置く(placeは待ち行列の位置を記録、cancelは外す)。周期(step_s)で呼ぶ"},
    #   "引数": {"now": "UTC秒"},
    #   "戻り値": "今回の判断のAction(記録・実注文用)"
    # }
    def step(self, now: float) -> list[Action]:
        acts = self.engine.decide(now)
        for a in acts:
            self.pending.append((now + self.latency_s, a))
        keep = []
        for eff, a in self.pending:
            if eff > now:
                keep.append((eff, a))
                continue
            if a.kind == "cancel":
                self.orders.pop(a.side, None)
            elif a.kind == "place":
                bb, ba = self.best
                ahead = self.depth.get(a.side, {}).get(a.price, 0.0)
                inside = (a.side > 0 and a.price > bb > 0) or (a.side < 0 and 0 < a.price < ba)
                self.orders[a.side] = VirtualOrder(a.side, a.price, a.qty, 0.0 if inside else ahead, eff)
                self._log({"ts": eff, "ev": "place", "side": a.side, "price": a.price, "qty": a.qty, "queue_ahead": 0.0 if inside else ahead, "best": [bb, ba]})
        self.pending = keep
        return acts

    # {
    #   "責務": {"summary": "モデルごとの約定数・約定数量と、在庫を返す"},
    #   "戻り値": "dict"
    # }
    def summary(self) -> dict:
        return {"fills": {m: len(self.fills[m]) for m in MODELS}, "qty": {m: sum(f[3] for f in self.fills[m]) for m in MODELS}, "inv": self.engine.inv}
