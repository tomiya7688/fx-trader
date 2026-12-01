# {
#   "責務": {
#     "mm_engine": "板貼り(マーケットメイク)の判断を、約定を1件ずつ受けて行う運用向けの部品。指値の決め方は研究と同じ関数 mm_sim.quote_at を使う(研究と運用で同じコード)"
#   },
#   "補足": [
#     "入力: GMOの公開約定(on_gmo)、Binanceの公開約定または秒足(on_binance)、自分の約定の通知(on_own_fill。GMOの私的WebSocket executionEvents)",
#     "出力: decide(now)が、出したい指値の差分(Action)を返す。呼び出し側(ペーパー取引の記録部品 runtime/mm_paper.py、または実注文)が、注文・訂正・取消のAPIへ送る",
#     "出し直しの規則は研究と同じ: 価格がrequote_bp未満のずれなら今の指値を残す(待ち順を守る)、約定があった・寿命ttl_sを超えた時は出し直す",
#     "注文は post-only(timeInForce=SOK)で出す前提です。SOKは売り気配以上の買いを置くと失効するので、quote_atは直近の約定価格の外側に出さない",
#     "設計は docs/features/market-making.md です。実際のキュー位置・約定確率は、板と自分の注文の記録でモデルを較正してから使います"
#   ]
# }
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from fx_trader.strategies.mm_sim import MMParams, quote_at


# {
#   "責務": {"ToxicityTracker": "Binanceの秒の終値を1秒ずつ受け、毒性の得点z(bn_toxicityと同じ値)を逐次に出す"},
#   "フィールド": {"windows": "窓(秒)", "vol_window": "変動を測る長さ(秒)"},
#   "補足": "秒が飛んだ時は直前の終値で埋める(研究の秒足の欠けの扱いと同じ)。zは、確定した秒の終値までで決まる"
# }
@dataclass
class ToxicityTracker:
    windows: tuple = (1, 5, 10, 30)
    vol_window: int = 3600

    def __post_init__(self) -> None:
        self._sec: int | None = None
        self._last = 0.0
        self._lp: deque = deque(maxlen=max(self.windows) + 1)
        self._r2: deque = deque(maxlen=self.vol_window)
        self._r2sum = 0.0
        self.z = 0.0

    # {
    #   "責務": {"push": "1秒分の終値を受ける(確定した秒)"},
    #   "引数": {"close": "終値"},
    #   "副作用": {"z": "得点を更新"}
    # }
    def push(self, close: float) -> None:
        lp = float(np.log(close))
        r = lp - self._lp[-1] if self._lp else 0.0
        if len(self._r2) == self._r2.maxlen:
            self._r2sum -= self._r2[0]
        self._r2.append(r * r)
        self._r2sum += r * r
        self._lp.append(lp)
        sig1 = max(np.sqrt(max(self._r2sum, 0.0) / len(self._r2)), 1e-5)
        z = 0.0
        for w in self.windows:
            if len(self._lp) > w:
                zw = (lp - self._lp[-1 - w]) / (sig1 * np.sqrt(w))
                if abs(zw) > abs(z):
                    z = zw
        self.z = float(z)

    # {
    #   "責務": {"on_trade": "Binanceの約定(時刻秒・価格)を受け、秒が変わったら前の秒の終値を確定して push する"},
    #   "引数": {"ts": "UTC秒(小数可)", "price": "価格"}
    # }
    def on_trade(self, ts: float, price: float) -> None:
        sec = int(ts)
        if self._sec is None:
            self._sec, self._last = sec, price
            return
        while self._sec < sec:
            self.push(self._last)
            self._sec += 1
        self._last = price


# {
#   "責務": {"Action": "呼び出し側が実行する注文の操作"},
#   "フィールド": {"kind": "place(新規)かcancel(取消)かtaker(成行で縮める)", "side": "+1買い/-1売り", "price": "指値の価格(cancelは0)", "qty": "数量"}
# }
@dataclass(frozen=True)
class Action:
    kind: str
    side: int
    price: float
    qty: float


# {
#   "責務": {"MMEngine": "約定を1件ずつ受けて、板貼りの指値の差分を出す"},
#   "フィールド": {"params": "MMParams", "tick": "価格の刻み", "lot": "1個の数量", "tox": "毒性の追跡"},
#   "補足": "判断は decide(now) を step_s秒ごとに呼ぶ。反映の遅れ(latency_s)は実際のAPIの遅れが担うので、ここでは足さない"
# }
@dataclass
class MMEngine:
    params: MMParams
    tick: float
    lot: float
    tox: ToxicityTracker = field(default_factory=ToxicityTracker)
    inv: float = 0.0

    def __post_init__(self) -> None:
        self._p = self.params.to_array()
        self._lb = 0.0
        self._ls = 0.0
        self._pull_b = -1e18
        self._pull_a = -1e18
        self._cur = {
            1: (0.0, 0.0, -1e18),
            -1: (0.0, 0.0, -1e18),
        }  # 向きごとの(価格, 数量, 出した時刻)
        self._last_inv = 0.0
        self._inv_since = -1.0
        self.n_requote = 0

    # {
    #   "責務": {"on_gmo": "GMOの約定を受けて、直近の買い手主導・売り手主導の価格を更新する"},
    #   "引数": {"price": "価格", "side": "+1=買い手主導(BUY)、-1=売り手主導(SELL)"}
    # }
    def on_gmo(self, price: float, side: int) -> None:
        if side > 0:
            self._lb = price
        else:
            self._ls = price

    # {
    #   "責務": {"on_own_fill": "自分の約定の通知を受けて、相対在庫を更新する"},
    #   "引数": {"side": "+1買い/-1売り", "qty": "約定数量"}
    # }
    def on_own_fill(self, side: int, qty: float) -> None:
        self.inv += side * qty

    # {
    #   "責務": {"decide": "今の状態から、出したい指値を決め、今の指値との差分(取消・新規・成行)を返す"},
    #   "引数": {"now": "UTC秒"},
    #   "戻り値": "Actionの一覧。基準価格が決まらない間・変化が無い時は空"
    # }
    def decide(self, now: float) -> list[Action]:
        if self._lb <= 0 or self._ls <= 0:
            return []
        p = self._p
        z = self.tox.z if (p[10] > 0 or p[12] > 0 or p[13] > 0) else 0.0
        ref, bpx, bq, apx, aq, self._pull_b, self._pull_a = quote_at(
            self._lb, self._ls, self.lot, self.inv, z, now, self._pull_b, self._pull_a, p, self.tick
        )
        filled = self.inv != self._last_inv
        self._last_inv = self.inv
        out: list[Action] = []
        for side, px, q in ((1, bpx, bq), (-1, apx, aq)):
            cur_px, _, cur_t = self._cur[side]
            if px <= 0:
                if cur_px > 0:
                    out.append(Action("cancel", side, 0.0, 0.0))
                self._cur[side] = (0.0, 0.0, -1e18)
                continue
            moved = cur_px <= 0 or abs(px - cur_px) / ref * 1e4 >= p[5]
            expired = p[9] > 0 and now - cur_t >= p[9]
            if moved or filled or expired:
                if cur_px > 0:
                    out.append(Action("cancel", side, 0.0, 0.0))
                out.append(Action("place", side, px, q))
                self._cur[side] = (px, q, now)
                self.n_requote += 1
        # 在庫を成行で縮める(毒性が逆向きに強い時・持ち越しが長い時)
        lot_eps = 0.01 * self.lot
        if abs(self.inv) < lot_eps:
            self._inv_since = -1.0
        elif self._inv_since < 0:
            self._inv_since = now
        want = 0
        if abs(self.inv) >= lot_eps:
            if p[13] > 0 and z <= -p[13] and self.inv > 0:
                want = -1
            if p[13] > 0 and z >= p[13] and self.inv < 0:
                want = 1
            if p[14] > 0 and self._inv_since > 0 and now - self._inv_since >= p[14]:
                want = -1 if self.inv > 0 else 1
        if want != 0:
            out.append(Action("taker", want, 0.0, abs(self.inv)))
        return out
