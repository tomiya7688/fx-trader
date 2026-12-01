# {
#   "責務": {
#     "leadlag_multi": "複数の先行側(Binance現物・先物、Bybit、OKX)の約定を1件ずつ受け、価格の急な動き(jump)か約定の買い売りの偏り(flow)を合図に、GMOの約定の向きの価格で入る先行遅行の部品"
#   },
#   "補足": [
#     "入り・出・重なりの扱いは leadlag_engine.LeadLagEngine と同じです(継承しています)",
#     "jump: 受けた先行側の最後の価格(対数)の平均が、窓の秒で動いた量を、直前trail秒の同じ量の標準偏差のsigma_mult倍と比べる",
#     "flow: 先行側全部の(買いの約定額-売りの約定額)を窓の秒で足した量を、同じく直前trail秒の標準偏差のsigma_mult倍と比べる",
#     "研究の一括計算 scripts/research/cx_run.py と同じ手順です。設計は docs/features/crypto-streams.md です"
#   ]
# }
from collections import deque
from dataclasses import dataclass

import numpy as np

from fx_trader.strategies.leadlag_engine import EngineSettings, LeadLagEngine


# {
#   "責務": {"MultiSettings": "複数の先行側の設定。EngineSettingsに、合図の型を足したもの"},
#   "フィールド": {"mode": "'jump'(価格の動き)か'flow'(約定の偏り)"}
# }
@dataclass(frozen=True)
class MultiSettings(EngineSettings):
    mode: str = "jump"


# {
#   "責務": {"MultiLeadLagEngine": "複数の先行側の約定を受けて、jumpかflowの合図でGMOに入る"},
#   "補足": ["on_gmo は親と同じ。先行側は on_leader で渡します"]
# }
class MultiLeadLagEngine(LeadLagEngine):
    def __post_init__(self) -> None:
        super().__post_init__()
        self._mode = getattr(self.settings, "mode", "jump")
        if self._mode not in ("jump", "flow"):
            raise ValueError("mode は jump か flow です")
        self._last_lp: dict[str, float] = {}  # 先行側ごとの最後の対数価格
        self._net = 0.0  # 集計中の秒の偏り(買い-売り)
        self._nets: deque[float] = deque(maxlen=self.settings.window)  # 直近windowの秒の偏り

    # {
    #   "責務": {"on_leader": "先行側の約定を1件受ける"},
    #   "引数": {"src": "先行側の名前", "ts": "時刻(秒)", "price": "価格", "notional": "約定額(正)", "is_buy": "買い手が仕掛けた約定ならTrue"}
    # }
    def on_leader(self, src: str, ts: float, price: float, notional: float, is_buy: bool) -> None:
        self._expire(ts)
        sec = int(np.floor(ts))
        if self._sec is None:
            self._sec = sec
        while self._sec < sec:  # 秒が進んだ: 抜けた秒も1秒ずつ確定する
            self._close_multi(self._sec)
            self._sec += 1
        self._last_lp[src] = float(np.log(price))
        self._net += notional if is_buy else -notional

    # 1秒を確定して合図を判断する
    def _close_multi(self, sec: int) -> None:
        s = self.settings
        net, self._net = self._net, 0.0
        if self._mode == "jump":
            if not self._last_lp:
                return
            self._close_second(sec, float(np.mean(list(self._last_lp.values()))))
            return
        self._nets.append(net)
        if len(self._nets) < s.window:
            return
        pw = float(sum(self._nets))
        sd = None
        if len(self._pw) == s.trail:
            sd = float(np.std(np.fromiter(self._pw, float), ddof=1))
        self._pw.append(pw)
        if sd is None or sd <= 0 or abs(pw) <= s.sigma_mult * sd:
            return
        busy = self._position is not None or self._pending is not None
        if busy or sec - self._last_signal < s.hold + s.delay + s.cooldown:
            return
        self._last_signal = sec
        self._pending = (sec + s.delay, 1 if pw > 0 else -1)
