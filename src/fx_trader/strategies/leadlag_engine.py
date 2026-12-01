# {
#   "責務": {
#     "leadlag_engine": "Binanceの約定の急な動きを合図に、GMOの約定の向きの価格で入り、一定時間後に出る先行遅行の売買を、約定を1件ずつ受けて判断する(研究と運用で同じ部品)"
#   },
#   "補足": [
#     "入力は時刻順の約定です。Binanceは(時刻,価格)、GMOは(時刻,価格,向き)。時刻は秒(小数可)です",
#     "合図: 直近window秒の対数価格の変化が、直前trail秒の同じ変化の標準偏差のsigma_mult倍を超えた時の向き",
#     "入り: 合図の秒からdelay秒後以降の、最初の『同じ向きのGMOの約定』の価格(買いは買い手の約定=不利側)。max_wait秒内に無ければ見送り",
#     "出: 入ってからhold秒後以降の、最初の『逆向きのGMOの約定』の価格。時間の上限は付けず必ず出る(研究の連続試験より保守的)",
#     "重なり: 建玉がある間と、直前の合図からhold+delay+cooldown秒の間は、新しい合図を無視します",
#     "費用はスプレッド(不利側の約定)で入っています。手数料rate_bpは別に引きます",
#     "設計は docs/features/stream-integration.md です"
#   ]
# }
from collections import deque
from dataclasses import dataclass, field

import numpy as np


# {
#   "責務": {"EngineSettings": "先行遅行の判断の設定(値は第1週で固定。結果を見て選ばない)"},
#   "フィールド": {
#     "window": "動きを見る窓(秒)", "trail": "変動を測る直前の長さ(秒)", "sigma_mult": "合図の倍数",
#     "delay": "合図から入るまでの遅れ(秒)", "hold": "持つ長さ(秒)", "max_wait": "入りを待つ上限(秒)",
#     "cooldown": "出てから次の合図を受けるまでの待ち(秒)", "fee_bp": "往復の手数料(bp)"
#   }
# }
@dataclass(frozen=True)
class EngineSettings:
    window: int = 10
    trail: int = 3600
    sigma_mult: float = 3.0
    delay: int = 1
    hold: int = 30
    max_wait: int = 5
    cooldown: int = 5
    fee_bp: float = 0.0


# {
#   "責務": {"Fill": "約定の記録(入りか出)"},
#   "フィールド": {"ts": "約定の時刻(秒)", "price": "価格", "side": "+1買い/-1売り"}
# }
@dataclass(frozen=True)
class Fill:
    ts: float
    price: float
    side: int


# {
#   "責務": {"Trade": "入りと出の組(1回の取引)"},
#   "フィールド": {"entry": "入りのFill", "exit": "出のFill", "direction": "+1買い建て/-1売り建て", "pnl_bp": "費用後の損益(bp)"}
# }
@dataclass(frozen=True)
class Trade:
    entry: Fill
    exit: Fill
    direction: int
    pnl_bp: float


# {
#   "責務": {"LeadLagEngine": "約定を1件ずつ受け、合図・入り・出を判断して取引を出す"},
#   "フィールド": {"trades": "出た取引の一覧", "pending": "入り待ちの合図", "position": "建玉"}
# }
@dataclass
class LeadLagEngine:
    settings: EngineSettings = field(default_factory=EngineSettings)
    trades: list[Trade] = field(default_factory=list)

    def __post_init__(self) -> None:
        s = self.settings
        self._sec: int | None = None  # 今集計中のBinanceの秒
        self._last_px: float | None = None  # 集計中の秒の最後の価格(対数)
        self._hist: deque[float] = deque(maxlen=s.window + 1)  # 直近の秒の対数価格
        self._pw: deque[float] = deque(maxlen=s.trail)  # 直近の窓の変化
        self._last_signal = -1e18
        self._pending: tuple[int, float] | None = None  # (入る最短の時刻, 向き)
        self._position: tuple[Fill, int] | None = None
        self._exit_at = 0.0

    # {
    #   "責務": {"on_binance": "Binanceの約定を1件受ける"},
    #   "引数": {"ts": "時刻(秒)", "price": "価格"}
    # }
    def on_binance(self, ts: float, price: float) -> None:
        self._expire(ts)
        sec = int(np.floor(ts))
        lp = float(np.log(price))
        if self._sec is None:
            self._sec, self._last_px = sec, lp
            return
        if sec == self._sec:
            self._last_px = lp
            return
        # 秒が進んだ: 抜けた秒は直前の価格で埋めて、1秒ずつ確定する
        while self._sec < sec:
            self._close_second(self._sec, self._last_px)
            self._sec += 1
        self._last_px = lp

    # {
    #   "責務": {"on_gmo": "GMOの約定を1件受け、入り・出を判断する"},
    #   "引数": {"ts": "時刻(秒)", "price": "価格", "side": "約定の向き(+1買い手/-1売り手)"}
    # }
    def on_gmo(self, ts: float, price: float, side: int) -> None:
        self._expire(ts)
        if self._position is not None:
            entry, direction = self._position
            if ts >= self._exit_at and side == -direction:
                gross = float(np.log(price / entry.price)) * direction * 1e4
                self.trades.append(
                    Trade(entry, Fill(ts, price, side), direction, gross - self.settings.fee_bp)
                )
                self._position = None
                self._last_signal = max(self._last_signal, ts - self.settings.hold)
            return
        if self._pending is not None:
            at, direction = self._pending
            if ts >= at and side == direction:
                self._position = (Fill(ts, price, side), int(direction))
                self._exit_at = ts + self.settings.hold
                self._pending = None

    # 入りを待つ上限を過ぎた合図を捨てる
    def _expire(self, ts: float) -> None:
        if self._pending is not None and ts - self._pending[0] > self.settings.max_wait:
            self._pending = None

    # 1秒を確定し、窓の変化と変動から合図を判断する
    def _close_second(self, sec: int, lp: float) -> None:
        s = self.settings
        self._hist.append(lp)
        if len(self._hist) <= s.window:
            return
        pw = lp - self._hist[0]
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
