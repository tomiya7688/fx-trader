# ruff: noqa: E501
# {
#   "責務": {
#     "slow_leadlag_engine": "遅れの幅が数秒〜数分ある先行遅行(大型の暗号資産の動き→GMOの遅れて動く銘柄)の売買を、約定を1件ずつ受けて判断する(研究と運用で同じ部品)"
#   },
#   "補足": [
#     "入力は時刻順の約定です。先行元はsource名つき(時刻,価格)、追随側のGMOは(時刻,価格,向き)。時刻は秒(小数可)です",
#     "先行元が複数なら、各先行元の最後の価格の対数の平均を1本の先行価格にします(例: BTCとETHの平均=mkt)。全部の先行元が1件以上届くまで動きません",
#     "合図: 先行価格の直近window秒の変化が、A bp以上、かつ直前trail秒の同じ変化の標準偏差(母標準偏差)のz_mult倍以上。秒ごとに確定して判断します",
#     "入り: 合図の秒が確定した時刻(秒の終わり)からdelay秒後以降の、最初の『同じ向きのGMOの約定』の価格。max_wait秒内に無ければ見送り(再挑戦しない)",
#     "出: 入った約定の時刻からhold秒後以降の、最初の『逆向きのGMOの約定』の価格。必ず出る",
#     "重なり: 直前の合図からwindow+delay+hold+5秒の間の合図は無視します(研究の scripts/research/slow_lib.py make_signals と同じ)",
#     "費用は約定価格のスプレッドで入っています。片道の手数料fee_bpと、入りの不利slip_bpは設定で引きます",
#     "設計は docs/features/slow-leadlag.md です。leadlag_engine.py と同じ Fill・Trade を使います"
#   ]
# }
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from fx_trader.strategies.leadlag_engine import Fill, Trade


# {
#   "責務": {"SlowSettings": "遅れに強い先行遅行の判断の設定(仕様は凍結して設計書に日付つきで書く。結果を見て選ばない)"},
#   "フィールド": {
#     "sources": "先行元の名前の並び(複数なら対数価格の平均)", "window": "動きを見る窓(秒)", "abs_bp": "合図の動きの絶対量の下限(bp)",
#     "z_mult": "直前の標準偏差の倍数の下限", "trail": "標準偏差を測る直前の長さ(秒)", "delay": "合図の秒の確定から入るまでの遅れ(秒)",
#     "hold": "持つ長さ(秒)", "max_wait": "入りを待つ上限(秒)", "fee_bp": "片道の手数料(bp)", "slip_bp": "入りの不利(bp)"
#   }
# }
@dataclass(frozen=True)
class SlowSettings:
    sources: tuple[str, ...] = ("BTC", "ETH")
    window: int = 30
    abs_bp: float = 10.0
    z_mult: float = 2.5
    trail: int = 3600
    delay: float = 5.0
    hold: float = 120.0
    max_wait: float = 30.0
    fee_bp: float = 0.0
    slip_bp: float = 0.0


# {
#   "責務": {"SlowLeadLagEngine": "先行元とGMOの約定を1件ずつ受け、合図・入り・出を判断して取引を出す"},
#   "フィールド": {"settings": "設定", "trades": "出た取引の一覧", "name": "銘柄名"}
# }
@dataclass
class SlowLeadLagEngine:
    settings: SlowSettings = field(default_factory=SlowSettings)
    trades: list[Trade] = field(default_factory=list)
    name: str = ""

    # {
    #   "責務": {"__post_init__": "内部の状態(先行元ごとの最後の価格・秒の集計・直近の窓の変化・入り待ち・建玉)を初期化する"},
    #   "副作用": {"内部状態": "各フィールドを空に作る"}
    # }
    def __post_init__(self) -> None:
        s = self.settings
        self._last: dict[str, float] = {}  # 先行元ごとの最後の価格(対数)
        self._sec: int | None = None  # 集計中の秒
        self._cur: float | None = None  # 集計中の秒の最後の先行価格(対数、bp)
        self._hist: deque[float] = deque(maxlen=s.window + 1)  # 直近の秒の先行価格
        self._rw: deque[float] = deque(maxlen=s.trail)  # 直前の窓の変化(bp)
        self._nsec = 0  # 確定した秒の数
        self._last_signal = -(10**9)
        self._pending: tuple[float, int, float] | None = (
            None  # (入れる最短の時刻, 向き, 合図の動きbp)
        )
        self._position: tuple[Fill, int, float] | None = None  # (入り, 向き, 合図の動き)

    # {
    #   "責務": {"on_lead": "先行元の約定を1件受ける。秒が進んだら、抜けた秒を直前の価格で埋めて1秒ずつ確定する"},
    #   "引数": {"ts": "時刻(秒)", "price": "価格", "source": "先行元の名前(settings.sourcesのどれか)"},
    #   "副作用": {"_pending": "合図が出たら入り待ちを作る"}
    # }
    def on_lead(self, ts: float, price: float, source: str) -> None:
        self._last[source] = float(np.log(price))
        if len(self._last) < len(self.settings.sources):
            return
        v = float(np.mean([self._last[k] for k in self.settings.sources])) * 1e4
        sec = int(np.floor(ts))
        if self._sec is None:
            self._sec, self._cur = sec, v
            return
        if sec == self._sec:
            self._cur = v
            return
        while self._sec < sec:  # 抜けた秒は直前の値で埋める
            self._close_second(self._sec, self._cur)
            self._sec += 1
        self._cur = v

    # {
    #   "責務": {"on_gmo": "GMOの約定を1件受け、入り・出を判断する"},
    #   "引数": {"ts": "時刻(秒)", "price": "価格", "side": "約定の向き(+1買い手/-1売り手)"},
    #   "副作用": {"trades": "出た時に取引を追加"}
    # }
    def on_gmo(self, ts: float, price: float, side: int) -> None:
        s = self.settings
        if self._position is not None:
            entry, direction, z = self._position
            if side == -direction and ts >= entry.ts + s.hold:
                gross = float(np.log(price / entry.price)) * direction * 1e4
                self.trades.append(
                    Trade(
                        entry,
                        Fill(ts, price, side),
                        direction,
                        gross - 2 * s.fee_bp - s.slip_bp,
                        z=z,
                        reason="hold",
                    )
                )
                self._position = None
            return
        if self._pending is not None:
            at, direction, z = self._pending
            if ts - at > s.max_wait:
                self._pending = None  # 待つ上限を過ぎた合図は捨てる
            elif ts >= at and side == direction:
                self._pending = None
                self._position = (Fill(ts, price, side), direction, z)

    # {
    #   "責務": {"_close_second": "1秒を確定し、窓の変化と直前の変動から合図を判断する"},
    #   "引数": {"sec": "確定する秒", "v": "その秒の最後の先行価格(対数、bp)"},
    #   "副作用": {"_pending": "合図が出て建玉が無ければ入り待ちを作る", "_last_signal": "合図の秒を記録"}
    # }
    def _close_second(self, sec: int, v: float) -> None:
        s = self.settings
        self._hist.append(v)
        if len(self._hist) <= s.window:
            return
        r = v - self._hist[0]
        sd = None
        if len(self._rw) == s.trail:
            sd = float(np.std(np.fromiter(self._rw, float), ddof=0))
        self._rw.append(r)
        if sd is None or sd <= 0 or abs(r) < s.abs_bp or abs(r) / sd < s.z_mult:
            return
        if sec - self._last_signal < s.window + s.delay + s.hold + 5:
            return
        self._last_signal = sec
        if self._position is None:
            self._pending = (sec + 1.0 + s.delay, 1 if r > 0 else -1, abs(r) / sd)
