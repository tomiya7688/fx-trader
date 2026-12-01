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
#     "改善の選択肢(既定は全部オフで、挙動は変わりません): 合図の強さの下限min_z、実効スプレッドの代理の上限max_spread_bp、利確target_bp・損切stop_bp・Binanceの戻りrevert_bpでの早い出、合図の強さに比例した大きさsize_by_z、銘柄をまたぐ同じ向きの同時建玉の上限ConcurrencyGuard",
#     "設計は docs/features/stream-integration.md と docs/features/leadlag-refinement.md です"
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
#     "cooldown": "出てから次の合図を受けるまでの待ち(秒)", "fee_bp": "往復の手数料(bp)",
#     "min_z": "合図の強さ(動き÷直前の標準偏差)の下限。0なら無効(sigma_multが下限)",
#     "min_catch_bp": "追随残量(Binanceの窓の動きのうち、GMOがまだ追っていない量、有利な向きのbp)の下限。Noneなら無効。測れない時は見送る",
#     "max_spread_bp": "直近spread_window秒のGMOの買い約定の平均と売り約定の平均の差(実効スプレッドの代理、bp)の上限。Noneなら無効",
#     "spread_window": "実効スプレッドの代理を測る長さ(秒)",
#     "target_bp": "保有中にこの利益(bp)に達したら、逆向きの最初の約定で早く出る。Noneなら無効",
#     "stop_bp": "保有中にこの損失(bp)に達したら、逆向きの最初の約定で早く出る。Noneなら無効",
#     "revert_bp": "入り後のBinanceの有利な動きの最大から、この幅(bp)戻したら早く出る。Noneなら無効",
#     "size_by_z": "Trueなら大きさを合図の強さに比例させる(size=clip(z/size_ref_z, 0, size_cap))",
#     "size_ref_z": "大きさ1にあたる合図の強さ", "size_cap": "大きさの上限"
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
    min_z: float = 0.0
    min_catch_bp: float | None = None
    max_spread_bp: float | None = None
    spread_window: int = 30
    target_bp: float | None = None
    stop_bp: float | None = None
    revert_bp: float | None = None
    size_by_z: bool = False
    size_ref_z: float = 3.0
    size_cap: float = 3.0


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
#   "フィールド": {"entry": "入りのFill", "exit": "出のFill", "direction": "+1買い建て/-1売り建て", "pnl_bp": "費用後の損益(bp、大きさ1あたり)",
#     "z": "合図の強さ", "size": "大きさ(既定1。size_by_zの時は合図の強さに比例)", "reason": "出の理由(hold/target/stop/revert)"}
# }
@dataclass(frozen=True)
class Trade:
    entry: Fill
    exit: Fill
    direction: int
    pnl_bp: float
    z: float = 0.0
    size: float = 1.0
    reason: str = "hold"


# {
#   "責務": {"ConcurrencyGuard": "銘柄をまたいで、同じ向きの同時建玉の数に上限を置く(複数のエンジンで1つを共有する)"},
#   "フィールド": {"limit": "同じ向きの同時建玉の上限", "open": "銘柄名ごとの建玉の向き"},
#   "補足": ["上限を超える入りは見送り(合図を捨てる)。研究の scripts/research/llref_lib.py の limit_concurrency と同じ考え方です"]
# }
@dataclass
class ConcurrencyGuard:
    limit: int = 3
    open: dict[str, int] = field(default_factory=dict)

    # {
    #   "責務": {"allow": "この銘柄が、この向きで入ってよいか"},
    #   "引数": {"name": "銘柄名", "direction": "+1/-1"},
    #   "戻り値": {"ok": "同じ向きの他の建玉が上限未満ならTrue"}
    # }
    def allow(self, name: str, direction: int) -> bool:
        return sum(1 for k, d in self.open.items() if d == direction and k != name) < self.limit

    # {
    #   "責務": {"enter": "建玉を持ったと記録する"},
    #   "引数": {"name": "銘柄名", "direction": "+1/-1"},
    #   "副作用": {"open": "名前と向きを追加"}
    # }
    def enter(self, name: str, direction: int) -> None:
        self.open[name] = direction

    # {
    #   "責務": {"leave": "建玉を閉じたと記録する"},
    #   "引数": {"name": "銘柄名"},
    #   "副作用": {"open": "名前を削除"}
    # }
    def leave(self, name: str) -> None:
        self.open.pop(name, None)


# {
#   "責務": {"LeadLagEngine": "約定を1件ずつ受け、合図・入り・出を判断して取引を出す"},
#   "フィールド": {"trades": "出た取引の一覧", "pending": "入り待ちの合図", "position": "建玉",
#     "name": "銘柄名(ガードで使う)", "guard": "同時建玉の上限(Noneなら無効)"}
# }
@dataclass
class LeadLagEngine:
    settings: EngineSettings = field(default_factory=EngineSettings)
    trades: list[Trade] = field(default_factory=list)
    name: str = ""
    guard: ConcurrencyGuard | None = None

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
        self._pending_z = 0.0  # 入り待ちの合図の強さ
        self._pos_z = 0.0  # 建玉の合図の強さ
        self._bn_ref = 0.0  # 入った時のBinanceの対数価格
        self._bn_peak = 0.0  # 入り後の、有利な向きのBinanceの動きの最大(対数)
        self._early = False  # Binanceが戻ったので、次の逆向きの約定で出る
        self._gq: deque[tuple[float, float, int]] = (
            deque()
        )  # 直近のGMOの約定(実効スプレッドの代理用)
        self._gp: deque[tuple[float, float]] = deque()  # GMOの約定の(時刻,価格)(追随残量用)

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
    #   "処理": ["実効スプレッドの代理が有効なら約定を記録する", "建玉があれば、保有満了か早い出の条件で逆向きの最初の約定で出る", "入り待ちがあれば、同じ向きの最初の約定で入る(ガードが許す時だけ)"],
    #   "引数": {"ts": "時刻(秒)", "price": "価格", "side": "約定の向き(+1買い手/-1売り手)"},
    #   "副作用": {"trades": "出た時に取引を追加", "guard": "入り・出で建玉を記録"}
    # }
    def on_gmo(self, ts: float, price: float, side: int) -> None:
        self._expire(ts)
        s = self.settings
        if s.max_spread_bp is not None:
            self._gq.append((ts, price, side))
        if s.min_catch_bp is not None:
            self._gp.append((ts, price))
        if self._position is not None:
            entry, direction = self._position
            if side == -direction:
                gross = float(np.log(price / entry.price)) * direction * 1e4
                reason = None
                if ts >= self._exit_at:
                    reason = "hold"
                elif s.target_bp is not None and gross >= s.target_bp:
                    reason = "target"
                elif s.stop_bp is not None and gross <= -s.stop_bp:
                    reason = "stop"
                elif self._early:
                    reason = "revert"
                if reason is not None:
                    size = min(s.size_cap, self._pos_z / s.size_ref_z) if s.size_by_z else 1.0
                    self.trades.append(
                        Trade(
                            entry,
                            Fill(ts, price, side),
                            direction,
                            gross - s.fee_bp,
                            z=self._pos_z,
                            size=size,
                            reason=reason,
                        )
                    )
                    self._position = None
                    self._early = False
                    if self.guard is not None:
                        self.guard.leave(self.name)
                    self._last_signal = max(self._last_signal, ts - s.hold)
            return
        if self._pending is not None:
            at, direction = self._pending
            if ts >= at and side == direction:
                self._pending = None
                if self.guard is not None and not self.guard.allow(self.name, int(direction)):
                    return  # 同じ向きの同時建玉が上限: 見送り
                self._position = (Fill(ts, price, side), int(direction))
                self._exit_at = ts + s.hold
                self._pos_z = self._pending_z
                self._early = False
                self._bn_ref = self._last_px if self._last_px is not None else 0.0
                self._bn_peak = 0.0
                if self.guard is not None:
                    self.guard.enter(self.name, int(direction))

    # 入りを待つ上限を過ぎた合図を捨てる
    def _expire(self, ts: float) -> None:
        if self._pending is not None and ts - self._pending[0] > self.settings.max_wait:
            self._pending = None

    # 1秒を確定し、窓の変化と変動から合図を判断する
    def _close_second(self, sec: int, lp: float) -> None:
        s = self.settings
        self._hist.append(lp)
        self._track_revert()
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
        z = abs(pw) / sd
        if not self._accept(sec, z, pw):
            return
        self._last_signal = sec
        self._pending_z = z
        self._pending = (sec + s.delay, 1 if pw > 0 else -1)

    # {
    #   "責務": {"_accept": "合図の強さと実効スプレッドの代理が条件を満たすか(既定の設定では常にTrue)"},
    #   "引数": {"sec": "合図の秒", "z": "合図の強さ", "pw": "窓の対数価格の変化(符号つき)"},
    #   "戻り値": {"ok": "建ててよいならTrue"}
    # }
    def _accept(self, sec: int, z: float, pw: float) -> bool:
        s = self.settings
        if z < s.min_z:
            return False
        if s.min_catch_bp is not None and self._catch_bp(sec, pw) < s.min_catch_bp:
            return False
        if s.max_spread_bp is None:
            return True
        while self._gq and self._gq[0][0] < sec - s.spread_window:
            self._gq.popleft()
        buys = [p for _, p, sd_ in self._gq if sd_ > 0]
        sells = [p for _, p, sd_ in self._gq if sd_ < 0]
        if not buys or not sells:
            return True  # 測れない時は見送らない(研究の測り方と同じ)
        mid = (sum(buys) + sum(sells)) / (len(buys) + len(sells))
        spread = (sum(buys) / len(buys) - sum(sells) / len(sells)) / mid * 1e4
        return spread <= s.max_spread_bp

    # {
    #   "責務": {"_catch_bp": "追随残量(bp)を測る: 有利な向きのBinanceの窓の動きから、同じ窓でのGMOの最後の約定価格の動きを引く"},
    #   "引数": {"sec": "合図の秒", "pw": "Binanceの窓の対数価格の変化(符号つき)"},
    #   "戻り値": {"catch": "追随残量(bp)。GMOの約定が足りず測れない時は負の無限大"},
    #   "副作用": {"_gp": "窓より古い約定を捨てる(窓の手前の最後の1件は残す)"}
    # }
    def _catch_bp(self, sec: int, pw: float) -> float:
        w = self.settings.window
        last = prev = None
        for ts_, px in self._gp:
            if ts_ <= sec:
                last = px
            if ts_ <= sec - w:
                prev = px
        while len(self._gp) > 1 and self._gp[1][0] <= sec - w:
            self._gp.popleft()
        if last is None or prev is None:
            return float("-inf")
        direction = 1.0 if pw > 0 else -1.0
        return direction * (pw * 1e4 - float(np.log(last / prev)) * 1e4)

    # {
    #   "責務": {"_track_revert": "建玉がある間、Binanceの有利な動きの最大からの戻りを見て、revert_bp以上なら早い出の旗を立てる"},
    #   "副作用": {"_bn_peak": "有利な動きの最大を更新", "_early": "戻りが大きければTrue"}
    # }
    def _track_revert(self) -> None:
        s = self.settings
        if s.revert_bp is None or self._position is None or not self._hist:
            return
        direction = self._position[1]
        move = (self._hist[-1] - self._bn_ref) * direction
        self._bn_peak = max(self._bn_peak, move)
        if (self._bn_peak - move) * 1e4 >= s.revert_bp:
            self._early = True
