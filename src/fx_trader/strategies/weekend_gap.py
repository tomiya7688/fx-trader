# ruff: noqa: E501
# {
#   "責務": {
#     "weekend_gap": "休場中(週末・祝日・日次の休み)に24時間動くトークン・暗号資産の動きから、再開時の元の相場のギャップを予測し、再開後に残る『未解消分』の向きに1回だけ建てる日次判断の部品(研究と運用で同じコード)"
#   },
#   "補足": [
#     "判断は休場明けごとに1回です(約定を1件ずつ受ける形ではなく、日次判断の形)",
#     "傾きbetaは『過去の休場明け』だけから原点を通る回帰で求めます。未来は使いません(expanding_forecast と同じ式)",
#     "未解消分 e = beta*X - ギャップ(bp)。e>しきい値なら買い、e<-しきい値なら売り。ギャップは再開の最初の足で分かる量です",
#     "設計は docs/features/commodity-tokens.md です"
#   ]
# }
from dataclasses import dataclass, field

import numpy as np


# {
#   "責務": {"GapSettings": "週末ギャップ判断の設定(仕様は結果を見て選ばず、設計書に日付つきで凍結する)"},
#   "フィールド": {"min_n": "傾きを使い始める最小の過去の休場明けの数", "thr_bp": "未解消分の絶対値がこれ以下なら見送る(bp)", "cost_bp": "往復の費用(bp)", "clip_bp": "傾きの推定に使うXの絶対値の上限(外れ値の抑え。0で無効)"}
# }
@dataclass(frozen=True)
class GapSettings:
    min_n: int = 30
    thr_bp: float = 10.0
    cost_bp: float = 3.0
    clip_bp: float = 0.0


# {
#   "責務": {"GapDecision": "1回の判断の結果"},
#   "フィールド": {"side": "+1買い・-1売り・0見送り", "resid_bp": "未解消分e(bp)", "beta": "使った傾き", "confidence": "自信(|e|、bp)"}
# }
@dataclass(frozen=True)
class GapDecision:
    side: int
    resid_bp: float
    beta: float
    confidence: float


# {
#   "責務": {"WeekendGapDecider": "休場明けごとに、過去の標本から傾きを学び、未解消分の向きを返し、結果(再開後の動き)を受けて学習を進める"},
#   "フィールド": {"settings": "設定", "_sxy": "X×ギャップの和", "_sxx": "Xの2乗の和", "_n": "学習に使った件数", "history": "(side, 費用後bp)の記録"}
# }
@dataclass
class WeekendGapDecider:
    settings: GapSettings = field(default_factory=GapSettings)
    _sxy: float = 0.0
    _sxx: float = 0.0
    _n: int = 0
    history: list = field(default_factory=list)

    # {
    #   "責務": {"decide": "再開の最初の足でギャップが分かった時点の判断を返す(学習はまだ更新しない)"},
    #   "引数": {"x_bp": "休場中のトークンの動き(bp)", "gap_bp": "元の相場のギャップ(bp)"},
    #   "戻り値": {"decision": "GapDecision。標本不足・入力がnanなら見送り"}
    # }
    def decide(self, x_bp: float, gap_bp: float) -> GapDecision:
        if (
            self._n < self.settings.min_n
            or self._sxx <= 0
            or not (np.isfinite(x_bp) and np.isfinite(gap_bp))
        ):
            return GapDecision(0, float("nan"), float("nan"), 0.0)
        beta = self._sxy / self._sxx
        e = beta * x_bp - gap_bp
        side = 0 if abs(e) <= self.settings.thr_bp else (1 if e > 0 else -1)
        return GapDecision(side, float(e), float(beta), float(abs(e)))

    # {
    #   "責務": {"settle": "休場明けの結果を受け、損益を記録し、傾きの学習に今回の標本を足す"},
    #   "引数": {"x_bp": "トークンの動き(bp)", "gap_bp": "ギャップ(bp)", "decision": "decide の結果", "post_bp": "再開後の保有期間の動き(bp)。nanなら損益は記録しない"},
    #   "戻り値": {"net_bp": "費用後の損益(見送り・nanならNone)"},
    #   "副作用": {"内部状態": "学習の和と history を更新する"}
    # }
    def settle(self, x_bp: float, gap_bp: float, decision: GapDecision, post_bp: float):
        net = None
        if decision.side != 0 and np.isfinite(post_bp):
            net = decision.side * post_bp - self.settings.cost_bp
            self.history.append((decision.side, float(net)))
        if np.isfinite(x_bp) and np.isfinite(gap_bp):
            xs = x_bp
            if self.settings.clip_bp > 0:
                xs = float(np.clip(x_bp, -self.settings.clip_bp, self.settings.clip_bp))
            self._sxy += xs * gap_bp
            self._sxx += xs * xs
            self._n += 1
        return net
