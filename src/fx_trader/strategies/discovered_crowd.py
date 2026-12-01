# {
#   "責務": {
#     "discovered_crowd": "調査(docs/features/discovery-log.md)で見つけた規則『Binance先物の全体のロング/ショート比が、その銘柄の直近の平均より高い=買いに偏る→先4時間は下がりやすい(逆張り)』の判断部品"
#   },
#   "補足": [
#     "比は、Binance先物のロング/ショート口座比(metrics: global_ls_ratio)の1時間平均。1時間が終わってから使う(未来を使わない)",
#     "zは、直前の window 本(1時間ごと)の平均・標準偏差に対する、今の値の位置。今の値自身は基準に入れない",
#     "判断は研究と同じ値(q=1.0、保有240分、入りは判断の5分後)。試した数の補正後は有意に届かないので、評価モード専用の候補"
#   ]
# }
from collections import deque
from dataclasses import dataclass, field

import numpy as np

DEFAULT_WINDOW = 720
MIN_PERIODS = 300


# {
#   "責務": {"crowd_z": "今の比を、直前の履歴(今を含まない)に対するz値にする"},
#   "引数": {"history": "直前の1時間平均の比(古い順)", "value": "今の比", "min_periods": "基準に必要な本数"},
#   "戻り値": {"z": "z値。基準が足りない・分散0ならNaN"}
# }
def crowd_z(history, value: float, min_periods: int = MIN_PERIODS) -> float:
    h = np.asarray([x for x in history if np.isfinite(x)], dtype=float)
    if len(h) < min_periods or not np.isfinite(value):
        return float("nan")
    sd = h.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float((value - h.mean()) / sd)


# {
#   "責務": {"crowd_fade_position": "zから位置を決める。高い(買いに偏る)なら売り、低いなら買い、中間は建てない"},
#   "引数": {"z": "crowd_zの値", "q": "しきい値"},
#   "戻り値": {"pos": "+1(買い)、-1(売り)、0"}
# }
def crowd_fade_position(z: float, q: float = 1.0) -> int:
    if not np.isfinite(z):
        return 0
    if z >= q:
        return -1
    if z <= -q:
        return 1
    return 0


# {
#   "責務": {"CrowdFade": "銘柄ごとに、1時間ごとの比を受けて位置を返す状態つきの判断部品。研究(scripts/research/disc_h_crowd.py)と同じ計算"},
#   "フィールド": {"window": "基準の本数", "q": "しきい値", "hist": "直前の比"}
# }
@dataclass
class CrowdFade:
    window: int = DEFAULT_WINDOW
    q: float = 1.0
    hist: deque = field(default_factory=deque)

    # {
    #   "責務": {"update": "新しい1時間の比を受けて、位置を返す。基準には今の値を入れず、判断の後に履歴へ足す"},
    #   "引数": {"value": "その1時間の比の平均"},
    #   "戻り値": {"pos": "+1、-1、0"},
    #   "副作用": {"hist": "履歴に足す(window本まで)"}
    # }
    def update(self, value: float) -> int:
        pos = crowd_fade_position(crowd_z(self.hist, value), self.q)
        self.hist.append(value)
        while len(self.hist) > self.window:
            self.hist.popleft()
        return pos
