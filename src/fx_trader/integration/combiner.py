# {
#   "責務": {
#     "combiner": "流れ(手法×銘柄の日の損益)を、直近の成績で選び、リスクをそろえて合算し、全部が悪い時は建てない"
#   },
#   "補足": [
#     "第t日の重みは、第t日より前の日だけから決めます(未来を使いません)",
#     "選ぶ条件: 直近lookback日のうち稼働した日がmin_active日以上で、日のシャープがmin_sharpe以上",
#     "重みは日の標準偏差の逆数に比例させ、1流れの上限max_weightと、仲間の上限group_capをかけます",
#     "vol_target_bpがあれば、直近の共分散で、合算の日の標準偏差をその値にそろえます(上限max_leverage倍)",
#     "評価モード: 直近abstain_lookback日の『建てていたら』の損益の平均がabstain_floor_bp以下なら、その日は建てません。建てない間も、建てていたらの損益は追い続けます"
#   ]
# }
from dataclasses import asdict, dataclass

import numpy as np

from fx_trader.integration.streams import StreamBook
from fx_trader.integration.weighting import decay_weights, raw_scores


# {
#   "責務": {"Policy": "統合の方針(流れの選び方、重み、評価モード)"},
#   "フィールド": {
#     "lookback_days": "成績を見る直近の日数", "min_active": "選ぶのに必要な稼働日数",
#     "min_sharpe": "選ぶのに必要な日のシャープ", "max_weight": "1流れの重みの上限(合計1に対して)",
#     "group_cap": "同じ仲間の重みの合計の上限", "vol_target_bp": "合算の日の標準偏差の目標(bp)。Noneは使わない",
#     "max_leverage": "目標に合わせる時の倍率の上限", "abstain_lookback": "評価モードの判定の日数",
#     "abstain_floor_bp": "評価モードに入る、直近の平均の上限(これ以下で見送り)", "warmup_days": "最初に見送る日数", "method": "重みの方式(select/ewma/hedge/mv/ctx。weighting.py)", "halflife_days": "成績の半減期", "eta": "hedgeの学習率", "shrink_k": "平均を0へ縮める有効日数", "ctx_k": "場面別の成績を全体へ縮める日数", "mv_shrink": "共分散を対角へ縮める割合"
#   }
# }
@dataclass(frozen=True)
class Policy:
    lookback_days: int = 90
    min_active: int = 20
    min_sharpe: float = 0.05
    max_weight: float = 0.5
    group_cap: float = 0.7
    vol_target_bp: float | None = None
    max_leverage: float = 5.0
    abstain_lookback: int = 20
    abstain_floor_bp: float = 0.0
    warmup_days: int = 30
    method: str = "select"
    halflife_days: float = 60.0
    eta: float = 2.0
    shrink_k: float = 20.0
    ctx_k: float = 20.0
    mv_shrink: float = 0.5

    # {
    #   "責務": {"validate": "値の範囲を確かめる"},
    #   "エラー": {"ValueError": "範囲外の時"}
    # }
    def validate(self) -> None:
        if self.lookback_days < 5 or self.min_active < 2 or self.min_active > self.lookback_days:
            raise ValueError("lookback_days/min_activeが範囲外です")
        if not 0 < self.max_weight <= 1 or not 0 < self.group_cap <= 1:
            raise ValueError("max_weight/group_capは0より大きく1以下です")
        if self.vol_target_bp is not None and self.vol_target_bp <= 0:
            raise ValueError("vol_target_bpは正です")
        if self.abstain_lookback < 1 or self.warmup_days < 0 or self.max_leverage <= 0:
            raise ValueError("abstain_lookback/warmup_days/max_leverageが範囲外です")

    # {
    #   "責務": {"key": "試した方針を数えるための鍵を返す"},
    #   "戻り値": {"key": "同じ方針なら同じ文字列"}
    # }
    def key(self) -> str:
        return "integrate:" + ",".join(f"{k}={v}" for k, v in sorted(asdict(self).items()))


# {
#   "責務": {"CombinerResult": "統合の結果"},
#   "フィールド": {
#     "days": "日の番号", "weights": "日×流れの重み(見送りの日は0)", "pnl": "実際の日の損益(見送りは0)",
#     "virtual": "建てていたらの日の損益", "active": "建てた日", "selected": "日ごとの選んだ流れの数"
#   }
# }
@dataclass(frozen=True)
class CombinerResult:
    days: np.ndarray
    weights: np.ndarray
    pnl: np.ndarray
    virtual: np.ndarray
    active: np.ndarray
    selected: np.ndarray


# {
#   "責務": {"_cap_weights": "重みに、1流れの上限と仲間の上限をかける(超えた分は捨てる。他へ回さない)"},
#   "引数": {"w": "重み(合計1)", "groups": "仲間の名前", "policy": "方針"},
#   "戻り値": {"w": "上限をかけた重み(合計は1以下)"}
# }
def _cap_weights(w: np.ndarray, groups: tuple[str, ...], policy: Policy) -> np.ndarray:
    w = np.minimum(w, policy.max_weight)
    for g in set(groups):
        m = np.array([x == g for x in groups])
        s = w[m].sum()
        if s > policy.group_cap:
            w[m] *= policy.group_cap / s
    return w


# {
#   "責務": {"weights_for_day": "第t日の重みを、第t日より前の履歴だけから決める"},
#   "引数": {"book": "表", "t": "日の位置", "policy": "方針"},
#   "戻り値": {"w": "重み(選ばれなければ全部0)"}
# }
def weights_for_day(book: StreamBook, t: int, policy: Policy) -> np.ndarray:
    lo = max(0, t - policy.lookback_days)
    x = book.pnl[lo:t]
    act = book.active[lo:t]
    ctx = book.context
    w = raw_scores(
        policy.method, x, act, policy,
        None if ctx is None else ctx[lo:t], None if ctx is None else ctx[t],
    )  # fmt: skip
    if w.sum() <= 0:
        return w
    w = _cap_weights(w / w.sum(), book.groups, policy)
    if policy.vol_target_bp is not None and w.sum() > 0:
        port = x @ w
        sd = port.std()
        if sd > 1e-9:
            w = w * min(policy.max_leverage, policy.vol_target_bp / sd)
    return w


# {
#   "責務": {"weight_matrix": "方式の重みを全期間について出す(見送りの判定の前の、素の重み)"},
#   "引数": {"book": "表", "policy": "方針"},
#   "戻り値": {"W": "日×流れの重み"}
# }
def weight_matrix(book: StreamBook, policy: Policy) -> np.ndarray:
    t_n, n = book.pnl.shape
    out = np.zeros((t_n, n))
    for t in range(policy.warmup_days, t_n):
        out[t] = weights_for_day(book, t, policy)
    return out


# {
#   "責務": {"_finish": "素の重みの行列から、評価モード(見送り)をかけて結果にまとめる"},
#   "引数": {"book": "表", "W": "日×流れの素の重み", "policy": "方針"},
#   "戻り値": {"result": "CombinerResult"}
# }
def _finish(book: StreamBook, W: np.ndarray, policy: Policy) -> CombinerResult:
    t_n, n = W.shape
    weights = np.zeros((t_n, n))
    virtual = np.einsum("tn,tn->t", book.pnl, W)
    active = np.zeros(t_n, dtype=bool)
    selected = (W > 0).sum(1)
    k = policy.abstain_lookback
    for t in range(policy.warmup_days, t_n):
        if selected[t] == 0:
            continue
        if t >= k and virtual[t - k : t].mean() <= policy.abstain_floor_bp:
            continue
        weights[t] = W[t]
        # 選んだ流れのどれかが実際に取引をした日だけを、稼働日として数える(取引の無い日は勝ちにも負けにも数えない)
        active[t] = bool((book.active[t] & (W[t] > 0)).any())
    pnl = np.where(active, virtual, 0.0)
    return CombinerResult(book.days, weights, pnl, virtual, active, selected)


# {
#   "責務": {"run_combiner": "全期間を日ごとに進めて、重み・損益・見送りを出す"},
#   "引数": {"book": "StreamBook", "policy": "方針"},
#   "戻り値": {"result": "CombinerResult"}
# }
def run_combiner(book: StreamBook, policy: Policy) -> CombinerResult:
    policy.validate()
    return _finish(book, weight_matrix(book, policy), policy)


# {
#   "責務": {"run_meta": "重みの方式そのものを、統合システムが直近の成績で選ぶ(方式の重み付け)"},
#   "処理": [
#     "各方式の重みの行列を出し、各方式が『建てていたら』の日損益を求める",
#     "第t日の方式の重みは、直前の日までの、基準化した損益の減衰つき累積のsoftmax(eta倍)。方式が悪くても0にせず、参考として小さく残す(下限floor)",
#     "最終の重み = Σ 方式の重み × その方式の流れの重み。そのあと評価モードをかける"
#   ],
#   "引数": {"book": "表", "policy": "基準の方針", "methods": "方式の一覧", "eta": "方式の選びの強さ", "floor": "各方式の重みの下限(合計1に対して)"},
#   "戻り値": {"result": "CombinerResult", "method_weights": "日×方式の重み"}
# }
def run_meta(
    book: StreamBook,
    policy: Policy,
    methods=("select", "ewma", "hedge", "mv", "ctx"),
    eta: float = 3.0,
    floor: float = 0.05,
):
    from dataclasses import replace

    policy.validate()
    mats = [weight_matrix(book, replace(policy, method=m)) for m in methods]
    virt = np.stack([np.einsum("tn,tn->t", book.pnl, W) for W in mats], axis=1)
    t_n, k = virt.shape
    lam = np.full((t_n, k), 1.0 / k)
    for t in range(policy.warmup_days + 10, t_n):
        lo = max(0, t - policy.lookback_days)
        v = virt[lo:t]
        dws = decay_weights(len(v), policy.halflife_days)
        score = eta * ((v / (v.std(0) + 1e-9)) * dws[:, None]).sum(0) / dws.sum()
        e = np.exp(score - score.max())
        p = e / e.sum()
        lam[t] = floor / k + (1 - floor) * p
    W = sum(lam[:, [j]] * mats[j] for j in range(k))
    return _finish(book, W, policy), lam
