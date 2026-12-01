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
#     "abstain_floor_bp": "評価モードに入る、直近の平均の上限(これ以下で見送り)", "warmup_days": "最初に見送る日数", "method": "重みの方式(select/ewma/hedge/mv/ctx/multi/hier/pool。weighting.py。epは期待損益の層でexpected_profit.py)", "halflife_days": "成績の半減期", "eta": "hedgeの学習率", "shrink_k": "平均を0へ縮める有効日数", "ctx_k": "場面別の成績を全体へ縮める日数", "mv_shrink": "共分散を対角へ縮める割合", "hierarchical": "Trueなら、仲間(商品の種類)ごとの予算の割合を、仲間の成績で自動に決め、その中で流れへ配分する",
#     "ep_power": "方式epの素点のべき(1で通常。大きいほど期待損益の大きい流れへ集中)", "ep_risk": "方式epの素点で、分散で割る度合い(1=ケリー型、0=期待損益そのもの)", "top_k": "方式topkで持つ流れの数(減衰つきシャープの上位)", "ep_notional_jpy": "方式epで、1回の建玉の総額(円)。あれば最小注文に届かない流れを外して配り直す。Noneは配り直さない"
#   }
# }
@dataclass(frozen=True)
class Policy:
    lookback_days: int = 250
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
    halflife_days: float = 45.0
    eta: float = 2.0
    shrink_k: float = 20.0
    ctx_k: float = 20.0
    mv_shrink: float = 0.5
    hierarchical: bool = False
    ep_power: float = 1.0
    ep_risk: float = 0.5
    ep_notional_jpy: float | None = None
    top_k: int = 5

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
#   "責務": {"_group_budget": "仲間(商品の種類)ごとの予算の割合を、仲間の直近の成績で決め、その中を流れの素点の比で配分する"},
#   "処理": [
#     "仲間ごとに、流れの素点の比で合成した日損益(仲間の流れ)を作る",
#     "仲間の流れに、流れと同じ方式を当てて、仲間の素点を出す(成績が悪い商品は割合が自動で減る)",
#     "重み = 仲間の割合 × 仲間の中の素点の比"
#   ],
#   "戻り値": {"w": "重み(合計1)"}
# }
def _group_budget(book, x, act, s, policy, ctx, lo, t) -> np.ndarray:
    names = sorted(set(book.groups))
    idx = {g: [j for j, gg in enumerate(book.groups) if gg == g] for g in names}
    inner = np.zeros_like(s)
    series, flags = [], []
    for g in names:
        js = idx[g]
        tot = s[js].sum()
        if tot > 0:
            inner[js] = s[js] / tot
        series.append(x[:, js] @ inner[js])
        flags.append(act[:, js].any(1) & (tot > 0))
    A, F = np.stack(series, 1), np.stack(flags, 1)
    gs = raw_scores(
        "ewma" if policy.method == "pool" else policy.method, A, F, policy,
        None if ctx is None else ctx[lo:t], None if ctx is None else ctx[t],
    )  # fmt: skip
    if gs.sum() <= 0:
        return np.zeros_like(s)
    gs = gs / gs.sum()
    w = np.zeros_like(s)
    for k, g in enumerate(names):
        w[idx[g]] = gs[k] * inner[idx[g]]
    return w


# 動的な群の軸((日, 流れ)の配列)を、日tの行へ切り出す(groups/pooling.py)。軸が無ければ meta はそのまま
def _meta_at(meta, t):
    if meta is None or "axes" not in meta:
        return meta
    from fx_trader.groups.pooling import meta_at

    return meta_at(meta, t)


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
    if policy.method == "ep":
        # 期待損益の層(expected_profit.py)。費用後の表から、期待損益と区間で素点を決める
        from fx_trader.integration.expected_profit import ep_weights

        w = ep_weights(book, lo, t, policy)
    elif policy.method == "ebtopk":
        from fx_trader.integration.weighting import eb_topk_weights

        w = eb_topk_weights(x, act, book.groups[:], policy)
    else:
        w = raw_scores(
            policy.method, x, act, policy,
            None if ctx is None else ctx[lo:t], None if ctx is None else ctx[t],
            meta=_meta_at(book.meta, t),
        )  # fmt: skip
    if w.sum() <= 0:
        return w
    if policy.hierarchical:
        w = _group_budget(book, x, act, w, policy, ctx, lo, t)
        if w.sum() <= 0:
            return w
    w = _cap_weights(w / w.sum(), book.groups, policy)
    if policy.method == "ep" and policy.ep_notional_jpy is not None and book.symbols is not None:
        # 最小注文に届かない流れを外し、残りへ配り直す(粉のような建玉を作らない)
        from fx_trader.integration.expected_profit import realloc_min_order

        w = realloc_min_order(
            w,
            book.symbols,
            policy.ep_notional_jpy,
            lambda v: _cap_weights(v / v.sum(), book.groups, policy),
        )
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
    methods=("equal", "topk", "select", "ewma", "hedge", "mv", "ctx", "multi", "adaptive", "ep"),
    eta: float = 20.0,
    floor: float = 0.05,
):
    from dataclasses import replace

    policy.validate()
    if book.context is None:
        methods = tuple(
            m for m in methods if m != "ctx"
        )  # 場面が無い表では、場面が要る方式を候補から外す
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


# {
#   "責務": {"group_shares": "仲間(商品の種類)ごとの予算の割合の推移を返す(状態の画面・報告用)"},
#   "引数": {"book": "表", "result": "CombinerResult"},
#   "戻り値": {"shares": "{仲間の名前: 日ごとの割合の配列}"}
# }
def group_shares(book: StreamBook, result: CombinerResult) -> dict[str, np.ndarray]:
    out = {}
    for g in sorted(set(book.groups)):
        m = np.array([x == g for x in book.groups])
        tot = result.weights.sum(1)
        out[g] = np.where(tot > 0, result.weights[:, m].sum(1) / np.maximum(tot, 1e-12), 0.0)
    return out
