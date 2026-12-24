"""段階Aの集約方法を発見期間だけで比べる。確認期間・保留の行は読まず、入力にあれば拒否する。"""
# ruff: noqa: E501

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from fx_trader.trading.stage_a_aggregate import (
    LayeredSpec,
    MethodSpec,
    Opinion,
    aggregate_layers_cached,
    fit_available,
    layered_candidate_specs,
)
from fx_trader.trading.stage_a_split import discovery_end_ms


class DiscoveryBoundaryError(ValueError):
    """発見期間の終わり(確認期間の始め)以降の行が入力に混じった。"""


# {
#   "責務": {"DiscoveryRow": "発見期間の1判断分の入力と、実現した結果"},
#   "フィールド": {"t_decide": "判断の時刻(ms)", "t_exit": "決済の時刻(ms)", "opinions": "判断時点で使える予想", "realized_bp": "向きを付ける前の実現した変化(bp)", "cost_bp": "建てたときの費用(bp)。必須で既定値なし。有限かつ0以上でなければ拒否"},
#   "エラー": {"ValueError": "cost_bp が非有限(nan・inf)または負"}
# }
@dataclass(frozen=True)
class DiscoveryRow:
    t_decide: int
    t_exit: int
    opinions: Sequence[Opinion]
    realized_bp: float
    cost_bp: float

    # {
    #   "責務": {"__post_init__": "生成直後に費用を検査し、費用なし・不正な費用の行を作らせない"},
    #   "処理": ["cost_bp が有限(nan・infでない)か検査する", "cost_bp が0以上か検査する"],
    #   "引数": {},
    #   "戻り値": [],
    #   "副作用": "なし",
    #   "エラー": {"ValueError": "cost_bp が非有限または負"}
    # }
    def __post_init__(self) -> None:
        # 費用が nan・inf・負だと採点が黙って狂うので、生成時に拒否する
        if not math.isfinite(self.cost_bp) or self.cost_bp < 0:
            raise ValueError(f"cost_bp は有限かつ0以上である必要があります: {self.cost_bp!r}")


# {
#   "責務": {"score_methods_on_discovery": "各集約方法を発見期間の行だけで採点する"},
#   "処理": ["全行が発見期間の終わり(CONFIRM_START)より前か検査し、1行でも以上なら拒否(確認・保留は読まない)", "方法ごとに、建てた行の 向き×実現した変化 - 費用 を合計する", "fitの要る方法でfitが無ければ除く"],
#   "引数": {"asset": "fx または crypto", "rows": "DiscoveryRowの列", "fit": "発見期間だけで作ったfit辞書", "specs": "比べる方法。省略で全候補"},
#   "戻り値": {"scores": "MethodSpec.key -> 合計(bp)"},
#   "エラー": {"DiscoveryBoundaryError": "t_decideまたはt_exitが発見期間の終わり以降"}
# }
def score_methods_on_discovery(
    asset: str,
    rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec | LayeredSpec] | None = None,
) -> dict[str, float]:
    return {k: v[0] for k, v in score_and_count_on_discovery(asset, rows, fit, specs).items()}


# {
#   "責務": {"score_and_count_on_discovery": "score_methods_on_discovery と同じ採点に、建てた件数も付けて返す(2304通りでも1回の走査で済ませる)"},
#   "処理": ["境界の検査は score_methods_on_discovery と同じ", "行ごとに、同じ層2の方法の結果を使い回して全候補を採点する(結果は使い回さない場合と同じ)"],
#   "引数": {"asset": "fx または crypto", "rows": "DiscoveryRowの列", "fit": "fit辞書", "specs": "MethodSpecまたはLayeredSpec。省略で層ごとに別の全2304通り"},
#   "戻り値": {"scores": "key -> (合計bp, 建てた件数)"},
#   "エラー": {"DiscoveryBoundaryError": "t_decideまたはt_exitが発見期間の終わり以降"}
# }
def score_and_count_on_discovery(
    asset: str,
    rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec | LayeredSpec] | None = None,
) -> dict[str, tuple[float, int]]:
    end = discovery_end_ms(asset)
    for r in rows:
        if r.t_decide >= end or r.t_exit >= end:
            raise DiscoveryBoundaryError(f"発見期間の終わり {end} 以降の行は読めません")
    fit = fit or {}
    # 発見期間の学習結果が、候補のパラメータ分そろわなければ評価しない
    use = [
        s
        for s in (specs if specs is not None else layered_candidate_specs())
        if fit_available(s, fit)
    ]
    total = {s.key: 0.0 for s in use}
    count = {s.key: 0 for s in use}
    for r in rows:
        cache: dict = {}
        for spec in use:
            d = aggregate_layers_cached(r.opinions, spec, r.t_decide, fit, cache)
            if d.enter:
                total[spec.key] += d.side * r.realized_bp - r.cost_bp
                count[spec.key] += 1
    return {k: (total[k], count[k]) for k in total}


# {
#   "責務": {"best_on_discovery": "発見期間の採点が最大の方法の名前を返す(同点はkey順)"},
#   "処理": ["採点して最大を選ぶ"],
#   "引数": {"asset": "資産", "rows": "DiscoveryRow", "fit": "fit辞書", "specs": "候補"},
#   "戻り値": {"key": "選んだMethodSpec.key。候補なしはNone"}
# }
def best_on_discovery(
    asset: str,
    rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec | LayeredSpec] | None = None,
) -> str | None:
    s = score_methods_on_discovery(asset, rows, fit, specs)
    return min(s, key=lambda k: (-s[k], k)) if s else None
