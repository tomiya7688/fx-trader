"""段階Aの集約方法を発見期間だけで比べる。確認期間・保留の行は読まず、入力にあれば拒否する。"""
# ruff: noqa: E501

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fx_trader.trading.stage_a_aggregate import (
    MethodSpec,
    Opinion,
    aggregate,
    candidate_specs,
)
from fx_trader.trading.stage_a_split import discovery_end_ms

# 方法名 -> fit辞書に要るキー(発見期間だけで作った値を呼び出し側が渡す)
_FIT_KEY = {
    "ivw": "weights",
    "dedupe": "clusters",
    "ridge": "coef",
    "logistic": "coef",
    "topk": "topk",
}


class DiscoveryBoundaryError(ValueError):
    """発見期間の終わり(確認期間の始め)以降の行が入力に混じった。"""


# {
#   "責務": {"DiscoveryRow": "発見期間の1判断分の入力と、実現した結果"},
#   "フィールド": {"t_decide": "判断の時刻(ms)", "t_exit": "決済の時刻(ms)", "opinions": "判断時点で使える予想", "realized_bp": "向きを付ける前の実現した変化(bp)", "cost_bp": "建てたときの費用(bp)"}
# }
@dataclass(frozen=True)
class DiscoveryRow:
    t_decide: int
    t_exit: int
    opinions: Sequence[Opinion]
    realized_bp: float
    cost_bp: float = 0.0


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
    specs: Sequence[MethodSpec] | None = None,
) -> dict[str, float]:
    end = discovery_end_ms(asset)
    for r in rows:
        if r.t_decide >= end or r.t_exit >= end:
            raise DiscoveryBoundaryError(f"発見期間の終わり {end} 以降の行は読めません")
    fit = fit or {}
    out: dict[str, float] = {}
    for spec in specs if specs is not None else candidate_specs():
        need = _FIT_KEY.get(spec.name)
        if need and need not in fit:
            continue
        total = 0.0
        for r in rows:
            d = aggregate(r.opinions, spec, r.t_decide, fit)
            if d.enter:
                total += d.side * r.realized_bp - r.cost_bp
        out[spec.key] = total
    return out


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
    specs: Sequence[MethodSpec] | None = None,
) -> str | None:
    s = score_methods_on_discovery(asset, rows, fit, specs)
    return min(s, key=lambda k: (-s[k], k)) if s else None
