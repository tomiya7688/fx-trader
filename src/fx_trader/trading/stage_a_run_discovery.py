"""段階Aの方法選びを発見期間だけで行い、確認期間では選んだ方法だけを評価する。純関数のみ。"""
# ruff: noqa: E501

from __future__ import annotations

from collections.abc import Sequence

from fx_trader.trading.stage_a_aggregate import (
    LayeredSpec,
    MethodSpec,
    aggregate_layers,
    layered_candidate_specs,
)
from fx_trader.trading.stage_a_discovery import (
    DiscoveryRow,
    score_methods_on_discovery,
)
from fx_trader.trading.stage_a_split import confirm_end_ms, discovery_end_ms


class ConfirmBoundaryError(ValueError):
    """確認期間の外(発見期間の側、または保留)の行が確認の入力に混じった。"""


# {
#   "責務": {"choose_on_discovery": "発見期間の行だけで集約方法を1つ選び、名前と発見期間の点数を返す"},
#   "処理": ["score_methods_on_discovery で採点する(境界以降の行はここで拒否される)", "点数が最大の方法を選ぶ(同点はkey順)"],
#   "引数": {"asset": "fx または crypto", "rows": "発見期間のDiscoveryRow", "fit": "発見期間だけで作ったfit辞書", "specs": "候補。省略で事前登録の全候補"},
#   "戻り値": {"choice": "(MethodSpec.key, 発見期間の合計bp)。候補なしはNone"},
#   "エラー": {"DiscoveryBoundaryError": "行が発見期間の終わり以降"}
# }
def choose_on_discovery(
    asset: str,
    rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec | LayeredSpec] | None = None,
) -> tuple[str, float] | None:
    scores = score_methods_on_discovery(asset, rows, fit, specs)
    if not scores:
        return None
    key = min(scores, key=lambda k: (-scores[k], k))
    return key, scores[key]


# {
#   "責務": {"evaluate_on_confirm": "確認期間の行を、選んだ1つの方法だけで評価する(他の方法は計算しない)"},
#   "処理": ["全行が確認期間(境界以上、保留の始め未満)か検査する", "指定keyの方法で、建てた行の 向き×実現した変化 - 費用 を合計する"],
#   "引数": {"asset": "資産", "key": "発見期間で選んだMethodSpec.key", "rows": "確認期間のDiscoveryRow", "fit": "発見期間だけで作ったfit辞書", "specs": "候補。省略で全候補"},
#   "戻り値": {"total_bp": "選んだ方法の確認期間の合計(bp)"},
#   "エラー": {"ConfirmBoundaryError": "行が確認期間の外", "KeyError": "keyが候補に無い"}
# }
def evaluate_on_confirm(
    asset: str,
    key: str,
    rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec | LayeredSpec] | None = None,
) -> float:
    start, stop = discovery_end_ms(asset), confirm_end_ms()
    for r in rows:
        if r.t_decide < start or r.t_exit >= stop:
            raise ConfirmBoundaryError("確認期間の外の行は評価に使えません")
    spec = next(
        (s for s in (specs if specs is not None else layered_candidate_specs()) if s.key == key),
        None,
    )
    if spec is None:
        raise KeyError(f"keyが候補にありません: {key!r}")
    total = 0.0
    for r in rows:
        d = aggregate_layers(r.opinions, spec, r.t_decide, fit or {})
        if d.enter:
            total += d.side * r.realized_bp - r.cost_bp
    return total


# {
#   "責務": {"select_then_confirm": "発見期間で方法を選び、確認期間をその方法だけで評価して並べて返す"},
#   "処理": ["choose_on_discovery で選ぶ", "選べたら evaluate_on_confirm で確認期間を評価する"],
#   "引数": {"asset": "資産", "discovery_rows": "発見期間の行", "confirm_rows": "確認期間の行", "fit": "fit辞書", "specs": "候補"},
#   "戻り値": {"result": "chosen(key)、discovery_bp、confirm_bp。候補なしは全てNone"}
# }
def select_then_confirm(
    asset: str,
    discovery_rows: Sequence[DiscoveryRow],
    confirm_rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec | LayeredSpec] | None = None,
) -> dict:
    choice = choose_on_discovery(asset, discovery_rows, fit, specs)
    if choice is None:
        return {"chosen": None, "discovery_bp": None, "confirm_bp": None}
    key, disc_bp = choice
    return {
        "chosen": key,
        "discovery_bp": disc_bp,
        "confirm_bp": evaluate_on_confirm(asset, key, confirm_rows, fit, specs),
    }
