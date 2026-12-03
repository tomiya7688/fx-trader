# {
#   "責務": {"dag": "定期の確認の手順を依存の順に実行し、失敗した節の下流を飛ばす"},
#   "補足": ["設計は docs/ENGINEERING.md と判断記録0007。並列には実行しない"]
# }
import graphlib
from collections.abc import Callable, Sequence
from typing import NamedTuple


# {
#   "責務": "手順の1つの節",
#   "フィールド": {
#     "name": "名前", "deps": "先に成功が要る節", "cmd": "命令", "tail": "表示する末尾の行数"
#   }
# }
class Node(NamedTuple):
    name: str
    deps: tuple[str, ...] = ()
    cmd: tuple[str, ...] = ()
    tail: int = 6


# {
#   "責務": {"run_graph": "依存の順に節を実行する。上流が成功していない節は実行せず飛ばす"},
#   "引数": {"nodes": "節の一覧", "run": "節を実行して終了コードを返す関数"},
#   "戻り値": ["{節の名前: ok / failed / skipped}(実行した順)"],
#   "エラー": {"ValueError": "無い節への依存", "CycleError": "依存の循環"}
# }
def run_graph(nodes: Sequence[Node], run: Callable[[Node], int]) -> dict[str, str]:
    by_name = {n.name: n for n in nodes}
    for n in nodes:
        for d in n.deps:
            if d not in by_name:
                raise ValueError(f"{n.name} の依存先がありません: {d}")
    order = tuple(graphlib.TopologicalSorter({n.name: n.deps for n in nodes}).static_order())
    status: dict[str, str] = {}
    for name in order:
        node = by_name[name]
        if any(status[d] != "ok" for d in node.deps):
            status[name] = "skipped"
        else:
            status[name] = "ok" if run(node) == 0 else "failed"
    return status


# {
#   "責務": {"alerts": "人が見る必要のある変化を行にする"},
#   "引数": {"status": "節ごとの結果", "before": "前の判定", "after": "後の判定"},
#   "戻り値": ["引き継ぎの行。前の状態がない判定は変化に数えない"]
# }
def alerts(status: dict, before: dict, after: dict) -> list[str]:
    label = {"failed": "失敗", "skipped": "飛ばし"}
    out = [f"{label[v]}: {k}" for k, v in status.items() if v in label]
    for key, now in after.items():
        if key in before and before[key] != now:
            out.append(f"判定の変化: {key} {before[key]}→{now}")
    return out
