"""手順のグラフ(runtime/dag.py)が、上流の失敗で下流を止めることを確かめます。"""

import graphlib

import pytest

from fx_trader.runtime import dag

N = dag.Node


# {
#   "責務": {"test_failed_upstream_skips_downstream": "失敗の下流は実行せず、他は実行する"},
#   "引数": {},
#   "戻り値": []
# }
def test_failed_upstream_skips_downstream():
    nodes = [N("judge", ("d3",)), N("d3", ("bars", "ratio")), N("bars"), N("ratio"), N("rec")]
    ran = []

    def run(node):
        ran.append(node.name)
        return 1 if node.name == "bars" else 0

    got = dag.run_graph(nodes, run)
    assert "d3" not in ran and "judge" not in ran
    assert {"bars", "ratio", "rec"} <= set(ran)
    assert got == {
        "bars": "failed",
        "ratio": "ok",
        "rec": "ok",
        "d3": "skipped",
        "judge": "skipped",
    }


# {
#   "責務": {"test_order_follows_dependencies": "依存する節は、上流の後に実行する"},
#   "引数": {},
#   "戻り値": []
# }
def test_order_follows_dependencies():
    ran = []
    dag.run_graph([N("b", ("a",)), N("a")], lambda n: ran.append(n.name) or 0)
    assert ran == ["a", "b"]


# {
#   "責務": {"test_bad_graph_is_rejected": "循環と、無い節への依存は、何も実行する前に失敗する"},
#   "引数": {},
#   "戻り値": []
# }
def test_bad_graph_is_rejected():
    ran = []
    run = lambda n: ran.append(n.name) or 0  # noqa: E731
    with pytest.raises(graphlib.CycleError):
        dag.run_graph([N("a", ("b",)), N("b", ("a",))], run)
    with pytest.raises(ValueError, match="x"):
        dag.run_graph([N("a", ("x",))], run)
    assert ran == []


# {
#   "責務": {"test_alerts": "失敗と飛ばし、判定の変化を引き継ぎの行にする。変化がなければ空"},
#   "引数": {},
#   "戻り値": []
# }
def test_alerts():
    status = {"bars": "ok", "d3": "ok"}
    same = {"r": "未判定"}
    assert dag.alerts(status, same, same) == []
    got = dag.alerts({"bars": "failed", "d3": "skipped"}, same, {"r": "合格"})
    assert any("bars" in x for x in got)
    assert any("d3" in x for x in got)
    assert any("未判定→合格" in x for x in got)
    assert dag.alerts(status, {}, {"r": "未判定"}) == []
