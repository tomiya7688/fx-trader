"""毎日の前向きの確認が、比率の取り込みの範囲と銘柄を正しく作ることを確かめます。"""

import datetime as dt
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _daily():
    spec = importlib.util.spec_from_file_location(
        "daily_forward", ROOT / "scripts" / "ops" / "daily_forward.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_metrics_step_covers_recent_days": "直近の日を、昨日まで取り込む"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_metrics_step_covers_recent_days(tmp_path):
    folder = tmp_path / "metrics"
    (folder / "ETHUSDT").mkdir(parents=True)
    (folder / "BTCUSDT").mkdir()
    cmd = list(_daily().metrics_step(folder, dt.date(2026, 12, 4)).cmd)
    assert cmd[cmd.index("--start") + 1] == "2026-11-27"
    assert cmd[cmd.index("--end") + 1] == "2026-12-03"
    assert cmd[cmd.index("--symbols") + 1 :] == ["BTCUSDT", "ETHUSDT"]
    assert cmd[cmd.index("--out") + 1] == tmp_path.as_posix()


# {
#   "責務": {"test_metrics_step_without_folder": "置き場がなければ、手順を作らない"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_metrics_step_without_folder(tmp_path):
    assert _daily().metrics_step(tmp_path / "none", dt.date(2026, 12, 4)) is None


# {
#   "責務": {"test_graph_stops_judge_when_inputs_fail": "判定と3規則の依存を確かめる"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_graph_stops_judge_when_inputs_fail(tmp_path):
    (tmp_path / "metrics" / "BTCUSDT").mkdir(parents=True)
    nodes = {n.name: n for n in _daily().graph(tmp_path / "metrics", dt.date(2026, 12, 4))}
    assert set(nodes["3規則の前向き"].deps) == {"約定の足の取り込み", "ロング/ショート比の取り込み"}
    assert nodes["局面仮説の判定"].deps == ("3規則の前向き",)
    assert nodes["先行遅行 rule2"].deps == ("約定の足の取り込み",)
    assert nodes["記録の稼働"].deps == ()
    assert nodes["記録の控えの確認"].deps == ()
    assert nodes["記録の控えの確認"].cmd[-1] == "--check"
    settle = nodes["決済日の前向き"]
    assert settle.deps == ()
    assert "scripts/research/flow_forward_run.py" in settle.cmd
    assert settle.cmd[settle.cmd.index("--out") + 1] == "results/flows/forward_daily.jsonl"
    early = nodes["決済日の早い版の日数"]
    # 前向きの記録が失敗した日は、古い記録で固定の判定を作らない
    assert early.deps == ("決済日の前向き",)
    assert early.cmd[1:3] == ("scripts/research/settle_early_run.py", "judge")
    assert early.cmd[-1] == "results/flows/forward_daily.jsonl"
    cost = nodes["決済日の執行の費用の日数"]
    assert cost.deps == ("決済日の前向き",)
    assert cost.cmd[1] == "scripts/ops/settle_cost_judge.py"
    assert cost.cmd[-1] == "results/flows/forward_daily.jsonl"
    carry = nodes["ペソ円キャリーの記録"]
    # 金利は依存に入れない。取り込みが失敗しても、記録の検査(金利が184日以上古い等)で判断する
    assert set(carry.deps) == {"約定の足の取り込み", "VIXの取り込み"}
    assert "carry-forward" in carry.cmd
    assert nodes["VIXの取り込み"].cmd[-1] == "^VIX"
    assert "IR3TIB01MXM156N" in nodes["金利の取り込み"].cmd[-1]
    allocator = nodes["配分器の前向き"]
    # 読む2つの記録が失敗した日は、古い入力で数えない
    assert set(allocator.deps) == {"ペソ円キャリーの記録", "決済日の前向き"}
    assert allocator.cmd[1:] == ("scripts/ops/allocator_forward.py",)
    order = list(nodes)
    assert all(order.index(d) < order.index("配分器の前向き") for d in allocator.deps)
    rebound = nodes["急落後の反発の前向き"]
    # 足の取り込みが失敗した日は、足りない足で合図を作らない
    assert rebound.deps == ("約定の足の取り込み",)
    assert rebound.cmd[1:] == ("scripts/research/xrp_forward_run.py",)


# {
#   "責務": {"test_rate_failure_keeps_carry": "金利の失敗で記録と配分器を飛ばさない"},
#   "処理": ["金利の節だけ失敗させて依存の順に実行する", "記録と配分器の状態を読む"],
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_rate_failure_keeps_carry(tmp_path):
    from fx_trader.runtime import dag

    daily = _daily()
    (tmp_path / "metrics" / "BTCUSDT").mkdir(parents=True)
    nodes = daily.graph(tmp_path / "metrics", dt.date(2026, 12, 23))
    status = dag.run_graph(nodes, lambda n: 1 if n.name == daily.RATES else 0)
    assert status[daily.RATES] == "failed"
    assert status["ペソ円キャリーの記録"] == "ok"
    assert status["配分器の前向き"] == "ok"


# {
#   "責務": {"test_interrupted_run_is_not_reported_ok": "途中で落ちた実行は、前の成功を残さない"},
#   "引数": {"tmp_path": "一時の置き場", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_interrupted_run_is_not_reported_ok(tmp_path, monkeypatch):
    run = _daily()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    run.STATUS.parent.mkdir(parents=True)
    run.STATUS.write_text('{"ran_at": "2026-12-03T00:00:00+00:00", "alerts": []}', "utf-8")

    def boom(*_):
        raise RuntimeError("途中で停止")

    monkeypatch.setattr(run.dag, "run_graph", boom)
    with pytest.raises(RuntimeError):
        run.main()
    body = json.loads(run.STATUS.read_text(encoding="utf-8"))
    assert body["alerts"] == ["実行が終わっていません(途中で停止した可能性があります)"]


# {
#   "責務": {"test_slow_node_is_failed": "時間切れの手順は失敗にして、先へ進む"},
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_slow_node_is_failed(monkeypatch):
    run = _daily()
    monkeypatch.setattr(run, "NODE_TIMEOUT_S", 1)
    record: dict = {}
    node = run.dag.Node("遅い", (), (run.PY, "-c", "import time; time.sleep(30)"), 3)
    assert run.run_node(node, record) != 0
    assert "時間切れ" in record["遅い"]["tail"][-1]


# {
#   "責務": {"test_fixed_judgements_are_listed": "固定する判定の状態を一覧に出し、変化を知らせる"},
#   "引数": {"tmp_path": "一時の置き場", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_fixed_judgements_are_listed(tmp_path, monkeypatch):
    run = _daily()
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "results" / "flows"
    folder.mkdir(parents=True)
    saved = folder / "settle_cost_judge.json"
    saved.write_text('{"state": "未判定"}', "utf-8")
    before = run.verdicts()
    assert before == {"決済日の執行の費用": "未判定"}
    saved.write_text('{"state": "外す"}', "utf-8")
    assert run.dag.alerts({}, before, run.verdicts()) == [
        "判定の変化: 決済日の執行の費用 未判定→外す"
    ]
