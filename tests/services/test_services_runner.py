from pathlib import Path

import pytest

from fx_trader.services import control, runner
from fx_trader.services.registry import Service

SVC = [Service("price", "価格", ("record",), ("price",)), Service("paper", "仮想", ("paper",), ())]


def test_unknown_service_name_is_rejected():
    with pytest.raises(ValueError, match="未知のサービス"):
        runner.act("start", ["nope"], SVC, Path("."), Path("."))


def test_start_skips_running_and_restart_kills_then_starts(monkeypatch):
    procs = [{"ProcessId": 7, "CommandLine": "x -m fx_trader record"}]
    killed, started = [], []
    monkeypatch.setattr(control, "list_processes", lambda: procs)
    monkeypatch.setattr(control, "kill_pid", killed.append)
    monkeypatch.setattr(control, "start_service", lambda s, r, d: started.append(s.name) or 99)
    assert runner.act("start", ["price"], SVC, Path("."), Path(".")) == [
        "price: すでに動いています"
    ]
    assert started == []
    out = runner.act("restart", ["price"], SVC, Path("."), Path("."))
    assert killed == [7] and started == ["price"]
    assert out == ["price: 停止しました(1個)", "price: 起動しました(PID 99)"]


def test_render_has_one_line_per_service():
    rows = [control.ServiceStatus("price", "価格", "固まり", (1, 2), 9000)]
    assert runner.render(rows) == ["固まり price 価格 最後の保存 9000s PID 1,2"]


def test_watch_does_nothing_when_process_list_is_unavailable(monkeypatch, tmp_path):
    # 一覧が取れない時に起動すると、記録が二重になります
    started = []
    monkeypatch.setattr(runner, "snapshot", lambda services, data: ([], [], []))
    monkeypatch.setattr(runner.control, "start_service", lambda *a: started.append(a))
    svc = Service(name="price", title="price", args=("record",), freshness=())
    lines = runner.act("watch", [], [svc], tmp_path, tmp_path)
    assert started == []
    assert "何もしません" in lines[0]


def test_watch_loop_survives_error_and_gives_started_service_grace(monkeypatch, tmp_path):
    svc = Service(name="price", title="price", args=("record",), freshness=())
    seen = []

    def fake_act(action, names, services, root, data):
        seen.append(list(names))
        if len(seen) == 1:
            raise OSError("drive gone")
        if len(seen) == 2:
            return ["price: 停止だったので再起動しました"]
        if len(seen) == 3:
            return ["全て稼働中です"]
        raise KeyboardInterrupt

    clock = iter([0.0, 60.0, 120.0, 500.0, 560.0])
    monkeypatch.setattr(runner, "act", fake_act)
    monkeypatch.setattr(runner, "load_registry", lambda path: [svc])
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    with pytest.raises(KeyboardInterrupt):
        runner.run("watch", ["price"], tmp_path / "s.toml", tmp_path, tmp_path, loop_s=60)
    # 起動した直後の回は対象から外し(呼ばない)、猶予の後に戻します
    assert seen == [["price"]] * 4
    log = (tmp_path / "logs" / "watch.log").read_text(encoding="utf-8")
    assert "drive gone" in log and "再起動しました" in log
    assert "全て稼働中" not in log


# {
#   "責務": {"test_nothing_is_started_when_process_list_is_empty": "一覧が空なら何もしない"},
#   "引数": {"monkeypatch": "pytestの差し替え", "action": "操作"},
#   "戻り値": []
# }
@pytest.mark.parametrize("action", ["start", "stop", "restart"])
def test_nothing_is_started_when_process_list_is_empty(monkeypatch, action):
    called = []
    monkeypatch.setattr(control, "list_processes", lambda: [])
    monkeypatch.setattr(control, "kill_pid", called.append)
    monkeypatch.setattr(control, "start_service", lambda s, r, d: called.append(s.name))
    out = runner.act(action, ["price"], SVC, Path("."), Path("."))
    assert called == []
    assert out == ["price: プロセスの一覧が取れないため、何もしません"]
