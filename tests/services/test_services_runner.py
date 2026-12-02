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
