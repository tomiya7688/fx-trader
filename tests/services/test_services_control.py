import os
import subprocess
import sys
from pathlib import Path

import pytest

from fx_trader.freshness import Status as Freshness
from fx_trader.services import control
from fx_trader.services.registry import Service, load_registry


def _svc(name="price", args=("record",), fresh=("price",)):
    return Service(name=name, title=name, args=tuple(args), freshness=tuple(fresh))


def _proc(pid, tail):
    return {"ProcessId": pid, "CommandLine": f'"C:/x/python.exe" -X utf8 -u -m fx_trader {tail}'}


def test_registry_loads_all_services(tmp_path: Path):
    path = tmp_path / "s.toml"
    path.write_text(
        '[[service]]\nname="price"\ntitle="価格"\nargs=["record"]\nfreshness=["price"]\n'
        '[[service]]\nname="paper"\ntitle="仮想取引"\nargs=["paper"]\n',
        encoding="utf-8",
    )
    got = load_registry(path)
    assert [s.name for s in got] == ["price", "paper"]
    assert got[1].freshness == ()


def test_repo_registry_has_every_long_running_service():
    got = {s.name for s in load_registry(Path("config/services.toml"))}
    assert {"price", "book", "leadlag", "paper"} <= got


def test_find_matches_only_exact_command_not_prefix_of_other():
    # record は record-book と record-leadlag に誤って一致しない
    procs = [_proc(1, "record"), _proc(2, "record-book"), _proc(3, "record-leadlag --db x")]
    assert control.find_pids(_svc(), procs) == [1]
    assert control.find_pids(_svc("book", ("record-book",)), procs) == [2]
    assert control.find_pids(_svc("leadlag", ("record-leadlag",)), procs) == [3]


def test_launcher_and_child_both_counted():
    procs = [_proc(10, "record"), _proc(11, "record")]
    assert control.find_pids(_svc(), procs) == [10, 11]


def test_status_states():
    svc = _svc()
    fresh_ok = [Freshness(name="price", age_s=3, stopped=False, groups={}, error="")]
    fresh_old = [Freshness(name="price", age_s=9000, stopped=True, groups={}, error="")]
    procs = [_proc(1, "record")]
    assert control.status([svc], procs, fresh_ok)[0].state == "稼働"
    assert control.status([svc], procs, fresh_old)[0].state == "固まり"
    assert control.status([svc], [], fresh_old)[0].state == "停止"


def test_service_without_freshness_is_running_when_process_exists():
    svc = _svc("paper", ("paper",), ())
    assert control.status([svc], [_proc(5, "paper")], [])[0].state == "稼働"


def test_restart_stops_then_starts_and_watch_acts_only_on_bad_services():
    killed, started = [], []
    ok = _svc("book", ("record-book",), ("book",))
    stuck = _svc("price")
    dead = _svc("leadlag", ("record-leadlag",), ("leadlag-lead",))
    procs = [_proc(1, "record-book"), _proc(2, "record")]
    fresh = [
        Freshness(name="book", age_s=1, stopped=False, groups={}, error=""),
        Freshness(name="price", age_s=9999, stopped=True, groups={}, error=""),
        Freshness(name="leadlag-lead", age_s=None, stopped=True, groups={}, error=""),
    ]
    acts = control.watch_once(
        [ok, stuck, dead], procs, fresh, kill=killed.append, start=lambda s: started.append(s.name)
    )
    assert sorted(a[0] for a in acts) == ["leadlag", "price"]
    assert killed == [2]  # 固まりだけ止める。停止中は止める相手がいない
    assert sorted(started) == ["leadlag", "price"]


# {
#   "責務": {"test_list_processes_reads_japanese_command_line": "日本語の引数でも一覧が取れる"},
#   "処理": ["日本語の引数の子プロセスを起動する", "一覧に子の引数があることを確かめて終了する"],
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.skipif(os.name != "nt", reason="PowerShellの出力の文字コードはWindowsだけの問題")
def test_list_processes_reads_japanese_command_line():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "記録の見張り"])
    try:
        got = {int(p["ProcessId"]): p["CommandLine"] for p in control.list_processes()}
        assert "記録の見張り" in got[child.pid]
    finally:
        child.kill()
        child.wait()


# {
#   "責務": {"test_list_processes_returns_empty_on_broken_output": "壊れた出力は空にする"},
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_list_processes_returns_empty_on_broken_output(monkeypatch):
    broken = control.subprocess.CompletedProcess([], 1, stdout="警告: 取得に失敗", stderr="")
    monkeypatch.setattr(control.subprocess, "run", lambda *a, **k: broken)
    assert control.list_processes() == []
