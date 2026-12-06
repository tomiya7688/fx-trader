"""終了時の強制終了を記録する道具が、落ちた場所と終了コードを残すことを確かめます。"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ops" / "exit_crash_probe.py"
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windowsの終了の記録です")
# 監視を付けてから、指定の終わり方をする子
CHILD = """
import ctypes, os, subprocess, sys
probe = subprocess.Popen(
    [sys.executable, sys.argv[1], str(os.getpid()), sys.argv[2]],
    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
)
assert probe.stdout.readline().strip() == b"ready"
if sys.argv[3] == "abort":
    ctypes.CDLL("ucrtbase").abort()
if sys.argv[3] == "native-thread":
    # abortだけを実行する素のスレッド。スタックが浅く、読み取りがページの境界を越えやすい
    k = ctypes.WinDLL("kernel32")
    k.CreateThread.restype = ctypes.c_void_p
    abort = ctypes.cast(ctypes.CDLL("ucrtbase").abort, ctypes.c_void_p)
    thread = k.CreateThread(None, 0, abort, None, 0, None)
    k.WaitForSingleObject(ctypes.c_void_p(thread), 30000)
"""


# {
#   "責務": {"report": "監視を付けた子を指定の終わり方で終わらせ、記録を読む"},
#   "引数": {"tmp_path": "一時の置き場", "how": "終わり方(abortか通常)"},
#   "戻り値": ["子の終了コード", "記録の本文"]
# }
def report(tmp_path, how: str) -> tuple[int, str]:
    out = tmp_path / "crash.txt"
    code = subprocess.run(
        [sys.executable, "-c", CHILD, str(SCRIPT), str(out), how],
        capture_output=True,
        timeout=60,
    ).returncode
    # 監視の側が最後の行を書くまで待つ
    subprocess.run(
        [sys.executable, str(SCRIPT), "--wait", str(out)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    return code, out.read_text(encoding="utf-8")


def test_native_abort_leaves_code_and_module(tmp_path):
    code, text = report(tmp_path, "abort")
    assert code != 0
    assert "exception code=0xC0000409" in text
    assert "ucrtbase" in text.lower()
    assert "stack:" in text


def test_normal_exit_records_only_the_exit_code(tmp_path):
    code, text = report(tmp_path, "normal")
    assert code == 0
    assert "exception" not in text
    assert "exit code=0x00000000" in text


def test_shallow_thread_stack_still_lists_the_callers(tmp_path):
    _, text = report(tmp_path, "native-thread")
    line = next(x for x in text.splitlines() if x.startswith("stack:"))
    assert "ntdll" in line.lower()
