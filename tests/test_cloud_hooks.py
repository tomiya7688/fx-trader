import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / ".claude" / "hooks"


# {
#   "責務": {"run_hook": "UTF-8の指定がない環境で、フックに入力を渡して実行する"},
#   "処理": ["文字コードを指定する環境変数を除き、Windowsの既定の文字コードで動かす"],
#   "引数": {"name": "フックのファイル名", "payload": "入力のJSON"},
#   "戻り値": {"done": "実行の結果(出力はバイト列)"}
# }
def run_hook(name, payload):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    return subprocess.run(
        [sys.executable, str(HOOKS / name)],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        env=env,
    )


@pytest.mark.parametrize("prompt", ["次", " 次へ ", "next"])
def test_next_prompt_adds_the_cycle_as_utf8(prompt):
    done = run_hook("prompt_cloud.py", {"prompt": prompt})
    assert done.returncode == 0
    text = json.loads(done.stdout.decode("utf-8"))["hookSpecificOutput"]["additionalContext"]
    for word in ("調査", "収集", "分析", "提案", "選択", "実装", "修正", "調整", "強化", "統合"):
        assert word in text
    # 広げても、守る境界は残す
    assert "実注文と送金はしない" in text
    assert "破壊的操作" in text


def test_other_prompt_adds_nothing():
    done = run_hook("prompt_cloud.py", {"prompt": "次の資料を読んで"})
    assert (done.returncode, done.stdout) == (0, b"")


def test_guard_reason_is_readable_utf8():
    done = run_hook("guard_cloud.py", {"tool_name": "Bash", "tool_input": {"command": "sleep 60"}})
    assert done.returncode == 2, done.stderr
    assert "待" in done.stderr.decode("utf-8") or "sleep" in done.stderr.decode("utf-8")


def test_guard_allows_a_plain_command():
    done = run_hook(
        "guard_cloud.py", {"tool_name": "Bash", "tool_input": {"command": "git status"}}
    )
    assert (done.returncode, done.stderr) == (0, b"")


# {
#   "責務": {"test_guard_checks_japanese_commands": "日本語を含むコマンドでも検査を省かない"},
#   "処理": ["Windowsの既定の文字コードで読めない並びになる日本語を含めて確かめる"],
#   "引数": {"text": "コミットの説明に入れる日本語"},
#   "戻り値": []
# }
@pytest.mark.parametrize("text", ["説明", "取り込みの完了を記録する", "能表①〜…の一覧を直す"])
def test_guard_checks_japanese_commands(text):
    # 手元の絶対パスの形は、このファイルに直接書かずに作る
    local = "C:" + chr(92) + "Users" + chr(92) + "someone" + chr(92) + "notes.txt"
    command = f'git commit -m "{text}" -- "{local}"'
    done = run_hook("guard_cloud.py", {"tool_name": "Bash", "tool_input": {"command": command}})
    assert done.returncode == 2, done.stderr.decode("utf-8", "replace")
    assert "絶対パス" in done.stderr.decode("utf-8")


@pytest.mark.parametrize("prompt", ["次", "次\n追加の指示", "設計者\n続き", "続き"])
def test_every_continuation_runs_the_designer_cycle(prompt):
    done = run_hook("prompt_cloud.py", {"prompt": prompt})
    text = json.loads(done.stdout.decode("utf-8"))["hookSpecificOutput"]["additionalContext"]
    for word in ("designer-cycle", "docs/workflow/designer.md", "haiku", "提案"):
        assert word in text


def test_designer_agents_declare_their_models():
    root = HOOKS.parent
    for name, model in (
        ("design-scout", "haiku"),
        ("design-proposer", "sonnet"),
        ("design-critic", "opus"),
    ):
        head = (root / "agents" / f"{name}.md").read_text(encoding="utf-8").split("---")[1]
        assert f"name: {name}" in head and f"model: {model}" in head
        # 設計の下働きは読み取りだけ(編集と入れ子の起動をさせない)
        tools = next(line for line in head.splitlines() if line.startswith("tools:"))
        assert not any(t in tools for t in ("Edit", "Write", "Bash", "Agent"))
