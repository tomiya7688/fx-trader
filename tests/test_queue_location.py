"""共通キューの場所の決め方を確かめる（起動スクリプトが環境変数を優先すること）。"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PWSH = shutil.which("pwsh")
_NEEDS_PWSH = pytest.mark.skipif(
    PWSH is None or sys.platform != "win32", reason="Windowsのpwshが必要"
)

# 本物の共通キューの代わりに、呼ばれたことを印として書く仮のキュー
_FAKE_QUEUE = (
    "param($Resource, $Project, $WorkDir, $Priority, $Command)\n"
    "Set-Content -Path (Join-Path $WorkDir 'queue_used.txt') -Value 'used'\n"
    "exit 0\n"
)


# {
#    "責務": {
#      "_project": "学習の起動スクリプトを写した作業フォルダを作る"
#    },
#    "処理": [
#      "fx_traderの作業フォルダにtrain-queued.ps1を写す",
#      "仮のキューは呼び出し側で別に置く"
#    ],
#    "引数": {
#      "base": "作る先の親フォルダ"
#    },
#    "戻り値": [
#      "作業フォルダのパス"
#    ]
# }
def _project(base: Path) -> Path:
    root = base / "fx_trader"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "train-queued.ps1", root / "scripts")
    return root


# {
#    "責務": {
#      "_queue_at": "仮のキューを指定の場所へ置く"
#    },
#    "処理": [
#      "親フォルダを作り、Invoke-SharedQueue.ps1の仮の内容を書く"
#    ],
#    "引数": {
#      "folder": "置く場所"
#    },
#    "戻り値": []
# }
def _queue_at(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Invoke-SharedQueue.ps1").write_text(_FAKE_QUEUE, encoding="utf-8")


# {
#    "責務": {
#      "_run": "学習の起動スクリプトを1回動かす"
#    },
#    "処理": [
#      "環境変数を渡して pwsh -File で train-queued.ps1 を起動する"
#    ],
#    "引数": {
#      "root": "作業フォルダ",
#      "env": "追加する環境変数"
#    },
#    "戻り値": [
#      "終了コード"
#    ]
# }
def _run(root: Path, env: dict) -> int:
    # 利用者の環境に残っている SHARED_QUEUE_HOME は、試験の条件に混ぜない
    full = {k: v for k, v in os.environ.items() if k != "SHARED_QUEUE_HOME"}
    full.update(env)
    done = subprocess.run(
        [
            PWSH,
            "-NoProfile",
            "-File",
            str(root / "scripts" / "train-queued.ps1"),
            "-Symbol",
            "USD_JPY",
            "-Horizon",
            "15",
            "-Source",
            "gmo_fx",
            "-Method",
            "all",
        ],
        capture_output=True,
        timeout=120,
        env=full,
    )
    return done.returncode


# {
#    "責務": {
#      "test_queue_home_env_is_used": "環境変数で指定した場所のキューが使われることを確かめる"
#    },
#    "処理": [
#      "SHARED_QUEUE_HOMEに仮のキューを置いて起動し、印が書かれたことを見る"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
def test_queue_home_env_is_used(tmp_path):
    root = _project(tmp_path / "work")
    queue_dir = tmp_path / "elsewhere" / "queue"
    _queue_at(queue_dir)

    assert _run(root, {"SHARED_QUEUE_HOME": str(queue_dir)}) == 0
    assert (root / "queue_used.txt").exists()


# {
#    "責務": {
#      "test_default_sibling_queue_is_used_without_env":
#        "環境変数が無い時は同じ階層の既定の場所のキューが使われることを確かめる"
#    },
#    "処理": [
#      "既定の場所に仮のキューを置き、環境変数無しで起動して印を見る"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
def test_default_sibling_queue_is_used_without_env(tmp_path):
    root = _project(tmp_path / "work")
    _queue_at(tmp_path / "work" / "small_projects" / "shared-queue")

    assert _run(root, {}) == 0
    assert (root / "queue_used.txt").exists()


# {
#    "責務": {
#      "test_env_overrides_default_and_missing_fails":
#        "環境変数が指す場所に無ければ、既定の場所があっても失敗することを確かめる"
#    },
#    "処理": [
#      "既定の場所に仮のキューを置き、環境変数で存在しない場所を指して起動する"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
def test_env_overrides_default_and_missing_fails(tmp_path):
    root = _project(tmp_path / "work")
    _queue_at(tmp_path / "work" / "small_projects" / "shared-queue")

    assert _run(root, {"SHARED_QUEUE_HOME": str(tmp_path / "nowhere")}) == 1
    assert not (root / "queue_used.txt").exists()


# {
#    "責務": {
#      "test_blank_env_falls_back_to_default":
#        "空白だけの環境変数は未設定と同じく既定の場所へ戻ることを確かめる"
#    },
#    "処理": [
#      "既定の場所に仮のキューを置き、空白だけのSHARED_QUEUE_HOMEで起動して印を見る"
#    ],
#    "引数": {
#      "tmp_path": "作業フォルダ"
#    },
#    "戻り値": []
# }
@_NEEDS_PWSH
def test_blank_env_falls_back_to_default(tmp_path):
    root = _project(tmp_path / "work")
    _queue_at(tmp_path / "work" / "small_projects" / "shared-queue")

    assert _run(root, {"SHARED_QUEUE_HOME": "   "}) == 0
    assert (root / "queue_used.txt").exists()
