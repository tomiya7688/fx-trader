import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync-start.sh"


# {
#   "責務": {"find_bash": "同期のスクリプトを実行するbashの場所を返す"},
#   "処理": [
#     "Windowsでは、名前だけで起動するとSystem32のWSLが選ばれるため、gitに付属するbashを探す"
#   ],
#   "引数": {},
#   "戻り値": {"path": "bashの場所。なければNone"}
# }
def find_bash():
    if os.name != "nt":
        return shutil.which("bash")
    git_path = shutil.which("git")
    if git_path is None:
        return None
    found = (parent / "bin" / "bash.exe" for parent in Path(git_path).parents)
    return next((str(path) for path in found if path.is_file()), None)


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="bashがない")


# {
#   "責務": {"clean_env": "利用者のgitの設定を読まない環境変数を作る"},
#   "処理": ["Windowsではgitを見つけるために元のPATHを残す"],
#   "引数": {"home": "HOMEにするフォルダ"},
#   "戻り値": {"env": "環境変数"}
# }
def clean_env(home):
    base = dict(os.environ) if os.name == "nt" else {"PATH": "/usr/bin:/bin:/usr/local/bin"}
    return base | {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_CONFIG_NOSYSTEM": "1",
        "HOME": str(home),
    }


# {
#   "責務": {"git": "指定のフォルダでgitを実行して、標準出力を返す"},
#   "引数": {"cwd": "フォルダ", "args": "gitの引数"},
#   "戻り値": {"text": "標準出力"}
# }
def git(cwd, *args):
    done = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        encoding="utf-8",
        env=clean_env(cwd),
    )
    return done.stdout


# {
#   "責務": {"repos": "遠隔と、クラウド側の作業用の複製と、ローカル側の複製を作る"},
#   "処理": ["遠隔にmainを作る", "クラウド側の複製でccrのブランチを作って共通の履歴を持たせる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": ["遠隔", "クラウド側の複製", "ローカル側の複製"]
# }
@pytest.fixture
def repos(tmp_path):
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    local = tmp_path / "local"
    git(tmp_path, "clone", str(remote), str(local))
    (local / "a.txt").write_text("a\n")
    (local / "b.txt").write_text("b\n")
    git(local, "add", ".")
    git(local, "commit", "-m", "first")
    git(local, "push", "origin", "HEAD:main")
    cloud = tmp_path / "cloud"
    git(tmp_path, "clone", str(remote), str(cloud))
    git(cloud, "checkout", "-b", "ccr-test")
    return remote, cloud, local


# {
#   "責務": {"run": "同期のスクリプトを実行して、終了コードと出力を返す"},
#   "引数": {"cwd": "実行するフォルダ", "args": "スクリプトの引数"},
#   "戻り値": ["終了コード", "出力"]
# }
def run(cwd, *args):
    done = subprocess.run(
        [BASH, str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        env=clean_env(cwd),
    )
    return done.returncode, done.stdout + done.stderr


def push_local(local, name, text):
    (local / name).write_text(text)
    git(local, "add", ".")
    git(local, "commit", "-m", f"edit {name}")
    git(local, "push", "origin", "HEAD:main")


def test_up_to_date(repos):
    _, cloud, _ = repos
    code, out = run(cloud)
    assert code == 0
    assert "取り込み済み" in out


def test_behind_without_conflict_is_merged(repos):
    _, cloud, local = repos
    push_local(local, "c.txt", "c\n")
    code, out = run(cloud)
    assert code == 0
    assert "取り込みました" in out
    assert (cloud / "c.txt").exists()


def test_check_mode_reports_without_merging(repos):
    _, cloud, local = repos
    push_local(local, "c.txt", "c\n")
    code, out = run(cloud, "--check")
    assert code == 10
    assert "取り込みません" in out
    assert not (cloud / "c.txt").exists()


def test_conflict_is_reported_and_not_merged(repos):
    _, cloud, local = repos
    push_local(local, "a.txt", "local change\n")
    (cloud / "a.txt").write_text("cloud change\n")
    git(cloud, "commit", "-am", "cloud edit")
    code, out = run(cloud)
    assert code == 20
    assert "衝突" in out
    assert "a.txt" in out
    assert (cloud / "a.txt").read_text() == "cloud change\n"
    # 両側が触ったファイルとして表示される
    assert "両側が触ったファイル" in out


def test_dirty_tree_stops_without_changes(repos):
    _, cloud, local = repos
    push_local(local, "c.txt", "c\n")
    (cloud / "a.txt").write_text("dirty\n")
    code, out = run(cloud)
    assert code == 30
    assert (cloud / "a.txt").read_text() == "dirty\n"
    assert not (cloud / "c.txt").exists()


def test_local_side_uses_latest_cloud_branch(repos):
    _, cloud, local = repos
    (cloud / "d.txt").write_text("d\n")
    git(cloud, "add", ".")
    git(cloud, "commit", "-m", "cloud work")
    git(cloud, "push", "origin", "ccr-test")
    git(local, "checkout", "main")
    code, out = run(local, "--check")
    assert code == 10
    assert "origin/ccr-test" in out


def test_missing_base_fails(repos):
    _, cloud, _ = repos
    code, out = run(cloud, "--base", "origin/nothing")
    assert code == 2
    assert "見つかりません" in out


def test_base_without_value_fails(repos):
    _, cloud, local = repos
    push_local(local, "c.txt", "c")
    code, out = run(cloud, "--base")
    assert code == 2
    assert "値が必要" in out
    assert not (cloud / "c.txt").exists()


# {
#   "責務": {
#     "test_declarations_are_shown_from_the_claim_files": "相手の側の作業中の宣言を表示する"
#   },
#   "引数": {"repos": "遠隔と2つの複製"},
#   "戻り値": []
# }
def test_declarations_are_shown_from_the_claim_files(repos):
    _, cloud, local = repos
    claims = local / "docs" / "workflow" / "claims"
    claims.mkdir(parents=True)
    (claims / "doing.md").write_text("状態: 作業中", encoding="utf-8")
    (claims / "done.md").write_text("状態: 完了 2026-12-01", encoding="utf-8")
    git(local, "add", ".")
    git(local, "commit", "-m", "claims")
    git(local, "push", "origin", "HEAD:main")
    code, out = run(cloud, "--check")
    assert code == 10
    assert "docs/workflow/claims/doing.md" in out
    assert "done.md" not in out.split("相手側の作業の宣言")[1].split("衝突")[0]
    run(cloud)
    code, out = run(cloud)
    assert code == 0
    assert "worklog.py claims" in out and "ACTIVE_WORK" not in out


# {
#   "責務": {"run_ps1": "Windows用の同期のスクリプトを実行して、終了コードと出力を返す"},
#   "引数": {"cwd": "実行するフォルダ", "args": "スクリプトの引数"},
#   "戻り値": ["終了コード", "出力"]
# }
def run_ps1(cwd, *args):
    shell = shutil.which("pwsh")
    if shell is None:
        pytest.skip("pwshがない")
    done = subprocess.run(
        [shell, "-NoProfile", "-File", str(SCRIPT.with_suffix(".ps1")), *args],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=clean_env(cwd),
    )
    return done.returncode, done.stdout + done.stderr


# {
#   "責務": {
#     "test_powershell_script_shows_declarations_and_keeps_exit_codes": "Windows版の動作"
#   },
#   "引数": {"repos": "遠隔と2つの複製"},
#   "戻り値": []
# }
def test_powershell_script_shows_declarations_and_keeps_exit_codes(repos):
    _, cloud, local = repos
    claims = local / "docs" / "workflow" / "claims"
    claims.mkdir(parents=True)
    (claims / "doing.md").write_text("状態: 作業中", encoding="utf-8")
    (claims / "done.md").write_text("状態: 完了 2026-12-01", encoding="utf-8")
    git(local, "add", ".")
    git(local, "commit", "-m", "claims")
    git(local, "push", "origin", "HEAD:main")
    code, out = run_ps1(cloud, "-Check")
    assert code == 10, out
    assert (
        "docs/workflow/claims/doing.md" in out
        and "done.md" not in out.split("相手側の作業の宣言")[1].split("衝突")[0]
    )
    (cloud / "a.txt").write_text("dirty\n")
    code, out = run_ps1(cloud)
    assert code == 30, out
    git(cloud, "checkout", "--", "a.txt")
    code, out = run_ps1(cloud)
    assert code == 0, out
    code, out = run_ps1(cloud)
    assert code == 0 and "worklog.py claims" in out and "ACTIVE_WORK" not in out
    code, out = run_ps1(cloud, "-Base", "origin/nothing")
    assert code == 2, out
