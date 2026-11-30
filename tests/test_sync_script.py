import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync-start.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bashがない")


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
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(cwd),
        },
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
        ["bash", str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(cwd),
        },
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
