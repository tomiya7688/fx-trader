"""手元のmainの同期(scripts/sync_main.py)のテスト。docs/workflow/worklog.md。"""

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync_main.py"


def _module():
    spec = importlib.util.spec_from_file_location("sync_main", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(cwd, *args):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True)
    return done.stdout.decode().strip()


def _commit(cwd, name, text):
    (cwd / name).write_text(text, encoding="utf-8")
    _git(cwd, "add", "--", name)
    _git(cwd, "commit", "-qm", f"add {name}")


@pytest.fixture
def repos(tmp_path):
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    made = []
    for name in ("main", "other"):
        _git(tmp_path, "clone", "-q", str(origin), name)
        repo = tmp_path / name
        _git(repo, "config", "user.name", "t")
        _git(repo, "config", "user.email", "t@example.invalid")
        _git(repo, "config", "core.autocrlf", "false")
        if not made:
            _git(repo, "checkout", "-qB", "main")
            _commit(repo, "a.txt", "1\n")
            _git(repo, "push", "-q", "origin", "main")
        made.append(repo)
    return made


def _push(other, name, text):
    _commit(other, name, text)
    _git(other, "push", "-q", "origin", "main")


def test_behind_and_clean_is_fast_forwarded(repos):
    main, other = repos
    _push(other, "b.txt", "2\n")
    code, lines = _module().sync(main)
    assert code == 0, lines
    assert _git(main, "rev-parse", "HEAD") == _git(other, "rev-parse", "HEAD")


def test_unrelated_uncommitted_edit_survives_fast_forward(repos):
    main, other = repos
    _push(other, "b.txt", "2\n")
    (main / "a.txt").write_text("手元の編集\n", encoding="utf-8")
    code, _ = _module().sync(main)
    assert code == 0
    assert (main / "a.txt").read_text(encoding="utf-8") == "手元の編集\n"
    assert (main / "b.txt").exists()


def test_overlapping_uncommitted_file_stops_and_is_named(repos):
    main, other = repos
    _push(other, "日本語.txt", "origin\n")
    (main / "日本語.txt").write_text("手元\n", encoding="utf-8")
    before = _git(main, "rev-parse", "HEAD")
    code, lines = _module().sync(main)
    assert code == 1
    assert any("日本語.txt" in line for line in lines)
    assert _git(main, "rev-parse", "HEAD") == before
    assert (main / "日本語.txt").read_text(encoding="utf-8") == "手元\n"


def _ignore(repo, pattern):
    (repo / ".git" / "info" / "exclude").write_text(pattern + "\n", encoding="utf-8")


def test_ignored_local_file_that_origin_adds_stops_and_is_named(repos):
    main, other = repos
    _push(other, "秘.local", "origin\n")
    _ignore(main, "*.local")
    (main / "秘.local").write_text("手元\n", encoding="utf-8")
    before = _git(main, "rev-parse", "HEAD")
    for check in (True, False):
        code, lines = _module().sync(main, check=check)
        assert code == 1
        assert any("秘.local" in line for line in lines)
        assert _git(main, "rev-parse", "HEAD") == before
        assert (main / "秘.local").read_text(encoding="utf-8") == "手元\n"


def test_unrelated_ignored_file_does_not_block(repos):
    main, other = repos
    _push(other, "b.txt", "2\n")
    _ignore(main, "*.local")
    (main / "x.local").write_text("手元\n", encoding="utf-8")
    code, lines = _module().sync(main)
    assert code == 0, lines


def test_ignored_file_where_origin_needs_a_folder_is_kept(repos):
    main, other = repos
    (other / "d").mkdir()
    _push(other, "d/f.txt", "origin\n")
    _ignore(main, "d")
    (main / "d").write_text("手元\n", encoding="utf-8")
    before = _git(main, "rev-parse", "HEAD")
    code, lines = _module().sync(main)
    assert code == 1, lines
    assert _git(main, "rev-parse", "HEAD") == before
    assert (main / "d").read_text(encoding="utf-8") == "手元\n"


def test_merge_itself_refuses_to_overwrite_an_ignored_file(repos, monkeypatch):
    main, other = repos
    _push(other, "x.local", "origin\n")
    _ignore(main, "*.local")
    (main / "x.local").write_text("手元\n", encoding="utf-8")
    m = _module()
    monkeypatch.setattr(m, "_hidden_overlap", lambda _main: [], raising=False)
    code, lines = m.sync(main)
    assert code == 1, lines
    assert (main / "x.local").read_text(encoding="utf-8") == "手元\n"


def test_tracked_file_turned_into_folder_or_recased_does_not_block(repos):
    main, other = repos
    _git(other, "rm", "-q", "a.txt")
    (other / "a.txt").mkdir()
    _commit(other, "a.txt/f.txt", "2\n")
    _commit(other, "name.txt", "n\n")
    _git(other, "push", "-q", "origin", "main")
    assert _module().sync(main)[0] == 0
    _git(other, "mv", "name.txt", "tmp.txt")
    _git(other, "mv", "tmp.txt", "Name.txt")
    _git(other, "commit", "-qm", "recase")
    _git(other, "push", "-q", "origin", "main")
    code, lines = _module().sync(main)
    assert code == 0, lines


def test_direct_commit_on_main_is_reported_and_nothing_moves(repos):
    main, other = repos
    _push(other, "b.txt", "2\n")
    _commit(main, "c.txt", "3\n")
    before = _git(main, "rev-parse", "HEAD")
    code, lines = _module().sync(main)
    assert code == 1
    assert any("直接のコミット" in line and "1件" in line for line in lines)
    assert _git(main, "rev-parse", "HEAD") == before


def test_check_only_reports_without_moving(repos):
    main, other = repos
    _push(other, "b.txt", "2\n")
    before = _git(main, "rev-parse", "HEAD")
    code, lines = _module().sync(main, check=True)
    assert code == 1 and any("遅れ1件" in line for line in lines)
    assert _git(main, "rev-parse", "HEAD") == before


def test_works_from_another_worktree_and_level_main_is_quiet(repos, tmp_path):
    main, _ = repos
    linked = tmp_path / "linked"
    _git(main, "worktree", "add", "-q", "-b", "topic", str(linked))
    m = _module()
    assert m.sync(linked)[0] == 0
    assert m.warning(linked) == []


def test_warning_names_both_counts(repos):
    main, other = repos
    _push(other, "b.txt", "2\n")
    _commit(main, "c.txt", "3\n")
    _git(main, "fetch", "-q")
    text = "\n".join(_module().warning(main))
    assert "遅れ1件" in text and "直接のコミット1件" in text
