"""チャット間の連携の受け箱(scripts/coord_inbox.py と worklog.py の宛先・回送)のテスト。

設計: docs/workflow/roles.md の「チャット間の届け方」。
"""

import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
T0 = dt.datetime(2026, 12, 6, 10, 0, tzinfo=dt.UTC)


# {
#   "責務": {"_load": "scripts の台本を名前で読み込む"},
#   "引数": {"name": "台本の名前(拡張子なし)"},
#   "戻り値": ["読み込んだモジュール"]
# }
def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {
#   "責務": {"_roles": "テスト用の担当の決まりを書く"},
#   "引数": {"root": "プロジェクト"},
#   "戻り値": []
# }
def _roles(root: Path) -> None:
    (root / "config").mkdir(parents=True, exist_ok=True)
    rows = [
        ("統合・設計", "docs/features/"),
        ("研究", "scripts/research/"),
        ("運用", "scripts/ops/"),
        ("配分・前向き", "src/fx_trader/allocator/"),
        ("品質・仕組み", "scripts/worklog.py"),
    ]
    text = "".join(f'[[role]]\nname = "{n}"\npaths = ["{p}"]\n\n' for n, p in rows)
    (root / "config/roles.toml").write_text(
        text + 'shared = ["docs/reports/README.md"]\n', encoding="utf-8"
    )


# {
#   "責務": {"_world": "宣言2件(研究の xlag は枝 a、運用の ops は枝 b)を持つプロジェクトを作る"},
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["worklog のモジュール"]
# }
def _world(root: Path):
    w = _load("worklog")
    _roles(root)
    w.claim(root, "xlag", "先行遅行", ["scripts/research/xlag.py"], T0, role="研究", branch="a")
    w.claim(root, "ops", "記録", ["scripts/ops/rec.py"], T0, role="運用", branch="b")
    return w


# {
#   "責務": {"_state": "宣言と依頼を、受け箱に渡す形({名前: 辞書})で読む"},
#   "引数": {"w": "worklog のモジュール", "root": "プロジェクト"},
#   "戻り値": ["(依頼, 宣言)"]
# }
def _state(w, root: Path) -> tuple[dict, dict]:
    return w._merged(root, w.REQUESTS), w._merged(root, w.CLAIMS)


def test_a_request_can_be_addressed_to_a_claim_and_records_the_sender_claim(tmp_path):
    w = _world(tmp_path)
    path = w.request(tmp_path, "", "費用を確かめて", "運用", T0, to_claim="xlag", from_claim="ops")
    text = path.read_text("utf-8")
    assert "宛先: 研究" in text and "宛先の宣言: xlag" in text and "差出の宣言: ops" in text


def test_a_request_to_a_claim_takes_the_role_of_that_claim(tmp_path):
    w = _world(tmp_path)
    path = w.request(tmp_path, "運用", "頼む", "運用", T0, to_claim="xlag")
    assert "宛先: 研究" in path.read_text("utf-8")


def test_an_answer_without_a_sender_claim_reaches_the_sender_role(tmp_path):
    w, box = _world(tmp_path), _load("coord_inbox")
    path = w.request(tmp_path, "研究", "頼む", "運用", T0)
    w.answer(tmp_path, path.stem, "済み", T0)
    reqs, claims = _state(w, tmp_path)
    assert "済み" in box.inbox(reqs, claims, "b", set(), T0)[0][0]


def test_a_request_with_an_unreadable_date_is_routed_rather_than_buried(tmp_path):
    w = _world(tmp_path)
    req = {"日時": "?", "宛先": "配分・前向き", "状態": "未対応"}
    assert w.route(req, w._merged(tmp_path, w.CLAIMS), T0)[0] == "統合・設計"


def test_the_hook_reads_again_after_an_hour_even_if_origin_main_did_not_move(tmp_path):
    box = _load("coord_inbox")
    _repo(tmp_path, "a" * 40)
    box.save_seen(tmp_path / ".git", "a", {"sha": "a" * 40, "keys": [], "checked": 0})
    called = []
    box._read_state = lambda w, root: (called.append(root), ({}, {}))[1]
    assert box.run(tmp_path, T0, fetch_minutes=10) == [] and called == [tmp_path]


def test_a_request_to_an_unknown_claim_is_refused(tmp_path):
    w = _world(tmp_path)
    with pytest.raises(w.Refused, match="nope"):
        w.request(tmp_path, "", "頼む", "運用", T0, to_claim="nope")


def test_requests_to_a_quiet_claim_or_a_role_nobody_holds_are_routed_to_design(tmp_path):
    w = _world(tmp_path)
    late = T0 + dt.timedelta(days=3)
    to_claim = w.request(tmp_path, "", "頼む", "運用", T0, to_claim="xlag")
    to_role = w.request(tmp_path, "配分・前向き", "頼む", "運用", T0)
    reqs, claims = _state(w, tmp_path)
    role, _, why = w.route(reqs[to_claim.stem], claims, late)
    assert role == "統合・設計" and "xlag" in why
    role, _, why = w.route(reqs[to_role.stem], claims, late)
    assert role == "統合・設計" and "配分・前向き" in why
    # 宣言が生きていて期限の前なら、宛先のまま
    assert w.route(reqs[to_claim.stem], claims, T0)[:2] == ("研究", "xlag")
    assert w.route(reqs[to_role.stem], claims, T0)[0] == "配分・前向き"


def test_brief_marks_routed_requests(tmp_path):
    w = _world(tmp_path)
    w.request(tmp_path, "配分・前向き", "頼む", "運用", T0)
    text = "\n".join(w.brief_section(tmp_path, T0 + dt.timedelta(days=2)))
    assert "回送 統合・設計" in text


def test_the_inbox_shows_a_new_request_once_then_stays_silent(tmp_path):
    w, box = _world(tmp_path), _load("coord_inbox")
    path = w.request(tmp_path, "", "費用を確かめて", "運用", T0, to_claim="xlag", from_claim="ops")
    reqs, claims = _state(w, tmp_path)
    assert box.inbox(reqs, claims, "b", set(), T0)[0] == []
    lines, keys = box.inbox(reqs, claims, "a", set(), T0)
    assert len(lines) == 1 and "費用を確かめて" in lines[0] and path.stem in lines[0]
    assert box.inbox(reqs, claims, "a", keys, T0)[0] == []


def test_the_answer_comes_back_to_the_sender_claim(tmp_path):
    w, box = _world(tmp_path), _load("coord_inbox")
    path = w.request(tmp_path, "", "費用を確かめて", "運用", T0, to_claim="xlag", from_claim="ops")
    w.answer(tmp_path, path.stem, "2.2倍は手数料でなく価格差", T0)
    reqs, claims = _state(w, tmp_path)
    lines, _ = box.inbox(reqs, claims, "b", set(), T0)
    assert len(lines) == 1 and "2.2倍は手数料でなく価格差" in lines[0]
    assert box.inbox(reqs, claims, "a", set(), T0)[0] == []


def test_a_request_to_a_role_reaches_every_chat_holding_that_role(tmp_path):
    w, box = _world(tmp_path), _load("coord_inbox")
    w.request(tmp_path, "研究", "頼む", "運用", T0)
    reqs, claims = _state(w, tmp_path)
    assert len(box.inbox(reqs, claims, "a", set(), T0)[0]) == 1
    assert box.inbox(reqs, claims, "b", set(), T0)[0] == []


def test_a_routed_request_reaches_the_design_chat(tmp_path):
    w, box = _world(tmp_path), _load("coord_inbox")
    w.claim(tmp_path, "plan", "設計", ["docs/features/x.md"], T0, role="統合・設計", branch="c")
    w.request(tmp_path, "", "頼む", "運用", T0, to_claim="xlag")
    w.release(tmp_path, "xlag", T0, agreed="手が回らない")
    reqs, claims = _state(w, tmp_path)
    lines, _ = box.inbox(reqs, claims, "c", set(), T0)
    assert len(lines) == 1 and "回送" in lines[0]


def test_a_new_overlapping_claim_on_another_branch_is_announced(tmp_path):
    w, box = _world(tmp_path), _load("coord_inbox")
    w.claim(
        tmp_path,
        "r99",
        "同じ測定",
        ["scripts/research/"],
        T0,
        role="研究",
        agreed="分ける",
        branch="d",
    )
    reqs, claims = _state(w, tmp_path)
    lines, _ = box.inbox(reqs, claims, "a", set(), T0)
    assert len(lines) == 1 and "r99" in lines[0] and "重なり" in lines[0]


# {
#   "責務": {"_repo": "git なしで読める最小のリポジトリの形を作る"},
#   "引数": {"root": "場所", "sha": "origin/main の識別子"},
#   "戻り値": []
# }
def _repo(root: Path, sha: str) -> None:
    git = root / ".git"
    (git / "refs/remotes/origin").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/a\n", encoding="utf-8")
    (git / "refs/remotes/origin/main").write_text(sha + "\n", encoding="utf-8")
    (git / "FETCH_HEAD").write_text("", encoding="utf-8")


def test_when_origin_main_has_not_moved_the_hook_starts_no_process(tmp_path, monkeypatch):
    box = _load("coord_inbox")
    _repo(tmp_path, "a" * 40)
    box.save_seen(tmp_path / ".git", "a", {"sha": "a" * 40, "keys": [], "checked": time.time()})

    def no_process(*args, **kwargs):
        raise AssertionError("gitを起動した")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    assert box.run(tmp_path, T0, fetch_minutes=10) == []


def test_an_old_fetch_starts_one_background_fetch_and_does_not_wait(tmp_path):
    box = _load("coord_inbox")
    _repo(tmp_path, "a" * 40)
    old = time.time() - 3600
    os.utime(tmp_path / ".git/FETCH_HEAD", (old, old))
    box.save_seen(tmp_path / ".git", "a", {"sha": "a" * 40, "keys": []})
    started = []
    assert box.run(tmp_path, T0, fetch_minutes=10, spawn=started.append) == []
    assert started == [tmp_path]


def test_the_branch_and_common_folder_are_read_from_a_linked_worktree(tmp_path):
    box = _load("coord_inbox")
    common = tmp_path / "main/.git"
    (common / "worktrees/w1").mkdir(parents=True)
    (common / "worktrees/w1/HEAD").write_text("ref: refs/heads/coord\n", encoding="utf-8")
    (common / "worktrees/w1/commondir").write_text("../..\n", encoding="utf-8")
    tree = tmp_path / "w1"
    tree.mkdir()
    (tree / ".git").write_text(f"gitdir: {common / 'worktrees/w1'}\n", encoding="utf-8")
    branch, found = box.locate(tree)
    assert branch == "coord" and found.resolve() == common.resolve()


def test_the_hook_prints_ascii_json_and_stays_quiet_outside_a_repository(tmp_path):
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "coord_inbox.py")],
        # tmp_path はリポジトリ内にあるため、ドライブ直下を cwd にする
        input=json.dumps({"cwd": str(Path(tmp_path.anchor)), "prompt": "x"}).encode(),
        capture_output=True,
        # 初回のPythonの起動は、負荷の高い時に20秒を超えたことがある
        timeout=60,
    )
    assert done.returncode == 0 and done.stdout == b""


def test_a_claim_with_open_requests_is_not_released_without_handover_or_reason(tmp_path):
    w = _world(tmp_path)
    path = w.request(tmp_path, "", "列を足して", "運用", T0, to_claim="xlag")
    with pytest.raises(w.Refused, match=path.stem):
        w.release(tmp_path, "xlag", T0)
    w.release(tmp_path, "xlag", T0, agreed="統合・設計へ回す")
    assert w._merged(tmp_path, w.CLAIMS)["xlag"]["状態"].startswith("完了")


def test_a_claim_with_only_answered_requests_is_released_freely(tmp_path):
    w = _world(tmp_path)
    path = w.request(tmp_path, "", "列を足して", "運用", T0, to_claim="xlag")
    w.answer(tmp_path, path.stem, "済み", T0)
    w.release(tmp_path, "xlag", T0)


def test_a_request_follows_the_handover_to_the_live_claim(tmp_path):
    w, box = _world(tmp_path), _load("coord_inbox")
    w.claim(tmp_path, "xlag2", "続き", ["scripts/research/xlag2.py"], T0, role="研究", branch="e")
    w.request(tmp_path, "", "頼む", "運用", T0, to_claim="xlag")
    w.release(tmp_path, "xlag", T0, to="xlag2")
    reqs, claims = _state(w, tmp_path)
    req = next(iter(reqs.values()))
    assert w.route(req, claims, T0) == ("研究", "xlag2", "")
    assert len(box.inbox(reqs, claims, "e", set(), T0)[0]) == 1
    # 引き継ぎ先も止まれば、統合・設計へ回す
    assert w.route(req, claims, T0 + dt.timedelta(days=3))[0] == "統合・設計"


def test_claim_lists_the_requests_waiting_for_it(tmp_path):
    w = _world(tmp_path)
    w.request(tmp_path, "研究", "費用の列", "運用", T0)
    lines = w.waiting(tmp_path, "xlag", "研究", T0)
    assert len(lines) == 1 and "費用の列" in lines[0]
    assert w.waiting(tmp_path, "ops", "運用", T0) == []


# {
#   "責務": {"_git": "テスト用にgitを実行する"},
#   "引数": {"cwd": "場所", "args": "gitの引数"},
#   "戻り値": []
# }
def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_claim_refuses_when_origin_main_changed_the_claimed_files(tmp_path):
    w = _load("worklog")
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", "origin.git")
    for who in ("mine", "theirs"):
        _git(tmp_path, "clone", "-q", "origin.git", who)
    theirs, mine = tmp_path / "theirs", tmp_path / "mine"
    _roles(theirs)
    (theirs / "scripts/research").mkdir(parents=True)
    (theirs / "scripts/research/x.py").write_text("a", encoding="utf-8")
    _git(theirs, "add", "-A")
    _git(theirs, "commit", "-qm", "1")
    _git(theirs, "push", "-q", "origin", "HEAD:main")
    _git(mine, "pull", "-q", "origin", "main")
    (theirs / "scripts/research/x.py").write_text("b", encoding="utf-8")
    _git(theirs, "commit", "-qam", "2")
    _git(theirs, "push", "-q", "origin", "HEAD:main")
    _git(mine, "fetch", "-q")
    with pytest.raises(w.Refused, match="scripts/research/x.py"):
        w.claim(mine, "x", "続き", ["scripts/research/x.py"], T0, role="研究")
    # 触らない場所なら止めない
    w.claim(mine, "y", "別", ["scripts/research/y.py"], T0, role="研究")
