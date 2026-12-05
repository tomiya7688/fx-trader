"""作業の引き継ぎ記録(scripts/worklog.py)のテスト。docs/workflow/worklog.md。"""

import datetime as dt
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "worklog.py"
T0 = dt.datetime(2026, 12, 3, 10, 0, tzinfo=dt.UTC)


def _module():
    spec = importlib.util.spec_from_file_location("worklog", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_add_writes_one_file_per_entry_and_recent_shows_newest_first(tmp_path):
    w = _module()
    w.add(tmp_path, "先行遅行", "規則2を前向きへ", "結果を見る", "遅れ未測定", ["a.py"], T0)
    w.add(tmp_path, "決済日", "測定", "なし", "", [], T0 + dt.timedelta(hours=1))
    files = sorted((tmp_path / "docs/workflow/log").glob("*.md"))
    assert len(files) == 2
    text = "\n".join(w.recent(tmp_path, 5))
    assert text.index("決済日") < text.index("先行遅行")
    assert "遅れ未測定" in text and "a.py" in text


def test_an_overlapping_claim_is_refused_unless_an_agreement_is_written(tmp_path):
    w = _module()
    w.claim(tmp_path, "xlag", "先行遅行の前向き", ["src/fx_trader/flows/"], T0)
    with pytest.raises(w.Refused, match="xlag"):
        w.claim(tmp_path, "ops", "記録の運用", ["src/fx_trader/flows/xlag.py"], T0)
    assert [c["名前"] for c in w.active_claims(tmp_path, T0)] == ["xlag"]
    warns = w.claim(
        tmp_path, "ops", "記録の運用", ["src/fx_trader/flows/xlag.py"], T0, agreed="関数を分ける"
    )
    assert any("xlag" in line for line in warns)
    assert "合意: 関数を分ける" in (tmp_path / "docs/workflow/claims/ops.md").read_text("utf-8")
    w.release(tmp_path, "xlag", T0)
    assert [c["名前"] for c in w.active_claims(tmp_path, T0)] == ["ops"]


def test_similar_names_and_shared_tables_do_not_count_as_overlap(tmp_path):
    w = _module()
    _roles(tmp_path)
    w.claim(tmp_path, "a", "x", ["scripts/r1", "docs/reports/README.md"], T0, role="研究")
    assert (
        w.claim(tmp_path, "b", "y", ["scripts/r18.py", "docs/reports/README.md"], T0, role="研究")
        == []
    )


# {
#   "責務": {"_roles": "テスト用の担当の決まりを書く"},
#   "引数": {"root": "プロジェクト"},
#   "戻り値": [],
#   "副作用": ["config/roles.toml を作る"]
# }
def _roles(root):
    path = root / "config/roles.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        'shared = ["docs/reports/README.md"]\n'
        '[[role]]\nname = "研究"\npaths = ["scripts/research/"]\n'
        '[[role]]\nname = "配分"\npaths = ["scripts/research/allocator_"]\n',
        encoding="utf-8",
    )


def test_paths_owned_by_another_role_need_an_agreement(tmp_path):
    w = _module()
    _roles(tmp_path)
    with pytest.raises(w.Refused, match="配分"):
        w.claim(tmp_path, "a", "x", ["scripts/research/allocator_power.py"], T0, role="研究")
    w.claim(tmp_path, "b", "y", ["scripts/research/allocator_power.py"], T0, role="配分")
    text = (tmp_path / "docs/workflow/claims/b.md").read_text("utf-8")
    assert "担当: 配分" in text and "更新: 2026-12-03 10:00" in text


@pytest.mark.parametrize("role", ["", "経理"])
def test_a_claim_needs_a_known_role_when_roles_are_defined(tmp_path, role):
    w = _module()
    _roles(tmp_path)
    with pytest.raises(w.Refused, match="担当"):
        w.claim(tmp_path, "a", "x", ["y/"], T0, role=role)
    assert w.active_claims(tmp_path, T0) == []


# {
#   "責務": {"_repo": "テスト用に、空のorigin、手元の複製、別の作業コピー(枝side)を作る"},
#   "引数": {"tmp_path": "作る場所"},
#   "戻り値": ["(手元, 別の作業コピー, gitを実行する関数)"]
# }
def _repo(tmp_path):
    def git(cwd, *a):
        subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True)

    origin, main, other = tmp_path / "origin.git", tmp_path / "main", tmp_path / "other"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(main)], check=True, capture_output=True)
    git(main, "config", "user.email", "t@example.invalid")
    git(main, "config", "user.name", "t")
    (main / "docs/reports").mkdir(parents=True)
    (main / "docs/reports/r07-a.md").write_text("a", encoding="utf-8")
    git(main, "add", "-A")
    git(main, "commit", "-qm", "first")
    git(main, "push", "-q", "origin", "HEAD:main")
    git(main, "worktree", "add", "-q", "-b", "side", str(other))
    return main, other, git


# {
#   "責務": {"_old_claim": "枝の記載がない古い形の宣言を書く"},
#   "引数": {"root": "作業コピー", "name": "宣言の名前"},
#   "戻り値": [],
#   "副作用": ["docs/workflow/claims/<名前>.md を作る"]
# }
def _old_claim(root, name):
    folder = root / "docs/workflow/claims"
    folder.mkdir(parents=True, exist_ok=True)
    text = f"名前: {name}\n目的: x\n場所: a/\n開始: 2026-12-03\n状態: 作業中\n"
    (folder / f"{name}.md").write_text(text, encoding="utf-8")


def test_claims_in_other_worktrees_are_visible_before_they_are_published(tmp_path):
    w = _module()
    main, other, _ = _repo(tmp_path)
    w.claim(other, "side-work", "別の作業コピー", ["a/"], T0)
    got = w.active_claims(main, T0)
    assert [(c["名前"], c["公開"]) for c in got] == [("side-work", False)]
    with pytest.raises(w.Refused, match="side-work"):
        w.claim(main, "mine", "x", ["a/b.py"], T0)


def test_a_release_wins_over_a_stale_copy_of_the_same_claim(tmp_path):
    w = _module()
    main, other, git = _repo(tmp_path)
    w.claim(main, "job", "x", ["a/"], T0)
    w.claim(other, "job", "x", ["a/"], T0, agreed="枝を移した")
    w.release(other, "job", T0 + dt.timedelta(minutes=5))
    assert w.active_claims(main, T0 + dt.timedelta(hours=1)) == []


def test_report_numbers_are_reserved_once_across_worktrees(tmp_path):
    w = _module()
    main, other, _ = _repo(tmp_path)
    (other / "docs/reports/r09-b.md").write_text("b", encoding="utf-8")
    w.claim(main, "one", "x", ["a/"], T0, report=True)
    w.claim(other, "two", "y", ["b/"], T0, report=True)
    w.claim(main, "one", "x", ["a/"], T0 + dt.timedelta(hours=1), report=True)
    numbers = {c["名前"]: c["番号"] for c in w.active_claims(main, T0 + dt.timedelta(hours=1))}
    assert numbers == {"one": "R10", "two": "R11"}


def test_handover_marks_the_old_claim_and_writes_a_log(tmp_path):
    w = _module()
    w.claim(tmp_path, "old", "x", ["a/"], T0)
    w.release(tmp_path, "old", T0, to="new")
    assert "状態: 引き継ぎ new 2026-12-03" in (tmp_path / "docs/workflow/claims/old.md").read_text(
        "utf-8"
    )
    assert "引き継ぎ" in "\n".join(w.recent(tmp_path, 3))


def test_open_requests_to_a_role_are_shown_until_answered(tmp_path):
    w = _module()
    path = w.request(tmp_path, "運用", "毎日の確認へ結線してください", "配分", T0)
    section = "\n".join(w.brief_section(tmp_path, T0))
    assert "依頼 運用" in section and "結線" in section
    w.answer(tmp_path, path.stem, "結線しました", T0)
    assert "結線してください" not in "\n".join(w.brief_section(tmp_path, T0))


def test_brief_flags_quiet_claims_and_unclaimed_branches(tmp_path):
    w = _module()
    main, other, git = _repo(tmp_path)
    (other / "new.txt").write_text("n", encoding="utf-8")
    git(other, "add", "-A")
    git(other, "commit", "-qm", "second")
    section = "\n".join(w.brief_section(main, T0))
    assert "宣言のない枝: side" in section
    w.claim(main, "job", "x", ["a/"], T0, branch="side")
    later = "\n".join(w.brief_section(main, T0 + dt.timedelta(days=3)))
    assert "宣言のない枝" not in later and "2日以上更新なし" in later


def test_a_branch_is_claimed_by_a_claim_of_the_same_name(tmp_path):
    w = _module()
    main, other, git = _repo(tmp_path)
    (other / "new.txt").write_text("n", encoding="utf-8")
    git(other, "add", "-A")
    git(other, "commit", "-qm", "second")
    _old_claim(main, "side")
    assert "宣言のない枝" not in "\n".join(w.brief_section(main, T0))


def test_a_branch_is_claimed_by_an_unpublished_claim_in_its_worktree(tmp_path):
    w = _module()
    main, other, git = _repo(tmp_path)
    _old_claim(other, "old-form")
    git(other, "add", "-A")
    git(other, "commit", "-qm", "claim")
    assert "宣言のない枝" not in "\n".join(w.brief_section(main, T0))


def test_published_claims_are_read_with_a_fixed_number_of_git_calls(tmp_path, monkeypatch):
    w = _module()
    main, _, git = _repo(tmp_path)
    for n in range(6):
        w.claim(main, f"job{n}", "目的", [f"d{n}/"], T0, branch="main")
    git(main, "add", "-A")
    git(main, "commit", "-qm", "claims")
    git(main, "push", "-q", "origin", "HEAD:main")
    calls = []
    real = subprocess.run
    monkeypatch.setattr(w.subprocess, "run", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    got = w._published(main, w.CLAIMS)
    assert sorted(got) == [f"job{n}" for n in range(6)]
    assert "目的" in got["job0"] and "状態: 作業中" in got["job5"]
    assert len(calls) <= 2


def test_append_only_tables_have_no_duplicated_rows():
    root = SCRIPT.parents[1]
    for name in ("docs/reports/README.md", "docs/verification/README.md", "docs/code-map.md"):
        rows = [x for x in (root / name).read_text("utf-8").splitlines() if x.startswith("| ")]
        rows = [x for x in rows if "](" in x]
        twice = sorted({x[:80] for x in rows if rows.count(x) > 1})
        assert twice == [], name


def test_stale_claim_after_14_days_is_ignored(tmp_path):
    w = _module()
    w.claim(tmp_path, "old", "古い", ["x/"], T0)
    assert w.active_claims(tmp_path, T0 + dt.timedelta(days=15)) == []


def test_brief_section_lists_claims_and_recent_log(tmp_path):
    w = _module()
    w.claim(tmp_path, "xlag", "先行遅行", ["flows/"], T0)
    w.add(tmp_path, "xlag", "やった", "次", "注意あり", [], T0)
    section = "\n".join(w.brief_section(tmp_path, T0))
    assert "宣言中" in section and "xlag" in section and "注意あり" in section


@pytest.mark.parametrize("argv", [["release"], ["claim"], ["add", "--area", "a"]])
def test_missing_options_stop_with_usage_instead_of_a_traceback(argv, monkeypatch, capsys):
    w = _module()
    monkeypatch.setattr(sys, "argv", ["worklog.py", *argv])
    with pytest.raises(SystemExit) as stop:
        w.main()
    assert stop.value.code == 2
    assert "--" in capsys.readouterr().err


# {
#   "責務": {
#     "test_a_report_number_named_by_a_claim_is_not_reserved_again": "書かれた番号を避ける"
#   },
#   "引数": {"tmp_path": "一時フォルダ", "field": "番号を書く欄"},
#   "戻り値": []
# }
@pytest.mark.parametrize("field", ["files", "name", "purpose"])
def test_a_report_number_named_by_a_claim_is_not_reserved_again(tmp_path, field):
    w = _module()
    main, other, _ = _repo(tmp_path)
    given = {"name": "audit", "purpose": "監査", "files": ["a/"]}
    given[field] = {
        "files": ["docs/reports/r38-flow-audit.md"],
        "name": "flow-audit-r38",
        "purpose": "R38の監査",
    }[field]
    w.claim(other, now=T0, **given)
    w.claim(main, "next", "x", ["b/"], T0, report=True)
    numbers = {c["名前"]: c["番号"] for c in w.active_claims(main, T0)}
    assert numbers["next"] == "R39"


# {
#   "責務": {
#     "test_a_broken_claim_in_another_worktree_does_not_stop_the_brief": "壊れた宣言を知らせる"
#   },
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_a_broken_claim_in_another_worktree_does_not_stop_the_brief(tmp_path):
    w = _module()
    main, other, _ = _repo(tmp_path)
    folder = other / "docs/workflow/claims"
    folder.mkdir(parents=True)
    (folder / "no-date.md").write_text("名前: no-date\n場所: a/\n状態: 作業中\n", encoding="utf-8")
    (folder / "bad-date.md").write_text(
        "名前: bad-date\n場所: b/\n開始: きのう\n状態: 作業中\n", encoding="utf-8"
    )
    (folder / "sjis.md").write_bytes("名前: sjis\n状態: 作業中\n".encode("cp932"))
    (folder / "half.md").write_text("名前: ha", encoding="utf-8")
    section = "\n".join(w.brief_section(main, T0))
    assert "宣言中: no-date" in section and "日付が読めない" in section
    assert "読めない宣言: " in section and "sjis.md" in section and "half.md" in section
    # 日付が読めない宣言も、重なりには数える
    with pytest.raises(w.Refused, match="bad-date"):
        w.claim(main, "mine", "x", ["b/c.py"], T0)


# {
#   "責務": {"test_git_reads_do_not_take_optional_locks": "調べる時にindexのロックを取らない"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_git_reads_do_not_take_optional_locks(tmp_path, monkeypatch):
    w = _module()
    main, _, _ = _repo(tmp_path)
    calls = []
    real = subprocess.run
    monkeypatch.setattr(w.subprocess, "run", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    w.brief_section(main, T0)
    ours = [c for c in calls if "core.quotepath=false" in c]
    assert ours and all("--no-optional-locks" in c for c in ours)


# {
#   "責務": {
#     "test_requests_made_in_the_same_second_are_both_kept": "同じ秒の同じ宛先の依頼を両方残す"
#   },
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_requests_made_in_the_same_second_are_both_kept(tmp_path):
    w = _module()
    first = w.request(tmp_path, "運用", "一つ目", "研究", T0)
    second = w.request(tmp_path, "運用", "二つ目", "配分", T0)
    assert first != second
    section = "\n".join(w.brief_section(tmp_path, T0))
    assert "一つ目" in section and "二つ目" in section


# {
#   "責務": {"test_any_role_can_add_rows_to_the_index_and_next_work": "目次と次の仕事は共有"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_any_role_can_add_rows_to_the_index_and_next_work(tmp_path):
    w = _module()
    path = tmp_path / "config/roles.toml"
    path.parent.mkdir(parents=True)
    path.write_bytes((SCRIPT.parents[1] / "config/roles.toml").read_bytes())
    files = ["docs/README.md", "docs/workflow/next.md"]
    assert w.claim(tmp_path, "a", "x", files, T0, role="研究") == []
    assert w.claim(tmp_path, "b", "y", files, T0, role="運用") == []


# {
#   "責務": {"test_another_branch_cannot_overwrite_a_claim_of_the_same_name": "同名の上書きを断る"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_another_branch_cannot_overwrite_a_claim_of_the_same_name(tmp_path):
    w = _module()
    main, other, _ = _repo(tmp_path)
    w.claim(main, "job", "x", ["a/"], T0)
    with pytest.raises(w.Refused, match="同じ名前"):
        w.claim(other, "job", "y", ["b/"], T0 + dt.timedelta(hours=1))
    w.claim(other, "job", "y", ["b/"], T0 + dt.timedelta(hours=1), agreed="枝を移した")
    got = w.active_claims(main, T0 + dt.timedelta(hours=1))
    assert [(c["枝"], c["場所"]) for c in got] == [("side", "b/")]


# {
#   "責務": {"test_an_edit_within_the_same_minute_wins_over_the_published_copy": "同じ分の直し"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_an_edit_within_the_same_minute_wins_over_the_published_copy(tmp_path):
    w = _module()
    main, _, git = _repo(tmp_path)
    w.claim(main, "job", "x", ["a/"], T0)
    git(main, "add", "-A")
    git(main, "commit", "-qm", "claim")
    git(main, "push", "-q", "origin", "HEAD:main")
    w.claim(main, "job", "x", ["c/"], T0 + dt.timedelta(seconds=30))
    assert [c["場所"] for c in w.active_claims(main, T0)] == ["c/"]


# {
#   "責務": {"test_an_answered_request_is_not_overwritten": "対応済みの依頼は上書きしない"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_an_answered_request_is_not_overwritten(tmp_path):
    w = _module()
    path = w.request(tmp_path, "運用", "頼む", "研究", T0)
    w.answer(tmp_path, path.stem, "一回目", T0)
    with pytest.raises(w.Refused, match="対応済み"):
        w.answer(tmp_path, path.stem, "二回目", T0)
    assert "対応: 一回目" in path.read_text("utf-8")
