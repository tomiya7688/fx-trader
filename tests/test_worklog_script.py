"""作業の引き継ぎ記録(scripts/worklog.py)のテスト。docs/workflow/worklog.md。"""

import datetime as dt
import importlib.util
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


def test_claim_overlap_is_reported_and_release_clears_it(tmp_path):
    w = _module()
    w.claim(tmp_path, "xlag", "先行遅行の前向き", ["src/fx_trader/flows/"], T0)
    other = w.claim(tmp_path, "ops", "記録の運用", ["src/fx_trader/flows/xlag.py"], T0)
    assert any("xlag" in line for line in other)  # 重なりの警告
    assert len(w.active_claims(tmp_path, T0)) == 2
    w.release(tmp_path, "xlag", T0)
    assert [c["名前"] for c in w.active_claims(tmp_path, T0)] == ["ops"]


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
