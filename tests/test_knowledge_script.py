"""作業前に参照する要約と検索(scripts/knowledge.py)のテスト。docs/workflow/knowledge.md。"""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "knowledge.py"


def _module():
    spec = importlib.util.spec_from_file_location("knowledge", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _project(root: Path) -> Path:
    fx = {"size_skill": 0.1, "brier": 0.25, "money_per_day_bp": -1.0, "win_days": 0.4}
    champion = {"champion": "v1_scaled", "run": "runs/a.json", "markets": {"fx": fx}}
    requirements = [
        "## 2. 毎回やること",
        "",
        "1. **分析を深くする**: 本文",
        "- **15. 部品は常に入れる**: 本文",
        "",
        "## 3. 実測",
    ]
    pyproject = [
        "[project]",
        'dependencies = ["numpy==0.0.1"]',
        "[project.optional-dependencies]",
        'x = ["no-such-part==1.0", "old==1.0; python_version < \'3.0\'"]',
    ]
    files = {
        "docs/requirements.md": "\n".join(requirements),
        "docs/workflow/next.md": "# 次の仕事\n\n1. 値幅の目的を直す\n",
        "docs/features/adoption-log.md": "| 先行遅行は手数料で負ける | 記録 |\n",
        "config/ideas/a.toml": '[[idea]]\nname = "先行遅行の指値"\n',
        "pyproject.toml": "\n".join(pyproject),
        "results/scoreboard/champion.json": json.dumps(champion),
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_brief_shows_rules_current_best_next_work_and_missing_parts(tmp_path):
    text = _module().brief(_project(tmp_path))

    for part in (
        "分析を深くする",
        "部品は常に入れる",
        "v1_scaled",
        "値幅の目的を直す",
        "no-such-part",
    ):
        assert part in text
    assert "numpy" in text  # 版が違う部品も出す
    assert "old==1.0" not in text


def test_find_returns_matching_lines_from_records_first(tmp_path):
    found = _module().find(_project(tmp_path), ["先行遅行"])

    assert [line.split(":")[0] for line in found] == [
        "docs/features/adoption-log.md",
        "config/ideas/a.toml",
    ]
    assert _module().find(tmp_path, ["先行遅行", "指値"])[0].startswith("config/ideas/a.toml:2")
