"""統計分析の検査の道具が、記録の抜けと、事前の固定の順番の誤りを止めることを確かめます。"""

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "stats_gate", ROOT / "scripts" / "research" / "stats_gate.py"
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)

GOOD = """# 検証記録: 例

## 要約
- 結論: 偶然と区別できません。
## 目的と仮説
- 先に固定した合否の基準（見る前に決めたもの）: 差の区間の下限が0超
## データ
| 項目 | 内容 |
| --- | --- |
| 取得元 | 記録した気配 |
## 方法
- 試した数（建て方・設定の数）: 3
- 未来を使っていないことの確認: 後の行を書き換えるテスト
## 結果
費用の後で年-100円
## 分析（偶然か本物か）
- 帰無分布（順列）での位置: 41%点
## 限界
期間が短いです。
## 再現手順
- コマンド:
  - `python x.py`
"""


# {
#   "責務": "記録と一覧を一時の場所へ書いて、検査の指摘を返す",
#   "処理": "指定の本文と一覧の本文を書き、check_recordを呼ぶ",
#   "引数": {"tmp": "一時の場所", "text": "記録の本文", "linked": "一覧に載せるか"},
#   "戻り値": ["指摘の文字列の一覧"]
# }
def record(tmp: Path, text: str, linked: bool = True) -> list[str]:
    path = tmp / "20261208-x.md"
    path.write_text(text, encoding="utf-8")
    portal = tmp / "README.md"
    portal.write_text("[記録](20261208-x.md)\n" if linked else "なし\n", encoding="utf-8")
    return gate.check_record(path, portal)


def test_complete_record_passes(tmp_path):
    assert record(tmp_path, GOOD) == []


def test_missing_sections_and_portal_link(tmp_path):
    found = record(tmp_path, GOOD.replace("## 限界", "## 考え"), linked=False)
    assert any("限界" in f for f in found)
    assert any("ポータル" in f for f in found)


def test_unfilled_template_is_rejected(tmp_path):
    template = (ROOT / ".claude" / "cloud-rules" / "VERIFICATION_TEMPLATE.md").read_text(
        encoding="utf-8"
    )
    found = record(tmp_path, template)
    assert any("試した数" in f for f in found)
    assert any("取得元" in f for f in found)


def test_topics_accept_other_wording(tmp_path):
    text = GOOD.replace("未来を使っていないことの確認", "先読みの検査").replace("帰無分布", "対照")
    assert record(tmp_path, text) == []


def test_empty_cell_in_the_middle_of_a_row(tmp_path):
    table = "| 取得元 | 記録した気配 |"
    assert record(tmp_path, GOOD.replace(table, "| 取得元 |  | 備考 |"))
    # 見出しの行の左上の空欄は、記入漏れではない
    assert record(tmp_path, GOOD.replace("| 項目 | 内容 |", "|  | 内容 |")) == []


def test_required_topics(tmp_path):
    found = record(tmp_path, GOOD.replace("帰無分布（順列）での位置: 41%点", "特になし"))
    assert any("帰無" in f for f in found)


# {
#   "責務": "一時のgitの場所でファイルを書いてコミットする",
#   "処理": "指定のファイルを書き、全部を加えてコミットする",
#   "引数": {"repo": "gitの場所", "files": "相対の名前から本文への対応"},
#   "戻り値": []
# }
def commit(repo: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    for args in (["add", "-A"], ["commit", "-q", "-m", "x"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


# {
#   "責務": "空のgitの場所を作る",
#   "処理": "初期化し、この場所だけの仮の作者を設定する",
#   "引数": {"tmp": "一時の場所"},
#   "戻り値": ["gitの場所"]
# }
def init(tmp: Path) -> Path:
    for args in (
        ["init", "-q"],
        ["config", "user.name", "t"],
        ["config", "user.email", "t@example.invalid"],
        ["config", "core.autocrlf", "false"],
    ):
        subprocess.run(["git", "-C", str(tmp), *args], check=True, capture_output=True)
    return tmp


def test_prereg_committed_before_result(tmp_path):
    repo = init(tmp_path)
    commit(repo, {"rule.toml": "a = 1\n"})
    commit(repo, {"out.json": "{}\n"})
    # 後の版の決まりの追記は、前の結果の順番を壊さない
    commit(repo, {"rule.toml": "a = 2\n"})
    assert gate.check_order(repo, ["rule.toml"], ["out.json"]) == []


def test_prereg_committed_together_with_result(tmp_path):
    repo = init(tmp_path)
    commit(repo, {"other": "x\n"})
    commit(repo, {"rule.toml": "a = 1\n", "out.json": "{}\n"})
    assert gate.check_order(repo, ["rule.toml"], ["out.json"])


def test_prereg_changed_with_result(tmp_path):
    repo = init(tmp_path)
    commit(repo, {"rule.toml": "a = 1\n"})
    commit(repo, {"rule.toml": "a = 2\n", "out.json": "{}\n"})
    assert gate.check_order(repo, ["rule.toml"], ["out.json"])


def test_comment_only_change_in_result_commit_is_allowed(tmp_path):
    repo = init(tmp_path)
    commit(repo, {"rule.toml": "a = 1\n"})
    commit(repo, {"rule.toml": "# 版2は別の決まり\na = 1\n", "out.json": "{}\n"})
    assert gate.check_order(repo, ["rule.toml"], ["out.json"]) == []


def test_uncommitted_result_needs_clean_committed_prereg(tmp_path):
    repo = init(tmp_path)
    commit(repo, {"rule.toml": "a = 1\n"})
    (repo / "out.json").write_text("{}\n", encoding="utf-8")
    assert gate.check_order(repo, ["rule.toml"], ["out.json"]) == []
    (repo / "rule.toml").write_text("a = 3\n", encoding="utf-8")
    assert gate.check_order(repo, ["rule.toml"], ["out.json"])
    (repo / "new.toml").write_text("a = 1\n", encoding="utf-8")
    assert gate.check_order(repo, ["new.toml"], ["out.json"])


def test_command_exit_code(tmp_path, capsys):
    repo = init(tmp_path)
    commit(repo, {"rule.toml": "a = 1\n"})
    args = ["order", "--repo", str(repo), "--prereg", "rule.toml", "--result", "out.json"]
    # 結果のファイルが無ければ、名前の打ち間違いとして止める
    assert gate.main(args) == 1
    (repo / "out.json").write_text("{}\n", encoding="utf-8")
    assert gate.main(args) == 0
    args[4] = "none.toml"
    assert gate.main(args) == 1
    assert "none.toml" in capsys.readouterr().out
