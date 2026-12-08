"""統計分析の検査。手順の正本は docs/workflow/statistician.md。

- order: 合否の決まりが、結果より前のコミットに固定されていることを確かめます。
- record: 検証記録に、必要な節と項目の記入と、ポータルへの掲載があることを確かめます。
指摘があれば終了コード1です。数字の正しさや結論の妥当性は判定しません。

実行:
  .venv/Scripts/python.exe scripts/research/stats_gate.py order --prereg config/x.toml --result results/x.json
  .venv/Scripts/python.exe scripts/research/stats_gate.py record docs/verification/x.md
"""

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORTAL = ROOT / "docs" / "verification" / "README.md"
SECTIONS = ("要約", "目的と仮説", "データ", "方法", "結果", "分析", "限界", "再現")
# 本文のどこかで必ず扱う話題と、同じ意味の言い方(見出しの行は数えない)
TOPICS = {
    "合否": ("合否", "合格", "反証"),
    "試した数": ("試した数", "試した版", "比べた数", "建て方の数"),
    "未来を使わない確認": ("未来", "先読み", "後の値", "後の行"),
    "帰無との比較": ("帰無", "順列", "対照"),
    "費用": ("費用", "手数料", "価格差"),
}
EMPTY_FIELD = re.compile(r"^(\s*)- .*[:：]\s*$")


# {
#   "責務": "表の行に空欄のセルがあるかを返す",
#   "処理": "区切りの直前の見出しの行は対象外にし、それ以外は行を区切ってどれかが空かを見る",
#   "引数": {"lines": "本文の行", "i": "表の行の位置"},
#   "戻り値": ["空欄があれば真"]
# }
def _has_empty_cell(lines: list[str], i: int) -> bool:
    below = lines[i + 1] if i + 1 < len(lines) else ""
    if below.startswith("|") and set(below) <= set("|-: "):
        return False
    return any(not cell.strip() for cell in lines[i].strip().strip("|").split("|"))


# {
#   "責務": "検証記録の抜けを返す",
#   "処理": "必要な節、必要な話題、型のまま残った項目と表の空欄、ポータルの掲載を順に調べる",
#   "引数": {"path": "検証記録", "portal": "検証のポータル"},
#   "戻り値": ["指摘の文字列の一覧。無ければ空"]
# }
def check_record(path: Path, portal: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    heads = [line[3:].strip() for line in lines if line.startswith("## ")]
    body = "\n".join(line for line in lines if not line.startswith("#"))
    found = [f"節がありません: {s}" for s in SECTIONS if not any(h.startswith(s) for h in heads)]
    found += [
        f"扱っていない話題があります: {name}"
        for name, words in TOPICS.items()
        if not any(w in body for w in words)
    ]
    for i, line in enumerate(lines):
        field = EMPTY_FIELD.match(line)
        if field:
            # 次の行がより深い字下げなら、中身は下の段に書いてある
            below = lines[i + 1] if i + 1 < len(lines) else ""
            if len(below) - len(below.lstrip()) <= len(field.group(1)):
                found.append(f"{i + 1}行目が未記入です: {line.strip()}")
        elif line.startswith("|") and _has_empty_cell(lines, i):
            found.append(f"{i + 1}行目の表が空欄です: {line.strip()}")
        elif "<検証名>" in line or "（1〜2文" in line:
            found.append(f"{i + 1}行目が型のままです")
    if path.name not in portal.read_text(encoding="utf-8"):
        found.append(f"ポータルに載っていません: {path.name}")
    return found


# {
#   "責務": "gitの命令を実行する",
#   "処理": "指定の場所で実行し、失敗は終了コードで呼び出し元へ返す",
#   "引数": {"repo": "gitの場所", "args": "gitの引数"},
#   "戻り値": ["終了コードと標準出力を持つ実行の結果"]
# }
def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8"
    )


# {
#   "責務": "指定の版にあるファイルの中身の番号を返す",
#   "処理": "rev-parseで版と名前を引く",
#   "引数": {"repo": "gitの場所", "rev": "版", "name": "相対の名前"},
#   "戻り値": ["中身の番号。その版に無ければ空文字"]
# }
def _blob(repo: Path, rev: str, name: str) -> str:
    return _git(repo, "rev-parse", "-q", "--verify", f"{rev}:{name}").stdout.strip()


# {
#   "責務": "指定の版にある決まりの中身を、比べられる形で返す",
#   "処理": "TOMLは値として読み、注釈と空白の違いを無視する。他は中身の番号で比べる",
#   "引数": {"repo": "gitの場所", "rev": "版", "name": "相対の名前"},
#   "戻り値": ["比べる値。その版に無ければNone"]
# }
def _rule(repo: Path, rev: str, name: str) -> object:
    blob = _blob(repo, rev, name)
    if not blob:
        return None
    if not name.endswith(".toml"):
        return blob
    return tomllib.loads(_git(repo, "cat-file", "blob", blob).stdout)


# {
#   "責務": "合否の決まりが結果より前に固定されていたかを調べる",
#   "処理": "結果を最初に足したコミットの親に決まりがあり、そのコミットで中身が変わっていないことを確かめる。結果が未コミットなら、決まりがコミット済みで手元の変更が無いことを確かめる",
#   "引数": {"repo": "gitの場所", "preregs": "決まりのファイル", "results": "結果のファイル"},
#   "戻り値": ["指摘の文字列の一覧。無ければ空"]
# }
def check_order(repo: Path, preregs: list[str], results: list[str]) -> list[str]:
    found = []
    for rule in preregs:
        if not _blob(repo, "HEAD", rule):
            found.append(f"決まりがコミットされていません: {rule}")
            continue
        for result in results:
            if not (repo / result).exists():
                found.append(f"結果のファイルがありません: {result}")
                continue
            added = _git(repo, "log", "--diff-filter=A", "--format=%H", "--", result).stdout.split()
            if not added:
                if _git(repo, "diff", "--quiet", "HEAD", "--", rule).returncode:
                    found.append(f"決まりに未コミットの変更があります: {rule}")
                continue
            first = added[-1]
            before = _rule(repo, f"{first}^", rule)
            if before is None:
                found.append(f"結果より前のコミットに決まりがありません: {rule} と {result}")
            elif before != _rule(repo, first, rule):
                found.append(f"結果と同じコミットで決まりを変えています: {rule} と {result}")
    return found


# {
#   "責務": "命令行の入口",
#   "処理": "指定の検査を実行し、指摘を表示する",
#   "引数": {"argv": "引数の一覧。省略時は命令行"},
#   "戻り値": ["指摘があれば1、無ければ0"]
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    order = sub.add_parser("order")
    order.add_argument("--repo", type=Path, default=ROOT)
    order.add_argument("--prereg", nargs="+", required=True)
    order.add_argument("--result", nargs="+", required=True)
    record = sub.add_parser("record")
    record.add_argument("path", type=Path, nargs="+")
    record.add_argument("--portal", type=Path, default=PORTAL)
    args = parser.parse_args(argv)
    if args.command == "order":
        found = check_order(args.repo, args.prereg, args.result)
    else:
        found = [f"{p.name}: {f}" for p in args.path for f in check_record(p, args.portal)]
    for line in found:
        print(line)
    if not found:
        print("指摘はありません")
    return 1 if found else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
