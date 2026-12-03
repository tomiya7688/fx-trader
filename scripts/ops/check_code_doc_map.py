"""コード対応表(docs/code-map.md)の生成と検査。

- 検査(既定): 表のソース・設計書・検証記録・テストのパスが実在するか、src/fx_trader の最上位(パッケージ・モジュール)が表に載っているかを確かめる。
  終了コードは、実在しないパスがあれば1、載っていない最上位があれば2(警告の扱いは --strict で1)、問題なしなら0。
- 生成(--generate): src/fx_trader の最上位と scripts の下位を走査し、設計書(docs 配下の markdown)で言及されているパスから対応する設計書を推定して、表の行を標準出力に出す。
  役割は、モジュールの先頭の docstring か「責務」から取る。手で直した行は、生成で上書きしない(出力を目で見て貼る)。
設計は docs/README.md の「コード対応表」の節。
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / "docs" / "code-map.md"
ROW = re.compile(r"^\|(.+)\|\s*$")
PATH_IN_CELL = re.compile(r"`([^`]+)`")
LINK_IN_CELL = re.compile(r"\]\(([^)]+)\)")


# {
#   "責務": {"parse_rows": "コード対応表の表の行を読み、(ソースの列, 設計書の列, 検証記録の列, テストの列)の文字列を返す"},
#   "処理": ["表以外の行と区切り行・見出し行を飛ばす", "5列の行だけを返す"],
#   "引数": {"text": "code-map.md の全文"},
#   "戻り値": ["各行の5つの列(ソース, 役割, 設計書, 検証記録, テスト)のリスト"]
# }
def parse_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(1).split("|")]
        if len(cells) != 5 or set(cells[0]) <= {"-", " "} or cells[0] == "ソース":
            continue
        rows.append(cells)
    return rows


# {
#   "責務": {"check_map": "表の各パスが実在するか、最上位のコードが表に載っているかを返す"},
#   "引数": {"text": "code-map.md の全文", "root": "リポジトリの根"},
#   "戻り値": ["(実在しないパスの一覧, 表に載っていない最上位の一覧)"]
# }
def check_map(text: str, root: Path) -> tuple[list[str], list[str]]:
    rows = parse_rows(text)
    missing = []
    listed = set()
    for cells in rows:
        for p in PATH_IN_CELL.findall(cells[0]):
            listed.add(p.rstrip("/"))
            if not (root / p.rstrip("/")).exists():
                missing.append(p)
        for col in (2, 3):
            for rel in LINK_IN_CELL.findall(cells[col]):
                if rel.startswith("http"):
                    continue
                if not (root / "docs" / rel.split("#")[0]).exists():
                    missing.append(rel)
        for p in PATH_IN_CELL.findall(cells[4]):
            if "*" not in p and not (root / p).exists():
                missing.append(p)
    src = root / "src" / "fx_trader"
    unlisted = []
    for e in sorted(src.iterdir()):
        if e.name.startswith("_") or e.name == "__pycache__":
            continue
        rel = f"src/fx_trader/{e.name}"
        if not any(
            x == rel or x.startswith(rel + "/") or x.removesuffix(".py") == rel.removesuffix(".py")
            for x in listed
        ):
            unlisted.append(rel)
    return missing, unlisted


# {
#   "責務": {"first_line": "モジュールの役割の1行を、先頭の責務または docstring から取る"},
#   "引数": {"path": "ファイルまたはパッケージのパス"},
#   "戻り値": ["役割の短い文字列。無ければ空"]
# }
def first_line(path: Path) -> str:
    f = path / "__init__.py" if path.is_dir() else path
    if not f.exists():
        return ""
    head = f.read_text(encoding="utf-8", errors="ignore")[:1500]
    m = re.search(r'"責務":\s*\{\s*"[^"]+":\s*"([^"]+)"', head)
    if m:
        return m.group(1)[:60]
    m = re.search(r'"""\s*(.+)', head)
    return m.group(1).strip()[:60] if m else ""


# {
#   "責務": {"guess_docs": "設計書(markdown)の本文でパスが言及されている文書を、対応する設計書として推定する"},
#   "引数": {"rel": "ソースの相対パス", "docs": "(相対パス, 本文)の一覧"},
#   "戻り値": ["設計書のリンクの文字列(最大2件)"]
# }
def guess_docs(rel: str, docs: list[tuple[str, str]]) -> str:
    keys = {rel, rel.removesuffix(".py"), rel.removeprefix("src/")}
    hits = [
        d
        for d, body in docs
        if any(k in body for k in keys) and "/verification/" not in d and "/reports/" not in d
    ]
    return "、".join(f"[{Path(h).stem}]({h})" for h in hits[:2])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="表の行の候補を出力する")
    ap.add_argument("--strict", action="store_true", help="表に載っていない最上位も失敗にする")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.generate:
        docs = [
            (
                str(p.relative_to(ROOT / "docs")).replace("\\", "/"),
                p.read_text(encoding="utf-8", errors="ignore"),
            )
            for p in (ROOT / "docs").rglob("*.md")
        ]
        src = ROOT / "src" / "fx_trader"
        for e in sorted(src.iterdir()):
            if e.name.startswith("_") or e.name == "__pycache__":
                continue
            rel = f"src/fx_trader/{e.name}" + ("/" if e.is_dir() else "")
            print(f"| `{rel}` | {first_line(e)} | {guess_docs(rel.rstrip('/'), docs)} | | |")
        return 0
    missing, unlisted = check_map(MAP.read_text(encoding="utf-8"), ROOT)
    for p in missing:
        print(f"実在しない: {p}")
    for p in unlisted:
        print(f"表に載っていない: {p}")
    if missing:
        return 1
    return 1 if (unlisted and args.strict) else (2 if unlisted else 0)


if __name__ == "__main__":
    sys.exit(main())
