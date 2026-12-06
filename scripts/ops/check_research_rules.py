"""調査の決まりの静的検査。実際に起きた失敗の形が増えたら、終了コード1にする。

- bars-price-type: 足の表(bars)を読むSQLに price_type の指定がない(気配の足と約定の足が混ざる)。
- multiple-testing-key: 多重検定の戻り値(辞書)を、鍵("reject" など)を取らずに使う。
- hardcoded-cost: 費用の定数(名前が _BP で終わり COST・SPREAD・FEE・SLIP を含む大文字の名前)に数を直接書く。
  費用は正本の fx_trader.costs から引きます(その部品の中は対象外)。
- design-earnings-gate: docs/features の設計書で、見出しが「合否」の節に「円」の指標が無い
  (予想の精度は稼ぎの精度と別物。合否の主役は円で測る稼ぎ。恒常の指示13、30)。
- 依存の向き: src/fx_trader は scripts/ のモジュールを読み込まない。
既存の指摘は config/research_rules_baseline.txt に数で残し、増えた分だけを失敗にします。
理由がある行は `# rules: ...` の印を書きます。設計は docs/ENGINEERING.md。
実行: .venv/Scripts/python.exe scripts/ops/check_research_rules.py [--write-baseline]
"""

import argparse
import ast
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "config" / "research_rules_baseline.txt"
BARS = re.compile(r"\bfrom\s+bars\b", re.IGNORECASE)
MULTI = {"benjamini_hochberg", "benjamini_yekutieli", "holm"}
COST_NAME = re.compile(r"^(?=[A-Z0-9_]*(?:COST|SPREAD|FEE|SLIP))[A-Z0-9_]+_BP$")
COST_HOME = "src/fx_trader/costs/"


# {
#   "責務": "1件の指摘",
#   "フィールド": {"path": "ファイル", "rule": "決まりの名前", "line": "行"}
# }
class Finding(NamedTuple):
    path: str
    rule: str
    line: int


# {
#   "責務": {"_text": "文字列の定数やf文字列の、固定の部分をつなげて返す"},
#   "引数": {"node": "構文の節"},
#   "戻り値": ["文字列。文字列でなければNone"]
# }
def _text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_text(v) or " " for v in node.values)
    return None


# {
#   "責務": {"_target": "呼び出しの結果を受ける代入先を返す。まとめての代入は、対応する位置の名前にする"},
#   "引数": {"node": "呼び出し", "parents": "節から親への対応"},
#   "戻り値": ["代入先の節。代入でなければNone"]
# }
def _target(node: ast.AST, parents: dict) -> ast.AST | None:
    up = parents.get(node)
    if isinstance(up, ast.Assign):
        return up.targets[0]
    if isinstance(up, ast.Tuple):
        top = parents.get(up)
        if isinstance(top, ast.Assign) and isinstance(top.targets[0], ast.Tuple):
            names = top.targets[0].elts
            i = up.elts.index(node)
            if len(names) == len(up.elts):
                return names[i]
    return None


# {
#   "責務": {"_hardcoded_cost": "費用の定数へ数を直接書いた代入かを返す"},
#   "引数": {"node": "構文の節"},
#   "戻り値": ["費用の名前の定数で、値の中に数の定数があれば真"]
# }
def _hardcoded_cost(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets = [node.target]
    else:
        return False
    if not any(isinstance(t, ast.Name) and COST_NAME.match(t.id) for t in targets):
        return False
    return any(
        isinstance(v, ast.Constant) and type(v.value) in (int, float) for v in ast.walk(node.value)
    )


# {
#   "責務": {"check_source": "1ファイル分の本文を検査する"},
#   "引数": {"source": "本文", "path": "表示する名前"},
#   "戻り値": ["指摘の一覧(行の順)"]
# }
def check_source(source: str, path: str) -> list[Finding]:
    tree = ast.parse(source)
    lines = source.splitlines()
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    # 名前[鍵] の形で使われている名前
    keyed = {
        n.value.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Name)
        and _text(n.slice) is not None
    }
    out = []
    for node in ast.walk(tree):
        rule = None
        text = _text(node)
        if text is not None and not isinstance(parents.get(node), ast.JoinedStr):
            # yahoo_1d の足は取り込みの作りで価格の種類がtradeだけなので、指定は要らない
            if BARS.search(text) and "price_type" not in text and "source='yahoo_1d'" not in text:
                rule = "bars-price-type"
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
            if name in MULTI:
                up = parents.get(node)
                target = _target(node, parents)
                assigned = isinstance(target, ast.Name) and target.id in keyed
                if not (isinstance(up, ast.Subscript | ast.Return) or assigned):
                    rule = "multiple-testing-key"
        elif not path.startswith(COST_HOME) and _hardcoded_cost(node):
            rule = "hardcoded-cost"
        if rule is None:
            continue
        span = lines[node.lineno - 1 : (node.end_lineno or node.lineno)]
        if not any("# rules:" in line for line in span):
            out.append(Finding(path, rule, node.lineno))
    return sorted(out, key=lambda f: f.line)


GATE = re.compile(r"^(#+)\s*合否")
HEADING = re.compile(r"^(#+)\s")


# {
#   "責務": {"check_design": "設計書の「合否」の節に、円で測る稼ぎの指標があるかを検査する"},
#   "処理": ["見出しが「合否」の節を取り出す", "節の中に「円」が無ければ指摘する"],
#   "引数": {"text": "設計書の本文", "path": "表示する名前"},
#   "戻り値": ["指摘の一覧。合否の節が無ければ空"]
# }
def check_design(text: str, path: str) -> list[Finding]:
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        gate = GATE.match(line)
        if not gate:
            continue
        end = len(lines)
        for j in range(i + 1, len(lines)):
            head = HEADING.match(lines[j])
            if head and len(head.group(1)) <= len(gate.group(1)):
                end = j
                break
        if not any("円" in line for line in lines[i + 1 : end]):
            out.append(Finding(path, "design-earnings-gate", i + 1))
    return out


# {
#   "責務": {"new_findings": "基準の数を超えた指摘を返す"},
#   "引数": {"found": "指摘", "baseline": "(ファイル, 決まり)ごとの許す数"},
#   "戻り値": ["超えた分の指摘"]
# }
def new_findings(found: list[Finding], baseline: dict) -> list[Finding]:
    seen: Counter = Counter()
    out = []
    for f in found:
        seen[(f.path, f.rule)] += 1
        if seen[(f.path, f.rule)] > baseline.get((f.path, f.rule), 0):
            out.append(f)
    return out


# {
#   "責務": {"reverse_imports": "本体がscripts配下のモジュールを読み込んでいる箇所を返す"},
#   "引数": {"root": "リポジトリの直下"},
#   "戻り値": ["「ファイル:行 モジュール」の一覧"]
# }
def reverse_imports(root: Path) -> list[str]:
    tools = {p.stem for p in (root / "scripts").rglob("*.py")}
    src = root / "src" / "fx_trader"
    own = {p.stem for p in src.glob("*.py")} | {p.name for p in src.iterdir() if p.is_dir()}
    tools -= own | set(sys.stdlib_module_names)
    out = []
    for p in src.rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                names = [n.module or ""]
            else:
                continue
            for name in names:
                if name.split(".")[0] in tools | {"scripts"}:
                    out.append(f"{p.relative_to(root).as_posix()}:{n.lineno} {name}")
    return out


# {
#   "責務": {"scan": "src と scripts の全ファイルを検査する"},
#   "引数": {"root": "リポジトリの直下"},
#   "戻り値": ["指摘の一覧"]
# }
def scan(root: Path) -> list[Finding]:
    out = []
    for folder in ("src", "scripts"):
        for p in sorted((root / folder).rglob("*.py")):
            out += check_source(p.read_text(encoding="utf-8"), p.relative_to(root).as_posix())
    for p in sorted((root / "docs" / "features").glob("*.md")):
        out += check_design(p.read_text(encoding="utf-8"), p.relative_to(root).as_posix())
    return out


# {
#   "責務": {"main": "検査して、基準を超えた指摘があれば終了コード1にする"},
#   "引数": [],
#   "戻り値": ["終了コード"]
# }
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    found = scan(ROOT)
    if args.write_baseline:
        counts = Counter((f.path, f.rule) for f in found)
        body = "".join(f"{p}\t{r}\t{n}\n" for (p, r), n in sorted(counts.items()))
        BASELINE.write_text(body, encoding="utf-8", newline="\n")
        print(f"基準を書きました: {sum(counts.values())}件")
        return 0
    baseline = {}
    if BASELINE.exists():
        for line in BASELINE.read_text(encoding="utf-8").splitlines():
            p, r, n = line.split("\t")
            baseline[(p, r)] = int(n)
    bad = new_findings(found, baseline)
    for f in bad:
        print(f"{f.path}:{f.line} {f.rule}")
    back = reverse_imports(ROOT)
    for line in back:
        print(f"{line} reverse-import")
    print(f"指摘 全{len(found)}件、基準を超える{len(bad)}件、依存の逆流{len(back)}件")
    return 1 if bad or back else 0


if __name__ == "__main__":
    sys.exit(main())
