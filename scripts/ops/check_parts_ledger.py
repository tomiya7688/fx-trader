"""部品と案の台帳(config/parts_ledger.toml)を検査する。

検査の内容は次のとおり。
(a) 台帳にないモジュール・研究スクリプト・案・設計書があれば非0で終了する。
(b) 台帳にあるがファイル(または案のID)がない行があれば非0で終了する。
(c) 「予想に接続」「取引に接続」と書いた行が、物差しまたは取引器から import をたどって到達できなければ非0で終了する。
(d) --report で状態ごとの件数と、測って不採用の理由4つと分類の件数・次に測る一覧を出す。
測って不採用の行は、理由(reasons)または分類(verdict)と必須項目(件数・期間など)がなければ非0で終了する。
"""

import argparse
import ast
import re
import sys
import tomllib
from pathlib import Path

LEDGER_REL = "config/parts_ledger.toml"
STATES = ["予想に接続", "取引に接続", "測って不採用", "未接続", "土台で接続不要"]
KINDS = ["特徴", "局面", "予想", "まとめ", "取引", "費用", "収集", "道具"]
VERDICTS = ["判定済み", "分からない", "測定に欠陥の疑い"]
REASONS = ["効果が小さい", "関係ない", "調整不足の疑い", "他の要因に負けている"]
REJECT_FIELDS = [
    "verdict",
    "n_samples",
    "period",
    "symbols_bars",
    "configs",
    "regimes_split",
    "control",
    "cost_stage",
    "ci_upper",
    "remeasured",
    "record",
]
NONE_VALUE = "記録なし"


# {
#   "責務": "src/fx_trader 配下の Python ファイルを、ドット区切りのモジュール名へ対応付ける。",
#   "処理": "rglob で列挙し、パスから名前を作る。__init__ はパッケージ名に対応させる。",
#   "引数": "root(Path) リポジトリのルート",
#   "戻り値": "モジュール名から Path への辞書(dict[str, Path])"
# }
def _module_index(root: Path) -> dict[str, Path]:
    base = root / "src"
    index: dict[str, Path] = {}
    for f in base.joinpath("fx_trader").rglob("*.py"):
        parts = list(f.relative_to(base).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        index[".".join(parts)] = f
    return index


# {
#   "責務": "ファイルが import しているfx_trader内の名前を集める(関数内の import も含む)。",
#   "処理": "ast で走査し、絶対 import と相対 import を完全な名前へ直す。",
#   "引数": "path(Path) 対象ファイル, modname(str) そのモジュール名, is_pkg(bool) パッケージの __init__ か",
#   "戻り値": "fx_trader で始まる名前の集合(set[str])"
# }
def _imports(path: Path, modname: str, is_pkg: bool) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                pkg = modname.split(".") if is_pkg else modname.split(".")[:-1]
                up = node.level - 1
                if up:
                    pkg = pkg[:-up]
                base = ".".join(pkg + ([node.module] if node.module else []))
            if base:
                names.add(base)
                names.update(base + "." + a.name for a in node.names)
    return {n for n in names if n.startswith("fx_trader")}


# {
#   "責務": "根のファイルから import をたどって到達できるファイルの集合を求める。",
#   "処理": "深さ優先で走査する。各モジュールの親パッケージの __init__ も実行されるものとして含める。",
#   "引数": "roots(list[Path]) 出発点, root(Path) リポジトリのルート",
#   "戻り値": "到達できたファイルの集合(set[Path])"
# }
def _reachable(roots: list[Path], root: Path) -> set[Path]:
    index = _module_index(root)
    seen: set[Path] = set()
    stack = list(roots)
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        modname, is_pkg = "", False
        if f.is_relative_to(root / "src"):
            parts = list(f.relative_to(root / "src").with_suffix("").parts)
            is_pkg = parts[-1] == "__init__"
            if is_pkg:
                parts = parts[:-1]
            modname = ".".join(parts)
            for i in range(1, len(parts)):
                parent = index.get(".".join(parts[:i]))
                if parent is not None:
                    stack.append(parent)
        for name in _imports(f, modname, is_pkg):
            # 長い名前から順に、最初に見つかったモジュールへ対応付ける
            pieces = name.split(".")
            for i in range(len(pieces), 0, -1):
                hit = index.get(".".join(pieces[:i]))
                if hit is not None:
                    stack.append(hit)
                    break
    return seen


# {
#   "責務": "台帳に必要な対象(モジュール・研究スクリプト・案・設計書)の一覧を作る。",
#   "処理": "src/fx_trader の .py(__init__ 除く)、scripts/research の .py、config/ideas の id、docs/features の .md を集める。",
#   "引数": "root(Path) リポジトリのルート",
#   "戻り値": "台帳の path に使う文字列の集合(set[str])"
# }
def _inventory(root: Path) -> set[str]:
    items: set[str] = set()
    for f in (root / "src").joinpath("fx_trader").rglob("*.py"):
        if f.name != "__init__.py":
            items.add(f.relative_to(root).as_posix())
    for f in (root / "scripts" / "research").glob("*.py"):
        items.add(f.relative_to(root).as_posix())
    for f in (root / "config" / "ideas").glob("*.toml"):
        data = tomllib.loads(f.read_text(encoding="utf-8"))
        rel = f.relative_to(root).as_posix()
        for it in data.get("idea", []):
            items.add(f"{rel}#{it['id']}")
    for f in (root / "docs" / "features").glob("*.md"):
        items.add(f.relative_to(root).as_posix())
    return items


# {
#   "責務": "台帳を読み込む。",
#   "処理": "tomllib で読み、存在しなければ例外にする。",
#   "引数": "root(Path) リポジトリのルート",
#   "戻り値": "台帳の内容(dict)"
# }
def _load(root: Path) -> dict:
    return tomllib.loads((root / LEDGER_REL).read_text(encoding="utf-8"))


# {
#   "責務": "測って不採用の行の分類と必須項目を検査する。",
#   "処理": "必須項目の有無、分類の値、効果が小さいの場合の区間の上限、欠陥の疑いの根拠を確かめる。",
#   "引数": "row(dict) 台帳の1行",
#   "戻り値": "誤りの説明の一覧(list[str])、誤りがなければ空"
# }
def _verdict_errors(row: dict) -> list[str]:
    errors = []
    for key in REJECT_FIELDS:
        if not str(row.get(key, "")).strip():
            errors.append(f"必須項目 {key} がない")
    verdict = row.get("verdict", "")
    reasons = row.get("reasons", [])
    if verdict not in VERDICTS:
        errors.append(f"分類 {verdict!r} が不正")
    if not isinstance(reasons, list) or any(r not in REASONS for r in reasons):
        errors.append(f"理由 {reasons!r} が不正(使える値: {REASONS})")
        return errors
    if reasons:
        if verdict != "判定済み":
            errors.append("理由があるのに分類が判定済みでない")
        if not str(row.get("evidence", "")).strip():
            errors.append("理由の根拠の値(evidence)がない")
    elif verdict == "判定済み":
        errors.append("判定済みなのに理由がない")
    if ("効果が小さい" in reasons or "関係ない" in reasons) and row.get(
        "ci_upper", NONE_VALUE
    ) == NONE_VALUE:
        errors.append("効果が小さい・関係ないの判定に区間の上限が記録なし")
    if "関係ない" in reasons and row.get("regimes_split", NONE_VALUE) == NONE_VALUE:
        errors.append("関係ないの判定に局面分割が記録なし")
    if verdict == "分からない" and not str(row.get("measure_needed", "")).strip():
        errors.append("分からないなのに判定に要る測定(measure_needed)がない")
    if verdict == "測定に欠陥の疑い" and not str(row.get("defect_note", "")).strip():
        errors.append("測定に欠陥の疑いの根拠(defect_note)がない")
    return errors


# {
#   "責務": "台帳の(a)〜(c)と測って不採用の分類を検査し、(d)の集計を作る。",
#   "処理": "台帳の行を照合し、誤りを一覧にする。接続は roots からの到達で確かめる。",
#   "引数": "root(Path) リポジトリのルート",
#   "戻り値": "(誤りの一覧 list[str], 集計 dict)。集計は state_counts・verdict_counts・unresolved(分からない・欠陥の一覧)・unconnected(未接続の一覧)を持つ"
# }
def check(root: Path) -> tuple[list[str], dict]:
    ledger = _load(root)
    errors: list[str] = []
    rows = ledger.get("part", [])
    roots_cfg = ledger.get("roots", {})
    predict_roots = [root / p for p in roots_cfg.get("predict", [])]
    trade_roots = [root / p for p in roots_cfg.get("trade", [])]

    paths = [r.get("path", "") for r in rows]
    for dup in {p for p in paths if paths.count(p) > 1}:
        errors.append(f"台帳に重複: {dup}")

    inventory = _inventory(root)
    for missing in sorted(inventory - set(paths)):
        errors.append(f"(a) 台帳にない: {missing}")

    pred_reach = _reachable(predict_roots, root) if predict_roots else set()
    trade_reach = _reachable(trade_roots, root) if trade_roots else set()

    state_counts: dict[str, int] = {}
    verdict_counts = {v: 0 for v in VERDICTS}
    reason_counts = {r: 0 for r in REASONS}
    unresolved: list[str] = []
    unconnected: list[str] = []
    for r in rows:
        path = r.get("path", "")
        state = r.get("state", "")
        kind = r.get("kind", "")
        if state not in STATES:
            errors.append(f"状態 {state!r} が不正: {path}")
        if kind not in KINDS:
            errors.append(f"種類 {kind!r} が不正: {path}")
        if not str(r.get("basis", "")).strip():
            errors.append(f"根拠(basis)がない: {path}")
        state_counts[state] = state_counts.get(state, 0) + 1
        if state == "未接続":
            unconnected.append(f"{kind}: {path}")

        file_part, _, idea_id = path.partition("#")
        target = root / file_part
        if not target.is_file():
            errors.append(f"(b) ファイルがない: {path}")
        elif idea_id:
            text = target.read_text(encoding="utf-8")
            if not re.search(rf'^id\s*=\s*"{re.escape(idea_id)}"', text, re.M):
                errors.append(f"(b) 案のIDがない: {path}")

        if state in ("予想に接続", "取引に接続"):
            if idea_id:
                errors.append(f"(c) 案は接続できない: {path}")
            else:
                reach = pred_reach if state == "予想に接続" else trade_reach
                if target.resolve() not in {p.resolve() for p in reach}:
                    errors.append(f"(c) import で到達できない: {path}({state})")

        if state == "測って不採用":
            errs = _verdict_errors(r)
            errors.extend(f"測って不採用 {path}: {e}" for e in errs)
            verdict = r.get("verdict", "")
            if verdict in verdict_counts:
                verdict_counts[verdict] += 1
            for reason in r.get("reasons", []):
                if reason in reason_counts:
                    reason_counts[reason] += 1
            if verdict == "分からない":
                unresolved.append(f"{verdict}: {path} / 次に測る: {r.get('measure_needed', '')}")
            elif verdict == "測定に欠陥の疑い":
                unresolved.append(f"{verdict}: {path} / 根拠: {r.get('defect_note', '')}")

    report = {
        "state_counts": state_counts,
        "verdict_counts": verdict_counts,
        "reason_counts": reason_counts,
        "unresolved": unresolved,
        "unconnected": sorted(unconnected),
    }
    return errors, report


# {
#   "責務": "台帳の検査を実行し、終了コードを返す。",
#   "処理": "引数を読み、check を呼ぶ。--report のときは集計を出す。誤りがあれば一覧を出し1を返す。",
#   "引数": "argv(list[str] | None) コマンドライン引数。None なら sys.argv を使う",
#   "戻り値": "終了コード(int) 0は合格、1は誤りあり"
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="部品と案の台帳を検査する")
    parser.add_argument(
        "--root", default=str(Path(__file__).resolve().parents[2]), help="リポジトリのルート"
    )
    parser.add_argument("--report", action="store_true", help="状態ごとの件数と未接続の一覧を出す")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    errors, report = check(root)
    if args.report:
        print("状態ごとの件数:")
        for state in STATES:
            print(f"  {state}: {report['state_counts'].get(state, 0)}")
        print("測って不採用の判定(理由は複数可):")
        for reason in REASONS:
            print(f"  理由 {reason}: {report['reason_counts'][reason]}")
        for verdict in VERDICTS:
            print(f"  分類 {verdict}: {report['verdict_counts'][verdict]}")
        print("次に測るべき一覧(分からない・測定に欠陥の疑い):")
        for line in report["unresolved"]:
            print(f"  {line}")
        print("未接続の一覧(種類: path):")
        for line in report["unconnected"]:
            print(f"  {line}")
    for e in errors:
        print(f"NG {e}", file=sys.stderr)
    if errors:
        print(f"誤り {len(errors)} 件", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    # 出力は呼び出し側の文字コードに依らず UTF-8 で出す(Windows のパイプで文字化けしないように)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
