"""作業の前に必ず見る要約(brief)と、過去の知見の検索(find)。設計は docs/workflow/knowledge.md。

実行:
  python scripts/knowledge.py brief
  python scripts/knowledge.py find 先行遅行 指値
"""

import datetime as dt
import importlib.util
import json
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAILY_MAX_AGE_H = 36  # 1日1回の定期実行が、これより古ければ止まっていると知らせる
# 検索の順。記録を先に見る
_FIRST = ("docs/features/adoption-log.md", "docs/features/idea-registry.md", "docs/requirements.md")


# {
#   "責務": {"_read": "ファイルがあれば中身を返す"},
#   "引数": {"path": "場所"},
#   "戻り値": {"text": "中身。なければ空"}
# }
def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig") if path.exists() else ""


# {
#   "責務": {"rules": "利用者の恒常の指示の見出しを返す"},
#   "引数": {"root": "プロジェクトの場所"},
#   "戻り値": {"lines": "番号と見出しの一覧"}
# }
def rules(root: Path) -> list[str]:
    text = _read(root / "docs" / "requirements.md")
    section = re.search(r"^## 2\. .*?(?=^## 3\.|\Z)", text, re.M | re.S)
    found = re.findall(
        r"^(?:- )?(?:\*\*)?(\d+)\.\s*(?:\*\*)?([^*:：\n]+)", section[0] if section else "", re.M
    )
    return [f"{number}. {title.strip()[:70]}" for number, title in found]


# {
#   "責務": {"missing_parts": "宣言した部品のうち、入っていないか版の違うものを返す"},
#   "処理": ["pyprojectの依存を読む", "Pythonの版の条件に合わないものは除く", "入っている版と比べる"],
#   "引数": {"root": "プロジェクトの場所"},
#   "戻り値": {"lines": "足りない部品の一覧"}
# }
def missing_parts(root: Path) -> list[str]:
    text = _read(root / "pyproject.toml")
    if not text:
        return []
    project = tomllib.loads(text)["project"]
    wanted = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        wanted += group
    out = []
    for item in dict.fromkeys(wanted):
        spec, _, marker = item.partition(";")
        limit = re.search(r"python_version\s*<\s*'(\d+)\.(\d+)'", marker)
        if limit and sys.version_info[:2] >= (int(limit[1]), int(limit[2])):
            continue
        name, _, version = spec.strip().partition("==")
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            out.append(f"{name}=={version} が未導入")
            continue
        if version and have != version:
            out.append(f"{name} は {have}(宣言は {version})")
    return out


# {
#   "責務": {"_worklog": "他の実装者との共有(宣言中の領域・直近の記録・未反映の枝)の行を返す"},
#   "引数": {"root": "プロジェクトの場所"},
#   "戻り値": {"lines": "行の一覧。worklog.pyが無ければ空"}
# }
def _worklog(root: Path) -> list[str]:
    path = root / "scripts" / "worklog.py"
    if not path.is_file():
        return []
    spec = importlib.util.spec_from_file_location("worklog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.brief_section(root, dt.datetime.now(dt.UTC))


# {
#   "責務": {"daily_status": "定期の前向きの確認の最後の状態と引き継ぎの行を返す"},
#   "引数": {"root": "プロジェクトの場所", "now": "現在"},
#   "戻り値": ["行の一覧。一度も実行していなければ空"]
# }
def daily_status(root: Path, now: dt.datetime) -> list[str]:
    text = _read(root / "results" / "ops" / "daily_status.json")
    if not text:
        return []
    body = json.loads(text)
    ran = dt.datetime.fromisoformat(body["ran_at"])
    lines = ["", f"[定期の確認] 最後の実行 {ran:%Y-%m-%d %H:%M} UTC (scripts/ops/daily_forward.py)"]
    age = (now - ran).total_seconds() / 3600
    if age > DAILY_MAX_AGE_H:
        lines.append(f"  {age:.0f}時間前から止まっています。定期実行を確かめてください")
    lines += [f"  {note}" for note in body["alerts"]] or ["  問題なし"]
    return lines


# {
#   "責務": {"brief": "作業の前に見る要約を作る"},
#   "引数": {"root": "プロジェクトの場所"},
#   "戻り値": {"text": "要約"}
# }
def brief(root: Path = ROOT) -> str:
    lines = [
        "== 作業の前の要約 (python scripts/knowledge.py) ==",
        "",
        "[恒常の指示] docs/requirements.md",
    ]
    lines += rules(root)
    lines += ["", "[今の予想の版] docs/features/prediction-scoreboard.md"]
    champion = _read(root / "results" / "scoreboard" / "champion.json")
    if champion:
        record = json.loads(champion)
        lines.append(f"版 {record['champion']} ({record['run']})")
        for market, s in record["markets"].items():
            lines.append(
                f"  {market}: 値幅の基準との比 {s['size_skill']:+.1%}、ブライア {s['brier']:.4f}、"
                f"日の損益 {s['money_per_day_bp']:+.2f}bp、日の勝率 {s['win_days']:.1%}"
            )
    else:
        lines.append("まだ測っていません")
    history = _read(root / "results" / "scoreboard" / "history.jsonl").splitlines()
    for line in history[-3:]:
        record = json.loads(line)
        adopted = [d["variant"] for d in record["decisions"] if d["adopted"]]
        lines.append(f"  履歴 {record['logged_at']}: 採用 {adopted or 'なし'}")
    lines += ["", "[次の仕事] docs/workflow/next.md"]
    queue = _read(root / "docs" / "workflow" / "next.md").splitlines()
    lines += [line for line in queue if re.match(r"\s*\d+\.", line)][:15]
    lines += [
        "",
        "[文書と検証] 設計は docs/README.md、検証は docs/verification/README.md、コードと文書の対応は docs/code-map.md",
        "  書く時は skill doc-writing-ja、設計は design-proposal、検証の記録は verification-record、調査は research-survey",
        "  設計が変わったら本文を今の姿へ書き換える(日付つきの節を足さない)。検証は記録を書きポータルに載せる",
    ]
    lines += ["", "[部品]"]
    lines += missing_parts(root) or ["宣言した部品は全部入っています"]
    lines += _worklog(root)
    lines += daily_status(root, dt.datetime.now(dt.UTC))
    lines += [
        "",
        "作業を始める前に: python scripts/knowledge.py find <言葉> で過去の結果を確かめ、",
        "対象の設計書を読む。予想を変える時は skill prediction-work の手順に従う。",
    ]
    return "\n".join(lines)


# {
#   "責務": {"find": "全部の言葉を含む行を、記録、設計書、案の順に返す"},
#   "引数": {"root": "プロジェクトの場所", "words": "言葉の一覧", "limit": "行の上限"},
#   "戻り値": {"lines": "「ファイル:行: 内容」の一覧"}
# }
def find(root: Path, words: list[str], limit: int = 40) -> list[str]:
    paths = [root / name for name in _FIRST]
    paths += sorted((root / "docs").rglob("*.md")) + sorted((root / "config" / "ideas").glob("*"))
    need = [word.lower() for word in words]
    out = []
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        for number, line in enumerate(_read(path).splitlines(), 1):
            if all(word in line.lower() for word in need):
                out.append(f"{path.relative_to(root).as_posix()}:{number}: {line.strip()[:200]}")
                if len(out) >= limit:
                    return out
    return out


# {
#   "責務": {"main": "briefかfindを実行して表示する"},
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    command, *words = sys.argv[1:] or ["brief"]
    if command == "find" and words:
        print("\n".join(find(ROOT, words)) or "見つかりません")
    elif command == "brief":
        print(brief(ROOT))
    else:
        sys.exit("使い方: knowledge.py brief | find <言葉...>")


if __name__ == "__main__":
    main()
