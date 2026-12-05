"""複数の実装者(チャット・クラウド)の間で、やったこと・次・注意・触っている領域を共有する。設計は docs/workflow/worklog.md。

実行:
  python scripts/worklog.py recent            直近の記録
  python scripts/worklog.py add --area 先行遅行 --did "..." --next "..." [--warn "..."] [--files a b]
  python scripts/worklog.py claim --name xlag --purpose "..." --files src/fx_trader/flows/
  python scripts/worklog.py release --name xlag
  python scripts/worklog.py claims            宣言中の領域
記録は1件1ファイル(docs/workflow/log/、claims/)で、複数の人が同時に書いても衝突しない。
"""

import argparse
import datetime as dt
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG, CLAIMS = Path("docs/workflow/log"), Path("docs/workflow/claims")
STALE_DAYS = 14


# {
#   "責務": {"_slug": "ファイル名に使える短い名前にする"},
#   "引数": {"text": "元の文字列"},
#   "戻り値": ["英数字・日本語・ハイフンだけの名前"]
# }
def _slug(text: str) -> str:
    return re.sub(r"[^\w\-]+", "-", text).strip("-")[:40] or "note"


# {
#   "責務": {"_parse": "「キー: 値」の行を辞書にする"},
#   "引数": {"path": "記録のファイル"},
#   "戻り値": ["{キー: 値}"]
# }
def _parse(path: Path) -> dict:
    out: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([^:：\s]{1,12})[:：]\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


# {
#   "責務": {"add": "やったこと・次・注意を1件のファイルとして残す"},
#   "引数": {"root": "プロジェクト", "area": "領域", "did": "やったこと", "nxt": "次にやること", "warn": "注意(落とし穴・未確認)", "files": "触った場所", "now": "時刻"},
#   "戻り値": ["書いたファイル"],
#   "副作用": ["docs/workflow/log/ にファイルを作る"]
# }
def add(
    root: Path, area: str, did: str, nxt: str, warn: str, files: list[str], now: dt.datetime
) -> Path:
    folder = root / LOG
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now:%Y%m%d-%H%M%S}-{_slug(area)}.md"
    body = [f"日時: {now:%Y-%m-%d %H:%M} UTC", f"領域: {area}", f"やった: {did}", f"次: {nxt}"]
    body += [f"注意: {warn}"] if warn else []
    body += [f"場所: {' '.join(files)}"] if files else []
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return path


# {
#   "責務": {"recent": "直近の記録を新しい順に、1件ずつ文字列にして返す"},
#   "引数": {"root": "プロジェクト", "n": "件数"},
#   "戻り値": ["記録の文字列の一覧"]
# }
def recent(root: Path, n: int = 8) -> list[str]:
    files = sorted((root / LOG).glob("*.md"), reverse=True)[:n]
    out = []
    for f in files:
        d = _parse(f)
        text = f"{d.get('日時', '')} [{d.get('領域', '')}] やった: {d.get('やった', '')} / 次: {d.get('次', '')}"
        if d.get("注意"):
            text += f" / 注意: {d['注意']}"
        if d.get("場所"):
            text += f" / 場所: {d['場所']}"
        out.append(text)
    return out


# {
#   "責務": {"active_claims": "宣言中(完了でなく14日以内)の領域を返す"},
#   "引数": {"root": "プロジェクト", "now": "時刻"},
#   "戻り値": ["{名前, 目的, 場所, 開始}の一覧"]
# }
def active_claims(root: Path, now: dt.datetime) -> list[dict]:
    out = []
    for f in sorted((root / CLAIMS).glob("*.md")):
        d = _parse(f)
        if d.get("状態") != "作業中":
            continue
        started = dt.datetime.strptime(d["開始"][:10], "%Y-%m-%d").replace(tzinfo=dt.UTC)
        if now - started > dt.timedelta(days=STALE_DAYS):
            continue
        out.append(
            {
                "名前": d["名前"],
                "目的": d.get("目的", ""),
                "場所": d.get("場所", ""),
                "開始": d["開始"],
            }
        )
    return out


# {
#   "責務": {"_overlap": "2つの場所の一覧が、同じか上下の関係の場所を含むか"},
#   "引数": {"a": "場所の一覧", "b": "場所の一覧"},
#   "戻り値": ["重なる場所の一覧"]
# }
def _overlap(a: list[str], b: list[str]) -> list[str]:
    return [f"{x}~{y}" for x in a for y in b if x.startswith(y) or y.startswith(x)]


# {
#   "責務": {"claim": "触る場所を宣言する。既に宣言中の領域と重なれば警告の行を返す"},
#   "引数": {"root": "プロジェクト", "name": "名前", "purpose": "目的", "files": "場所", "now": "時刻"},
#   "戻り値": ["警告の行(重ならなければ空)"],
#   "副作用": ["docs/workflow/claims/<名前>.md を作る"]
# }
def claim(root: Path, name: str, purpose: str, files: list[str], now: dt.datetime) -> list[str]:
    warns = []
    for c in active_claims(root, now):
        hit = _overlap(files, c["場所"].split())
        if c["名前"] != name and hit:
            warns.append(
                f"重なり: {c['名前']}({c['目的']}) と {', '.join(hit)}。分担を決めてから触る"
            )
    folder = root / CLAIMS
    folder.mkdir(parents=True, exist_ok=True)
    text = f"名前: {name}\n目的: {purpose}\n場所: {' '.join(files)}\n開始: {now:%Y-%m-%d}\n状態: 作業中\n"
    (folder / f"{_slug(name)}.md").write_text(text, encoding="utf-8")
    return warns


# {
#   "責務": {"release": "宣言を完了にする"},
#   "引数": {"root": "プロジェクト", "name": "名前", "now": "時刻"},
#   "戻り値": [],
#   "副作用": ["claims/<名前>.md の状態を完了にする"]
# }
def release(root: Path, name: str, now: dt.datetime) -> None:
    path = root / CLAIMS / f"{_slug(name)}.md"
    text = path.read_text(encoding="utf-8").replace("状態: 作業中", f"状態: 完了 {now:%Y-%m-%d}")
    path.write_text(text, encoding="utf-8")


# {
#   "責務": {"_branches": "worktreeの枝のうち、origin/mainより進んでいるか未コミットがあるものを返す"},
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["行の一覧(gitが使えなければ空)"]
# }
def _branches(root: Path) -> list[str]:
    def git(*a, cwd=root):
        return subprocess.run(
            ["git", *a], cwd=cwd, capture_output=True, text=True, timeout=20
        ).stdout

    try:
        out = []
        for block in git("worktree", "list", "--porcelain").split("\n\n"):
            p = dict(x.split(" ", 1) for x in block.splitlines() if " " in x)
            if "worktree" not in p or not p.get("branch"):
                continue
            wt = Path(p["worktree"])
            ahead = git("rev-list", "--count", "origin/main..HEAD", cwd=wt).strip()
            dirty = bool(git("status", "--porcelain", "-uno", cwd=wt).strip())
            if ahead not in ("", "0") or dirty:
                name = p["branch"].removeprefix("refs/heads/")
                out.append(
                    f"{name}: main未反映{ahead}件{'、未コミットあり' if dirty else ''} ({wt.name})"
                )
        return out
    except Exception:
        return []


# {
#   "責務": {"_main_warning": "手元のmainが origin/main とずれていれば警告の行を返す"},
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["行の一覧"]
# }
def _main_warning(root: Path) -> list[str]:
    spec = importlib.util.spec_from_file_location(
        "sync_main", Path(__file__).with_name("sync_main.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.warning(root)


# {
#   "責務": {"brief_section": "knowledge.py brief に出す、宣言中の領域・直近の記録・未反映の枝"},
#   "引数": {"root": "プロジェクト", "now": "時刻"},
#   "戻り値": ["行の一覧"]
# }
def brief_section(root: Path, now: dt.datetime) -> list[str]:
    lines = [
        "",
        "[他の実装者との共有] docs/workflow/worklog.md (python scripts/worklog.py add/claim)",
    ]
    claims = active_claims(root, now)
    lines += [
        f"  宣言中: {c['名前']} {c['開始']} {c['目的']} 場所: {c['場所']}" for c in claims
    ] or ["  宣言中: なし"]
    log = recent(root, 8)
    lines += ["  直近の記録:"] + [f"    {x}" for x in log] if log else ["  直近の記録: なし"]
    lines += [f"  未反映: {x}" for x in _branches(root)]
    lines += [f"  警告: {x}" for x in _main_warning(root)]
    return lines


# {
#   "責務": {"main": "作業記録と宣言の指定を受け取り、指定の処理を実行する"},
#   "処理": ["指定を読み、処理ごとに必須の指定が欠けていれば使い方を表示して終える", "処理を実行して結果を表示する"],
#   "引数": [],
#   "戻り値": [],
#   "エラー": ["必須の指定の欠けは終了コード2"]
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["recent", "add", "claim", "release", "claims"])
    ap.add_argument("--area")
    ap.add_argument("--did")
    ap.add_argument("--next", dest="nxt", default="")
    ap.add_argument("--warn", default="")
    ap.add_argument("--name")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--files", nargs="*", default=[])
    a = ap.parse_args()
    # 欠けた指定は、途中の例外でなく使い方の表示で止める
    required = {"add": ("area", "did"), "claim": ("name",), "release": ("name",)}
    missing = [f"--{k}" for k in required.get(a.cmd, ()) if not getattr(a, k)]
    if missing:
        ap.error(f"{a.cmd} には {' '.join(missing)} が要ります")
    now = dt.datetime.now(dt.UTC)
    if a.cmd == "recent":
        print("\n".join(recent(ROOT, 15)) or "記録なし")
    elif a.cmd == "add":
        print(add(ROOT, a.area, a.did, a.nxt, a.warn, a.files, now))
    elif a.cmd == "claim":
        print("\n".join(claim(ROOT, a.name, a.purpose, a.files, now)) or "宣言しました")
    elif a.cmd == "release":
        release(ROOT, a.name, now)
    else:
        rows = [
            f"{c['名前']} {c['開始']} {c['目的']} {c['場所']}" for c in active_claims(ROOT, now)
        ]
        print("\n".join(rows) or "なし")


if __name__ == "__main__":
    main()
