"""手元のmain(共有の作業フォルダ)を origin/main へ早送りする。docs/workflow/worklog.md。

使い方: python scripts/sync_main.py [--check]
どのworktreeから実行しても、mainを開いている作業フォルダを対象にします。
動かすのは早送りだけです。直接のコミットや、取り込む変更と重なる未コミットがある時は、
何も変えずに名前を挙げて終了コード1で終わります。
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOWN = 20


# {
#   "責務": {"_git": "gitを実行して標準出力を返す"},
#   "引数": {"cwd": "作業フォルダ", "args": "gitの引数"},
#   "戻り値": ["標準出力の文字列"],
#   "エラー": ["gitが失敗した場合は CalledProcessError"]
# }
def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True, timeout=120)
    return done.stdout.decode("utf-8", errors="replace")


# {
#   "責務": {"main_checkout": "ブランチmainを開いている作業フォルダを返す"},
#   "引数": {"root": "同じリポジトリのどれかの作業フォルダ"},
#   "戻り値": ["パス。無ければNone"]
# }
def main_checkout(root: Path) -> Path | None:
    for block in _git(root, "worktree", "list", "--porcelain").split("\n\n"):
        fields = dict(x.split(" ", 1) for x in block.splitlines() if " " in x)
        if fields.get("branch") == "refs/heads/main":
            return Path(fields["worktree"])
    return None


# {
#   "責務": {"_counts": "mainだけにあるコミット数と、origin/mainだけにあるコミット数を数える"},
#   "引数": {"main": "mainの作業フォルダ"},
#   "戻り値": ["(直接のコミット数, 遅れの数)"]
# }
def _counts(main: Path) -> tuple[int, int]:
    ahead, behind = _git(main, "rev-list", "--left-right", "--count", "HEAD...origin/main").split()
    return int(ahead), int(behind)


# {
#   "責務": {"_overlap": "取り込む変更と重なる未コミットのファイルを返す"},
#   "引数": {"main": "mainの作業フォルダ"},
#   "戻り値": ["ファイル名の一覧"]
# }
def _overlap(main: Path) -> list[str]:
    entries = _git(main, "status", "--porcelain", "-uall", "--no-renames", "-z").split("\0")
    dirty = {e[3:] for e in entries if e}
    incoming = _git(main, "diff", "--name-only", "--no-renames", "-z", "HEAD", "origin/main")
    return sorted(dirty & set(incoming.split("\0")))


# {
#   "責務": {"_describe": "ずれを1行の文にする"},
#   "引数": {"ahead": "直接のコミット数", "behind": "遅れの数"},
#   "戻り値": ["文"]
# }
def _describe(ahead: int, behind: int) -> str:
    return f"手元のmain: origin/mainより遅れ{behind}件・直接のコミット{ahead}件"


# {
#   "責務": {"warning": "作業の前の要約に出す、手元のmainのずれの警告を返す(通信しない)"},
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["行の一覧(ずれが無いか、gitが使えなければ空)"]
# }
def warning(root: Path) -> list[str]:
    try:
        main = main_checkout(root)
        if main is None:
            return []
        ahead, behind = _counts(main)
    except OSError, subprocess.SubprocessError, ValueError:
        return []
    if not ahead and not behind:
        return []
    return [f"{_describe(ahead, behind)} (python scripts/sync_main.py で揃える)"]


# {
#   "責務": {"sync": "originを取得し、安全な時だけ手元のmainを早送りする"},
#   "処理": {"直接のコミット": "止める", "重なる未コミット": "名前を挙げて止める", "ほか": "早送り"},
#   "引数": {"root": "プロジェクト", "check": "真なら報告だけで動かさない"},
#   "戻り値": ["(終了コード, 行の一覧)。揃っていれば0、揃っていなければ1"],
#   "副作用": ["originの取得と、mainの早送り(作業フォルダのファイルが新しくなる)"]
# }
def sync(root: Path, check: bool = False) -> tuple[int, list[str]]:
    main = main_checkout(root)
    if main is None:
        return 0, ["mainを開いている作業フォルダはありません"]
    _git(main, "fetch", "-q", "origin")
    ahead, behind = _counts(main)
    if not ahead and not behind:
        return 0, ["手元のmainは origin/main と同じです"]
    lines = [_describe(ahead, behind)]
    if ahead:
        lines.append("mainの作業フォルダに直接のコミットがあります。自分の枝へ移してから揃えます:")
        lines += _git(main, "log", "--format=  %h %s", "origin/main..HEAD").splitlines()[:SHOWN]
        return 1, lines
    blocked = _overlap(main)
    if blocked:
        lines.append(
            f"取り込む変更と重なる未コミットが{len(blocked)}件あります。持ち主が片づけます:"
        )
        lines += [f"  {name}" for name in blocked[:SHOWN]]
        return 1, lines
    if check:
        return 1, [*lines, "早送りできます(--checkのため動かしていません)"]
    _git(main, "merge", "-q", "--ff-only", "origin/main")
    return 0, [*lines, "早送りしました"]


# {
#   "責務": {"main": "引数を読んで同期し、結果を表示する"},
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="手元のmainを origin/main へ早送りする")
    ap.add_argument("--check", action="store_true", help="報告だけで動かさない")
    code, lines = sync(ROOT, ap.parse_args().check)
    print("\n".join(lines))
    sys.exit(code)


if __name__ == "__main__":
    main()
