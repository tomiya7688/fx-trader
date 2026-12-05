"""手元のmain(共有の作業フォルダ)を origin/main へ早送りする。docs/workflow/worklog.md。

使い方: python scripts/sync_main.py [--check]
どのworktreeから実行しても、mainを開いている作業フォルダを対象にします。
動かすのは早送りだけです。直接のコミットや、取り込む変更と重なる未コミットがある時は、
取り込む変更が上書きする、gitが追っていない手元のファイル(無視指定を含む)がある時も同じです。
"""

import argparse
import os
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
#   "責務": {"_hidden_overlap": "取り込むと上書きされる、gitが追っていない手元のファイルを返す(無視指定を含む)"},
#   "処理": {"追加される場所": "手元に追っていないファイルがある", "途中の階層": "フォルダが要る所にファイルがある", "追加先がフォルダ": "中の追っていないファイル"},
#   "引数": {"main": "mainの作業フォルダ"},
#   "戻り値": ["ファイル名の一覧"]
# }
def _hidden_overlap(main: Path) -> list[str]:
    added = _git(
        main, "diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", "HEAD", "origin/main"
    ).split("\0")
    # 大文字小文字を区別しないファイルシステムでは、綴りの変更だけのファイルを手元の別物と数えません。
    ignorecase = _git(main, "config", "--default", "false", "--get", "core.ignorecase").strip()
    fold = str.casefold if ignorecase == "true" else str
    tracked = {fold(x) for x in _git(main, "ls-files", "-z").split("\0") if x}
    hit: set[str] = set()
    for name in filter(None, added):
        parts = name.split("/")
        for depth in range(1, len(parts) + 1):
            rel = "/".join(parts[:depth])
            path = main / rel
            if path.is_dir() and not path.is_symlink():
                if depth == len(parts):
                    inside = (
                        x.relative_to(main).as_posix() for x in path.rglob("*") if x.is_file()
                    )
                    hit.update(x for x in inside if fold(x) not in tracked)
                continue
            if os.path.lexists(path) and fold(rel) not in tracked:
                hit.add(rel)
            break
    return sorted(hit)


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
#   "処理": {"直接のコミット": "止める", "重なる未コミット": "名前を挙げて止める", "上書きされる追っていないファイル": "名前を挙げて止める", "ほか": "早送り"},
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
    hidden = _hidden_overlap(main)
    if hidden:
        lines.append(
            f"取り込むと上書きされる、gitが追っていない手元のファイル(無視指定を含む)が{len(hidden)}件あります。持ち主が片づけます:"
        )
        lines += [f"  {name}" for name in hidden[:SHOWN]]
        return 1, lines
    if check:
        return 1, [*lines, "早送りできます(--checkのため動かしていません)"]
    try:
        # 調べた後に手元へ増えた無視指定のファイルも、gitに上書きさせません。
        _git(main, "merge", "-q", "--ff-only", "--no-overwrite-ignore", "origin/main")
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", errors="replace").splitlines()[:SHOWN]
        return 1, [*lines, "早送りできませんでした。gitの出力:", *detail]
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
