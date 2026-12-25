"""複数の実装者(チャット・クラウド)の間で、やったこと・次・注意・触っている領域を共有する。

設計は docs/workflow/worklog.md、担当の決まりは docs/workflow/roles.md。

実行:
  python scripts/worklog.py recent            直近の記録
  python scripts/worklog.py add --area 先行遅行 --did "..." --next "..." [--warn "..."] [--files a b]
  python scripts/worklog.py claim --name xlag --role 研究 --purpose "..." --files src/fx_trader/flows/ [--report] [--agreed "理由"]
  python scripts/worklog.py release --name xlag [--to 引き継ぎ先の宣言]
  python scripts/worklog.py claims            宣言中の領域
  python scripts/worklog.py request --role 運用 --purpose "頼むこと" [--area 差出の担当]
  python scripts/worklog.py answer --name <依頼の名前> --did "対応"
記録は1件1ファイル(docs/workflow/log/、claims/、requests/)で、複数の人が同時に書いても衝突しない。
"""

import argparse
import contextlib
import datetime as dt
import importlib.util
import re
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG, CLAIMS = Path("docs/workflow/log"), Path("docs/workflow/claims")
REQUESTS, ROLES = Path("docs/workflow/requests"), Path("config/roles.toml")
STALE_DAYS = 14
QUIET_DAYS = 2
# 宛先の担当に作業中の宣言がないまま、この時間を過ぎた依頼は統合・設計へ回す
ROUTE_HOURS = 24
DESIGN_ROLE = "統合・設計"
# 作業コピーの未コミット確認に使う全体の時間上限(秒)と並列数。打ち切りは「未確認」として表示する
_BRANCH_BUDGET_S = 15.0
_BRANCH_WORKERS = 6


# 要約の1回の実行の中だけ使う覚え書き。Noneの間は覚えず、書く処理には影響しない
_MEMO: dict | None = None


# {
#   "責務": {"Refused": "決まりに反するため、何も書かずに断ることを表す例外"},
#   "フィールド": {}
# }
class Refused(Exception):
    pass


# {
#   "責務": {"_remembered": "要約の作成中だけ、ファイルの読みとgitの一覧を1回ずつにするための覚え書きを有効にする"},
#   "処理": ["覚え書きの辞書を作って有効にし、終わったら必ず無効に戻す"],
#   "引数": {},
#   "戻り値": ["なし(with文で使う)"],
#   "副作用": ["終わると覚え書きを捨てる"]
# }
@contextlib.contextmanager
def _remembered() -> Iterator[None]:
    global _MEMO
    _MEMO = {}
    try:
        yield
    finally:
        _MEMO = None


# {
#   "責務": {"_once": "覚え書きがあれば同じ鍵の結果を返し、無ければ作って覚える"},
#   "引数": {"key": "鍵", "make": "結果を作る関数"},
#   "戻り値": ["結果"]
# }
def _once(key: tuple, make: Callable[[], object]) -> object:
    if _MEMO is None:
        return make()
    if key not in _MEMO:
        _MEMO[key] = make()
    return _MEMO[key]


# {
#   "責務": {"_slug": "ファイル名に使える短い名前にする"},
#   "引数": {"text": "元の文字列"},
#   "戻り値": ["英数字・日本語・ハイフンだけの名前"]
# }
def _slug(text: str) -> str:
    return re.sub(r"[^\w\-]+", "-", text).strip("-")[:40] or "note"


# {
#   "責務": {"_parse": "「キー: 値」の行を辞書にする"},
#   "引数": {"text": "記録の本文"},
#   "戻り値": ["{キー: 値}"]
# }
def _parse(text: str) -> dict:
    out: dict = {}
    for line in text.splitlines():
        m = re.match(r"^([^:：\s]{1,12})[:：]\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


# {
#   "責務": {"_run": "gitを実行して標準出力をバイト列で返す。失敗は空。他の作業コピーの索引のロックは取らない"},
#   "引数": {"root": "実行する場所", "args": "gitの引数", "stdin": "標準入力"},
#   "戻り値": ["標準出力のバイト列"]
# }
def _run(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    try:
        done = subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.quotepath=false", *args],
            cwd=root,
            input=stdin,
            capture_output=True,
            timeout=20,
        )
    except OSError, subprocess.TimeoutExpired:
        return b""
    return done.stdout if done.returncode == 0 else b""


# {
#   "責務": {"_text": "gitの出力をUTF-8の文字列にし、改行をそろえる"},
#   "引数": {"raw": "バイト列"},
#   "戻り値": ["文字列"]
# }
def _text(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n")


# {
#   "責務": {"_git": "gitを実行して標準出力を文字列で返す。失敗は空文字"},
#   "引数": {"root": "実行する場所", "args": "gitの引数"},
#   "戻り値": ["標準出力"]
# }
def _git(root: Path, *args: str) -> str:
    return _text(_run(root, *args))


# {
#   "責務": {"_worktrees": "同じリポジトリの作業コピーを、枝の名前と一緒に返す"},
#   "処理": ["rootがリポジトリの直下でなければ、rootだけを返す(上の階層のリポジトリを読まない)"],
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["(場所, 枝の名前)の一覧"]
# }
def _worktrees(root: Path) -> list[tuple[Path, str]]:
    return _once(("worktrees", str(root)), lambda: _list_worktrees(root))


# {
#   "責務": {"_list_worktrees": "git worktree list を1回実行して作業コピーの一覧を作る"},
#   "処理": ["gitの出力を作業コピーごとに分け、フォルダが無いものは除く", "一覧が空なら、rootだけを返す"],
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["(場所, 枝の名前)の一覧"]
# }
def _list_worktrees(root: Path) -> list[tuple[Path, str]]:
    if not (root / ".git").exists():
        return [(root, "")]
    out = []
    for block in _git(root, "worktree", "list", "--porcelain").split("\n\n"):
        p = dict(x.split(" ", 1) for x in block.splitlines() if " " in x)
        if "worktree" in p and Path(p["worktree"]).is_dir():
            out.append((Path(p["worktree"]), p.get("branch", "").removeprefix("refs/heads/")))
    return out or [(root, "")]


# {
#   "責務": {"_published": "origin/mainにある、フォルダの直下の記録を読む"},
#   "処理": ["gitの起動は1回が遅いので、名前の一覧と、まとめた読み出しの2回で済ませる"],
#   "引数": {"root": "プロジェクト", "folder": "フォルダ"},
#   "戻り値": ["{ファイル名: 本文}"]
# }
def _published(root: Path, folder: Path) -> dict[str, str]:
    return _once(("published", str(root), folder.as_posix()), lambda: _read_published(root, folder))


# {
#   "責務": {"_read_published": "origin/mainにある、フォルダの直下の記録を、gitを2回だけ使って読む"},
#   "引数": {"root": "プロジェクト", "folder": "フォルダ"},
#   "戻り値": ["{ファイル名: 本文}"]
# }
def _read_published(root: Path, folder: Path) -> dict[str, str]:
    if not (root / ".git").exists():
        return {}
    listed = _git(root, "ls-tree", "--name-only", "origin/main", f"{folder.as_posix()}/")
    names = [n for n in listed.split("\n") if n.endswith(".md")]
    if not names:
        return {}
    asked = "".join(f"origin/main:{n}\n" for n in names).encode("utf-8")
    raw = _run(root, "cat-file", "--batch", stdin=asked)
    out, at = {}, 0
    # 返りは「識別子 種類 大きさ」の行、本文、改行の繰り返し(大きさはバイト数)
    for name in names:
        end = raw.find(b"\n", at)
        if end < 0:
            break
        head = raw[at:end].split()
        at = end + 1
        if head[-1:] == [b"missing"]:
            continue
        size = int(head[-1])
        out[Path(name).stem] = _text(raw[at : at + size])
        at += size + 1
    return out


# {
#   "責務": {"_stamp": "同じ名前の記録の新しさを比べる鍵。新しい日時が勝ち、同じなら作業中でない方が勝つ"},
#   "引数": {"d": "記録の辞書"},
#   "戻り値": ["(日時の文字列, 終わっているか)"]
# }
def _stamp(d: dict) -> tuple[str, bool]:
    state = d.get("状態", "")
    ended = re.search(r"\d{4}-\d{2}-\d{2}", state)
    when = d.get("更新") or (ended.group(0) if ended else "") or d.get("開始", d.get("日時", ""))
    return when, state not in ("作業中", "未対応")


# {
#   "責務": {"_read": "記録のファイルを読む。他の作業コピーの壊れた記録で全体が止まらないようにする"},
#   "引数": {"path": "ファイル"},
#   "戻り値": ["本文。読めなければ空、UTF-8でない部分は置き換える"]
# }
def _read(path: Path) -> str:
    return _once(("read", str(path)), lambda: _read_file(path))


# {
#   "責務": {"_read_file": "記録のファイルを実際に読む。読めなければ空"},
#   "引数": {"path": "ファイル"},
#   "戻り値": ["本文。読めなければ空、UTF-8でない部分は置き換える"]
# }
def _read_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# {
#   "責務": {"_unreadable": "UTF-8でないか、状態の行がない宣言のファイルを集める"},
#   "引数": {"trees": "(場所, 枝の名前)の一覧"},
#   "戻り値": ["「ファイル名 (作業コピー)」の一覧"]
# }
def _unreadable(trees: list[tuple[Path, str]]) -> list[str]:
    found = []
    for tree, _ in trees:
        for path in sorted((tree / CLAIMS).glob("*.md")):
            text = _read(path)
            if "\ufffd" in text or "状態" not in _parse(text):
                found.append(f"{path.name} ({tree.name})")
    return found


# {
#   "責務": {"_merged": "全部の作業コピーとorigin/mainの記録を、名前ごとに最新の1件へまとめる"},
#   "引数": {"root": "プロジェクト", "folder": "記録のフォルダ"},
#   "戻り値": ["{名前: 記録の辞書(公開: origin/mainが同じ状態と場所か)}"]
# }
def _merged(root: Path, folder: Path) -> dict[str, dict]:
    published = {k: _parse(v) for k, v in _published(root, folder).items()}
    found = list(published.items())
    trees = [tree for tree, _ in _worktrees(root)]
    # 作業コピーごとの読みは互いに独立なので並べて読む(ファイルの読みは待ちが大きい)。順は作業コピーの順のまま
    with ThreadPoolExecutor(max_workers=8) as pool:
        for part in pool.map(lambda tree: _folder_records(tree, folder), trees):
            found += part
    out: dict[str, dict] = {}
    for name, d in found:
        if name not in out or _stamp(d) > _stamp(out[name]):
            out[name] = d
    has_git = (root / ".git").exists()
    for name, d in out.items():
        shared = published.get(name, {})
        same = all(shared.get(k) == d.get(k) for k in ("状態", "場所"))
        out[name] = d | {"公開": same or not has_git}
    return dict(sorted(out.items()))


# {
#   "責務": {"_folder_records": "1つの作業コピーのフォルダの記録を、(名前, 辞書)の一覧で読む"},
#   "引数": {"tree": "作業コピーの場所", "folder": "記録のフォルダ"},
#   "戻り値": ["(名前, 記録の辞書)の一覧"]
# }
def _folder_records(tree: Path, folder: Path) -> list[tuple[str, dict]]:
    return [(f.stem, _parse(_read(f))) for f in (tree / folder).glob("*.md")]


# {
#   "責務": {"_roles": "担当の決まり(config/roles.toml)を読む"},
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["({担当: 持つ場所の一覧}, 誰でも足せる場所の一覧)"]
# }
def _roles(root: Path) -> tuple[dict[str, list[str]], list[str]]:
    path = root / ROLES
    if not path.exists():
        return {}, []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return {r["name"]: r["paths"] for r in data.get("role", [])}, data.get("shared", [])


# {
#   "責務": {"_within": "場所が、持つ場所の中にあるか。末尾が / か _ か . の持つ場所は前方一致、他は同じか下の階層"},
#   "引数": {"path": "調べる場所", "base": "持つ場所"},
#   "戻り値": ["真偽"]
# }
def _within(path: str, base: str) -> bool:
    if base.endswith(("/", "_", ".")):
        return path.startswith(base)
    return path == base or path.startswith(base + "/")


# {
#   "責務": {"_owners": "場所を持つ担当を返す。最も長く一致する持ち主と、その場所の下に持ち場がある担当"},
#   "引数": {"path": "場所", "roles": "{担当: 持つ場所}"},
#   "戻り値": ["担当の集合"]
# }
def _owners(path: str, roles: dict[str, list[str]]) -> set[str]:
    held = [(len(b), name) for name, bases in roles.items() for b in bases if _within(path, b)]
    found = {max(held)[1]} if held else set()
    below = path.rstrip("/") + "/"
    return found | {name for name, bases in roles.items() for b in bases if b.startswith(below)}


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
        d = _parse(_read(f))
        text = f"{d.get('日時', '')} [{d.get('領域', '')}] やった: {d.get('やった', '')} / 次: {d.get('次', '')}"
        if d.get("注意"):
            text += f" / 注意: {d['注意']}"
        if d.get("場所"):
            text += f" / 場所: {d['場所']}"
        out.append(text)
    return out


# {
#   "責務": {"active_claims": "宣言中(完了でなく、最後の更新から14日以内)の領域を返す"},
#   "処理": ["全部の作業コピーとorigin/mainの宣言をまとめて読むので、公開前の宣言も見える"],
#   "引数": {"root": "プロジェクト", "now": "時刻"},
#   "戻り値": ["{名前, 目的, 場所, 開始, 担当, 枝, 番号, 更新, 公開}の一覧"]
# }
def active_claims(root: Path, now: dt.datetime) -> list[dict]:
    out = []
    for d in _merged(root, CLAIMS).values():
        if d.get("状態") != "作業中":
            continue
        if _age(d, now) > STALE_DAYS:
            continue
        keys = ("名前", "目的", "場所", "開始", "担当", "枝", "番号", "更新")
        out.append({k: d.get(k, "") for k in keys} | {"公開": d["公開"]})
    return out


# {
#   "責務": {"_day": "宣言の最後の更新の日付"},
#   "引数": {"d": "宣言の辞書"},
#   "戻り値": ["日付。読めなければ None"]
# }
def _day(d: dict) -> dt.date | None:
    try:
        return dt.date.fromisoformat((d.get("更新") or d.get("開始", ""))[:10])
    except ValueError:
        return None


# {
#   "責務": {"_age": "宣言の最後の更新からの日数。日付が読めない宣言は、重なりに数え続けるため0日にする"},
#   "引数": {"d": "宣言の辞書", "now": "時刻"},
#   "戻り値": ["日数"]
# }
def _age(d: dict, now: dt.datetime) -> int:
    day = _day(d)
    return (now.date() - day).days if day else 0


# {
#   "責務": {"_overlap": "2つの場所の一覧が、同じか上下の関係の場所を含むか"},
#   "引数": {"a": "場所の一覧", "b": "場所の一覧"},
#   "戻り値": ["重なる場所の一覧"]
# }
def _overlap(a: list[str], b: list[str]) -> list[str]:
    def under(x: str, y: str) -> bool:
        return x == y or x.startswith(y.rstrip("/") + "/")

    return [f"{x}~{y}" for x in a for y in b if under(x, y) or under(y, x)]


# {
#   "責務": {"_reserve_report": "次の報告番号を、重ならないように確保する"},
#   "処理": ["origin/mainと全部の作業コピーの報告書、宣言に書かれた番号(番号の欄、名前、目的、場所)、確保済みの番号の最大の次を選ぶ", "gitの共通フォルダに番号のファイルを新規作成で作り、取られていれば次の番号にする"],
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["R38 の形の番号"],
#   "副作用": ["<gitの共通フォルダ>/report-numbers/ にファイルを作る"]
# }
def _reserve_report(root: Path) -> str:
    names = [f.name for tree, _ in _worktrees(root) for f in (tree / "docs/reports").glob("r*.md")]
    names += [Path(x).name for x in _published(root, Path("docs/reports"))]
    # 番号の欄がない宣言でも、名前・目的・場所に書いた番号は使用中に数える
    for d in _merged(root, CLAIMS).values():
        text = " ".join(d.get(k, "") for k in ("番号", "名前", "目的", "場所"))
        names += [
            f"r{n}" for n in re.findall(r"(?<![A-Za-z0-9])[Rr](\d{1,3})(?![A-Za-z0-9])", text)
        ]
    common = _git(root, "rev-parse", "--git-common-dir").strip() if (root / ".git").exists() else ""
    store = (root / common if common else root / ".git") / "report-numbers"
    store.mkdir(parents=True, exist_ok=True)
    names += [f.name.lower() for f in store.iterdir()]
    used = [int(m.group(1)) for n in names if (m := re.match(r"r(\d+)", n))]
    number = max(used, default=0) + 1
    while True:
        try:
            (store / f"R{number}").open("x").close()
            return f"R{number}"
        except FileExistsError:
            number += 1


# {
#   "責務": {"_write_claim": "宣言の辞書をファイルに書く"},
#   "引数": {"root": "プロジェクト", "d": "宣言の辞書"},
#   "戻り値": [],
#   "副作用": ["docs/workflow/claims/<名前>.md を書く"]
# }
def _write_claim(root: Path, d: dict) -> None:
    keys = ("名前", "担当", "目的", "場所", "番号", "枝", "合意", "開始", "更新", "状態")
    folder = root / CLAIMS
    folder.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{k}: {d[k]}\n" for k in keys if d.get(k))
    (folder / f"{_slug(d['名前'])}.md").write_text(text, encoding="utf-8", newline="\n")


# {
#   "責務": {"claim": "触る場所と担当を宣言する。決まりに反すれば、何も書かずに断る"},
#   "処理": ["担当の決まりがあれば、知っている担当を求める", "他の作業中の宣言との重なり、他の担当の持ち場、別の枝が作業中の同じ名前を調べ、合意の理由がなければ断る", "同じ名前の宣言は、開始日と番号を引き継いで書き直す"],
#   "引数": {"root": "プロジェクト", "name": "名前", "purpose": "目的", "files": "場所", "now": "時刻", "role": "担当", "agreed": "重なりを分担した理由", "report": "報告番号を確保するか", "branch": "作業の枝(省略時は今の枝)"},
#   "戻り値": ["合意の上で重なる点の行(重ならなければ空)"],
#   "副作用": ["docs/workflow/claims/<名前>.md を書く", "番号の確保のファイルを作る"],
#   "エラー": ["担当の欠け、合意のない重なりは Refused"]
# }
# {
#   "責務": {"_ahead": "origin/main にあって手元の枝に無い変更が触った場所を返す"},
#   "処理": ["HEAD..origin/main の変更のうち、場所に入るファイルだけを返す", "gitが無い・origin/mainが無い時は空"],
#   "引数": {"root": "プロジェクト", "files": "宣言する場所"},
#   "戻り値": ["ファイルの一覧"]
# }
def _ahead(root: Path, files: list[str]) -> list[str]:
    if not files or not (root / ".git").exists():
        return []
    out = _git(root, "log", "--format=", "--name-only", "HEAD..origin/main", "--", *files)
    return sorted({f for f in out.split("\n") if f})


# {
#   "責務": {"waiting": "宣言(名前と担当)が今受けるべき未対応の依頼を、1行ずつ返す"},
#   "引数": {"root": "プロジェクト", "name": "宣言の名前", "role": "担当", "now": "時刻"},
#   "戻り値": ["依頼の行の一覧"]
# }
def waiting(root: Path, name: str, role: str, now: dt.datetime) -> list[str]:
    claims = _merged(root, CLAIMS)
    rows = []
    for stem, req in sorted(_merged(root, REQUESTS).items()):
        if req.get("状態") != "未対応":
            continue
        to_role, to_claim, _ = route(req, claims, now)
        if to_claim == name or (not to_claim and to_role == role):
            rows.append(f"依頼 {stem} (差出 {req.get('差出', '')}): {req.get('依頼', '')}")
    return rows


def claim(
    root: Path,
    name: str,
    purpose: str,
    files: list[str],
    now: dt.datetime,
    role: str = "",
    agreed: str = "",
    report: bool = False,
    branch: str | None = None,
) -> list[str]:
    old = _merged(root, CLAIMS).get(_slug(name), {})
    old = old if old.get("状態") == "作業中" else {}
    role = role or old.get("担当", "")
    files = files or old.get("場所", "").split()
    roles, shared = _roles(root)
    if roles and role not in roles:
        raise Refused(
            f"担当を --role で指定してください: {'、'.join(roles)} (docs/workflow/roles.md)"
        )
    own = [f for f in files if f not in shared]
    warns = []
    for c in active_claims(root, now):
        hit = _overlap(own, [f for f in c["場所"].split() if f not in shared])
        if c["名前"] != name and hit:
            quiet = "(2日以上更新なし)" if _age(c, now) >= QUIET_DAYS else ""
            warns.append(f"重なり: {c['名前']}{quiet}({c['目的']}) と {', '.join(hit)}")
    for f in own:
        others = _owners(f, roles) - {role}
        if others:
            warns.append(f"持ち場: {f} は {'、'.join(sorted(others))} の持ち場です")
    ahead = _ahead(root, own)
    if ahead:
        warns.append(
            f"先の変更: origin/main に手元に無い変更があります: {', '.join(ahead)}"
            "(git merge origin/main で取り込み、同じ作業が済んでいないか確かめてください)"
        )
    if branch is None:
        branch = _git(root, "branch", "--show-current").strip() if (root / ".git").exists() else ""
    held = old.get("枝", "")
    if held and branch and held != branch:
        warns.append(f"同じ名前: {name} は枝 {held} が作業中です(別の名前にしてください)")
    if warns and not agreed:
        raise Refused(
            "\n".join(warns + ['分担を決めてから、--agreed "理由" を付けて宣言してください'])
        )
    number = old.get("番号", "") or (_reserve_report(root) if report else "")
    _write_claim(
        root,
        {
            "名前": name,
            "担当": role,
            "目的": purpose or old.get("目的", ""),
            "場所": " ".join(files),
            "番号": number,
            "枝": branch,
            "合意": agreed or old.get("合意", ""),
            "開始": old.get("開始", f"{now:%Y-%m-%d}"),
            "更新": f"{now:%Y-%m-%d %H:%M:%S}",
            "状態": "作業中",
        },
    )
    return warns


# {
#   "責務": {"release": "宣言を完了にする。引き継ぎ先があれば引き継ぎにして、記録を残す"},
#   "処理": ["この宣言宛ての未対応の依頼があれば、引き継ぎか理由が無い限り止める"],
#   "引数": {"root": "プロジェクト", "name": "名前", "now": "時刻", "to": "引き継ぎ先の宣言の名前", "agreed": "依頼を残して閉じる理由"},
#   "戻り値": [],
#   "副作用": ["claims/<名前>.md を書く", "引き継ぎは log/ にも書く"],
#   "エラー": ["宣言が無いか、未対応の依頼を黙って残すなら Refused"]
# }
def release(root: Path, name: str, now: dt.datetime, to: str = "", agreed: str = "") -> None:
    d = _merged(root, CLAIMS).get(_slug(name))
    if not d:
        raise Refused(f"宣言がありません: {name}")
    open_ = [
        stem
        for stem, req in sorted(_merged(root, REQUESTS).items())
        if req.get("状態") == "未対応" and _slug(req.get("宛先の宣言", "")) == _slug(name)
    ]
    if open_ and not (to or agreed):
        raise Refused(
            f"この宣言宛ての未対応の依頼があります: {'、'.join(open_)}。"
            "answer で閉じるか、--to で引き継ぐか、--agreed で理由を書いてください"
            "(理由つきで閉じると依頼は統合・設計へ回ります)"
        )
    state = f"引き継ぎ {to} {now:%Y-%m-%d}" if to else f"完了 {now:%Y-%m-%d}"
    _write_claim(root, d | {"状態": state, "更新": f"{now:%Y-%m-%d %H:%M:%S}"})
    if to:
        add(
            root,
            "引き継ぎ",
            f"宣言 {name} を {to} が引き継いだ",
            d.get("目的", ""),
            "",
            d.get("場所", "").split(),
            now,
        )


# {
#   "責務": {"request": "他の担当か、他のチャットの宣言への依頼を1件のファイルにする"},
#   "処理": ["宣言宛てなら、宣言が作業中かを確かめ、担当は宣言から取る", "差出の宣言があれば書き、回答がそのチャットへ戻るようにする"],
#   "引数": {"root": "プロジェクト", "to": "宛先の担当(宣言宛てなら空でよい)", "what": "頼むこと", "sender": "差出の担当", "now": "時刻", "to_claim": "宛先の宣言の名前", "from_claim": "差出の宣言の名前"},
#   "戻り値": ["書いたファイル"],
#   "副作用": ["docs/workflow/requests/ にファイルを作る"],
#   "エラー": ["知らない担当、作業中でない宛先の宣言は Refused"]
# }
def request(
    root: Path,
    to: str,
    what: str,
    sender: str,
    now: dt.datetime,
    to_claim: str = "",
    from_claim: str = "",
) -> Path:
    if to_claim:
        target = _merged(root, CLAIMS).get(_slug(to_claim), {})
        if target.get("状態") != "作業中":
            raise Refused(f"作業中の宣言がありません: {to_claim} (担当宛てにしてください)")
        # 宣言宛ての担当は、表示と届け先が食い違わないよう、いつも宣言の担当にする
        to = target.get("担当", "") or to
    roles, _ = _roles(root)
    if roles and to not in roles:
        raise Refused(f"宛先の担当がありません: {to} ({'、'.join(roles)})")
    folder = root / REQUESTS
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{now:%Y%m%d-%H%M%S}-{_slug(to)}"
    rows = [("日時", f"{now:%Y-%m-%d %H:%M}"), ("宛先", to), ("宛先の宣言", to_claim)]
    rows += [("差出", sender), ("差出の宣言", from_claim), ("依頼", what), ("状態", "未対応")]
    body = "".join(f"{k}: {v}\n" for k, v in rows if v)
    path, n = folder / f"{stem}.md", 1
    # 同じ秒の同じ宛先の依頼は、番号を足して残す
    while True:
        try:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(body)
            return path
        except FileExistsError:
            n += 1
            path = folder / f"{stem}-{n}.md"


# {
#   "責務": {"_live": "宣言が、今も誰かが進めている(作業中で、2日以上止まっていない)か"},
#   "引数": {"d": "宣言の辞書", "now": "時刻"},
#   "戻り値": ["真偽"]
# }
def _live(d: dict, now: dt.datetime) -> bool:
    return d.get("状態") == "作業中" and _age(d, now) < QUIET_DAYS


# {
#   "責務": {"route": "未対応の依頼を、今だれが受けるかを決める。受け手が止まっていれば統合・設計へ回す"},
#   "処理": [
#     "宛先の宣言があり、その宣言が動いていれば、その宣言のチャットが受ける",
#     "宛先の宣言が引き継がれていれば、引き継ぎ先の宣言で同じように決める",
#     "宛先の宣言が完了・引き継ぎ・2日以上更新なしなら、統合・設計へ回す",
#     "担当宛てで、その担当の動いている宣言がないまま24時間を過ぎたら、統合・設計へ回す"
#   ],
#   "引数": {"req": "依頼の辞書", "claims": "{名前: 宣言の辞書}(状態を問わない)", "now": "時刻"},
#   "戻り値": ["(受ける担当, 受ける宣言の名前か空, 回した理由か空)"]
# }
def route(req: dict, claims: dict, now: dt.datetime) -> tuple[str, str, str]:
    role, target = req.get("宛先", ""), req.get("宛先の宣言", "")
    if target:
        c = claims.get(_slug(target), {})
        # 引き継がれた宣言は、引き継ぎ先をたどる(輪にならないよう5段まで)
        for _ in range(5):
            moved = re.match(r"引き継ぎ (\S+)", c.get("状態", ""))
            if not moved or _slug(moved.group(1)) not in claims:
                break
            target, c = moved.group(1), claims[_slug(moved.group(1))]
        if _live(c, now):
            return c.get("担当", "") or role, target, ""
        state = (
            "2日以上更新なし" if c.get("状態") == "作業中" else (c.get("状態") or "見つからない")
        )
        return DESIGN_ROLE, "", f"宛先の宣言 {target} が{state}"
    if any(c.get("担当") == role and _live(c, now) for c in claims.values()):
        return role, "", ""
    try:
        made = dt.datetime.strptime(req.get("日時", ""), "%Y-%m-%d %H:%M").replace(tzinfo=dt.UTC)
    except ValueError:
        # 日時が読めない依頼は、受け手のないまま埋もれないよう古いものとして扱う
        made = now - dt.timedelta(hours=ROUTE_HOURS)
    if role != DESIGN_ROLE and now - made >= dt.timedelta(hours=ROUTE_HOURS):
        return DESIGN_ROLE, "", f"{role} の動いている宣言がない"
    return role, "", ""


# {
#   "責務": {"answer": "依頼を対応済みにする"},
#   "引数": {"root": "プロジェクト", "name": "依頼のファイル名(拡張子なし)", "did": "対応の内容", "now": "時刻"},
#   "戻り値": [],
#   "副作用": ["requests/<名前>.md を書く"],
#   "エラー": ["依頼が無いか対応済みなら Refused"]
# }
def answer(root: Path, name: str, did: str, now: dt.datetime) -> None:
    d = _merged(root, REQUESTS).get(name)
    if not d:
        raise Refused(f"依頼がありません: {name}")
    if d.get("状態") != "未対応":
        raise Refused(f"依頼は対応済みです({d.get('状態', '')}): {name}")
    d |= {"状態": f"完了 {now:%Y-%m-%d}", "更新": f"{now:%Y-%m-%d %H:%M:%S}", "対応": did}
    keys = ("日時", "宛先", "宛先の宣言", "差出", "差出の宣言", "依頼", "対応", "更新", "状態")
    folder = root / REQUESTS
    folder.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{k}: {d[k]}\n" for k in keys if d.get(k))
    (folder / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")


# {
#   "責務": {"_branch_state": "作業コピー1つが、origin/mainより進んでいるか未コミットがあるかを調べる"},
#   "引数": {"item": "(場所, 枝の名前)"},
#   "戻り値": ["(枝の名前, 行)。該当しなければ None"]
# }
def _branch_state(item: tuple[Path, str, str | None]) -> tuple[str, str] | None:
    tree, name, ahead = item
    if not name:
        return None
    if ahead is None:
        ahead = _git(tree, "rev-list", "--count", "origin/main..HEAD").strip()
    dirty = bool(_git(tree, "status", "--porcelain", "-uno").strip())
    if ahead in ("", "0") and not dirty:
        return None
    note = "、未コミットあり" if dirty else ""
    return name, f"{name}: main未反映{ahead}件{note} ({tree.name})"


# {
#   "責務": {"_branches": "作業コピーの枝のうち、origin/mainより進んでいるか未コミットがあるものを返す。時間上限を超えた分は数だけ返す"},
#   "処理": ["進んだ数は、全枝をgitを1回呼んでまとめて取る", "未コミットの有無は作業コピーごとに並べて調べ、_BRANCH_BUDGET_S秒で打ち切る", "打ち切った作業コピーは未確認として数え、変更なしとは扱わない。進んだ数が分かるものは未コミットを未確認と明記した行にする"],
#   "引数": {"root": "プロジェクト", "trees": "(場所, 枝の名前)の一覧"},
#   "戻り値": ["((枝の名前, 行)の一覧, 未確認の作業コピーの数)"]
# }
def _branches(root: Path, trees: list[tuple[Path, str]]) -> tuple[list[tuple[str, str]], int]:
    if not (root / ".git").exists():
        return [], 0
    counts = _ahead_counts(root)
    items = [(tree, name, counts.get(name)) for tree, name in trees if name]
    results = _scan_dirty(items, _BRANCH_BUDGET_S, _BRANCH_WORKERS)
    rows, unchecked = [], 0
    for index, (tree, name, ahead) in enumerate(items):
        if index not in results:
            unchecked += 1
            if ahead not in (None, "", "0"):
                rows.append(
                    (name, f"{name}: main未反映{ahead}件、未コミットは未確認 ({tree.name})")
                )
        elif results[index]:
            rows.append(results[index])
    return rows, unchecked


# {
#   "責務": {"_scan_dirty": "作業コピーごとの未コミット確認を、時間上限つきで並べて行う"},
#   "処理": ["作業コピーの数だけ見る役を並べて動かし、上限の時間になったら待つのをやめる", "上限の後は新しい確認を始めない。動いている確認は見捨て、結果に入れない", "見る役は裏の作業にし、終了をこれで止めないようにする(gitの起動が遅くても表示が上限で戻る)"],
#   "引数": {"items": "(場所, 枝の名前, 進んだ数)の一覧", "budget": "時間上限(秒)", "workers": "並列数"},
#   "戻り値": ["{項目の番号: 行。表示しないものはNone}。確認できた項目だけ入る"]
# }
def _scan_dirty(items: list[tuple[Path, str, str | None]], budget: float, workers: int) -> dict:
    results: dict[int, tuple[str, str] | None] = {}
    lock, stop = threading.Lock(), threading.Event()
    pending = iter(range(len(items)))

    def take() -> int | None:
        with lock:
            return next(pending, None)

    def run() -> None:
        while not stop.is_set():
            index = take()
            if index is None:
                return
            row = _branch_state(items[index])
            with lock:
                results[index] = row

    threads = [threading.Thread(target=run, daemon=True) for _ in range(max(1, workers))]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + budget
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    stop.set()
    with lock:
        return dict(results)


# {
#   "責務": {"_ahead_counts": "各枝がorigin/mainより何件進んでいるかを、gitを1回呼んでまとめて返す"},
#   "処理": ["for-each-refで全枝の(origin/mainより進んだ数)を1回で読む", "読めなかった枝は含めない(呼び元が枝ごとに数える)"],
#   "引数": {"root": "プロジェクト"},
#   "戻り値": ["{枝の名前: 進んだ数の文字列}"]
# }
def _ahead_counts(root: Path) -> dict[str, str]:
    out = _git(
        root,
        "for-each-ref",
        "--format=%(refname:short)%09%(ahead-behind:origin/main)",
        "refs/heads/",
    )
    counts = {}
    for line in out.splitlines():
        name, _, pair = line.partition("\t")
        if name and pair.split():
            counts[name] = pair.split()[0]
    return counts


# {
#   "責務": {"_claimed_branches": "宣言のある枝の名前を集める"},
#   "処理": ["宣言の枝の記載と、宣言と同じ名前の枝を数える", "origin/mainに載っていない最新の宣言を持つ作業コピーの枝も数える(枝の記載がない古い形のため)"],
#   "引数": {"claims": "宣言中の一覧", "trees": "(場所, 枝の名前)の一覧"},
#   "戻り値": ["枝の名前の集合"]
# }
def _claimed_branches(claims: list[dict], trees: list[tuple[Path, str]]) -> set[str]:
    found = {"main"} | {c["枝"] for c in claims} | {c["名前"] for c in claims}
    hidden = {c["名前"]: c for c in claims if not c["公開"]}
    for tree, branch in trees:
        for name, c in hidden.items():
            path = tree / CLAIMS / f"{name}.md"
            if not path.exists():
                continue
            d = _parse(_read(path))
            if all(d.get(k, "") == c[k] for k in ("場所", "更新")):
                found.add(branch)
    return found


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
#   "責務": {"_claim_line": "宣言1件の表示の行"},
#   "引数": {"c": "宣言", "now": "時刻"},
#   "戻り値": ["行"]
# }
def _claim_line(c: dict, now: dt.datetime) -> str:
    notes = [x for x in (c["番号"], "" if c["公開"] else "未公開") if x]
    if _day(c) is None:
        notes.append("日付が読めない")
    elif _age(c, now) >= QUIET_DAYS:
        notes.append("2日以上更新なし")
    tail = f" [{'、'.join(notes)}]" if notes else ""
    role = c["担当"] or "担当の記載なし"
    return f"{c['名前']} <{role}> {c['開始']} {c['目的']} 場所: {c['場所']}{tail}"


# {
#   "責務": {"brief_section": "knowledge.py brief に出す、宣言中の領域・依頼・直近の記録・未反映の枝"},
#   "処理": ["要約の1回の中で同じファイルとgitの一覧を何度も読まないよう、覚え書きを有効にして作る"],
#   "引数": {"root": "プロジェクト", "now": "時刻"},
#   "戻り値": ["行の一覧"]
# }
def brief_section(root: Path, now: dt.datetime) -> list[str]:
    with _remembered():
        return _brief_lines(root, now)


# {
#   "責務": {"_brief_lines": "brief_section の本体。宣言中の領域・依頼・直近の記録・未反映の枝の行を作る"},
#   "引数": {"root": "プロジェクト", "now": "時刻"},
#   "戻り値": ["行の一覧"]
# }
def _brief_lines(root: Path, now: dt.datetime) -> list[str]:
    lines = [
        "",
        "[他の実装者との共有] docs/workflow/worklog.md、担当は docs/workflow/roles.md (python scripts/worklog.py add/claim)",
    ]
    claims = active_claims(root, now)
    lines += [f"  宣言中: {_claim_line(c, now)}" for c in claims] or ["  宣言中: なし"]
    every = _merged(root, CLAIMS)
    for name, d in _merged(root, REQUESTS).items():
        if d.get("状態") == "未対応":
            role, _, why = route(d, every, now)
            to = d.get("宛先の宣言") or d.get("宛先", "")
            moved = f" → 回送 {role}({why})" if why else ""
            lines.append(
                f"  依頼 {to}{moved}: {d.get('依頼', '')} (差出 {d.get('差出', '')}、{name})"
            )
    trees = _worktrees(root)
    lines += [f"  読めない宣言: {x} (持ち主が直す)" for x in _unreadable(trees)]
    log = recent(root, 8)
    lines += ["  直近の記録:"] + [f"    {x}" for x in log] if log else ["  直近の記録: なし"]
    branches, unchecked = _branches(root, trees)
    lines += [f"  未反映: {x}" for _, x in branches]
    if unchecked:
        lines.append(
            f"  未確認 {unchecked}件: 時間上限{_BRANCH_BUDGET_S:.0f}秒内に未コミットを調べられなかった作業コピー(変更なしとは扱わない)"
        )
    claimed = _claimed_branches(claims, trees)
    lines += [
        f"  宣言のない枝: {name} (持ち主が claim するか、片づける)"
        for name, _ in branches
        if name not in claimed
    ]
    lines += [f"  警告: {x}" for x in _main_warning(root)]
    return lines


# {
#   "責務": {"main": "作業記録・宣言・依頼の指定を受け取り、指定の処理を実行する"},
#   "処理": ["指定を読み、処理ごとに必須の指定が欠けていれば使い方を表示して終える", "処理を実行して結果を表示する"],
#   "引数": [],
#   "戻り値": [],
#   "エラー": ["必須の指定の欠けは終了コード2", "決まりに反する指定は理由を表示して終了コード1"]
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd", choices=["recent", "add", "claim", "release", "claims", "request", "answer"]
    )
    ap.add_argument("--area", default="")
    ap.add_argument("--did")
    ap.add_argument("--next", dest="nxt", default="")
    ap.add_argument("--warn", default="")
    ap.add_argument("--name")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--role", default="")
    ap.add_argument("--agreed", default="")
    ap.add_argument("--report", action="store_true", help="報告番号(R)を確保する")
    ap.add_argument("--to", default="", help="releaseの引き継ぎ先")
    ap.add_argument("--for", dest="for_claim", default="", help="requestの宛先の宣言")
    ap.add_argument("--from-claim", default="", help="requestの差出の宣言(省略時は今の枝の宣言)")
    a = ap.parse_args()
    # 欠けた指定は、途中の例外でなく使い方の表示で止める
    required = {
        "add": ("area", "did"),
        "claim": ("name",),
        "release": ("name",),
        "request": ("purpose",),
        "answer": ("name", "did"),
    }
    missing = [f"--{k}" for k in required.get(a.cmd, ()) if not getattr(a, k)]
    if missing:
        ap.error(f"{a.cmd} には {' '.join(missing)} が要ります")
    now = dt.datetime.now(dt.UTC)
    if a.cmd in ("claim", "release", "request", "answer") and (ROOT / ".git").exists():
        # 他のチャットの宣言・依頼・回答を、古い origin/main で判断しないよう先に取る
        _run(ROOT, "fetch", "-q", "origin", "main")
    try:
        if a.cmd == "recent":
            print("\n".join(recent(ROOT, 15)) or "記録なし")
        elif a.cmd == "add":
            print(add(ROOT, a.area, a.did, a.nxt, a.warn, a.files, now))
        elif a.cmd == "claim":
            warns = claim(ROOT, a.name, a.purpose, a.files, now, a.role, a.agreed, a.report)
            print(
                "\n".join(
                    warns
                    + [
                        "宣言しました。最初の編集の前に、宣言だけをコミットして origin/main へ反映してください"
                    ]
                )
            )
            if a.report:
                print(f"報告番号: {_merged(ROOT, CLAIMS)[_slug(a.name)]['番号']}")
            role = _merged(ROOT, CLAIMS)[_slug(a.name)].get("担当", "")
            # フックの無い古いセッションでも、宣言した時に待っている依頼が見えるようにする
            for row in waiting(ROOT, a.name, role, now):
                print(row)
        elif a.cmd == "release":
            release(ROOT, a.name, now, a.to, a.agreed)
        elif a.cmd == "request":
            if not (a.role or a.for_claim):
                ap.error("request には --role か --for が要ります")
            branch = _git(ROOT, "branch", "--show-current").strip()
            mine = [c["名前"] for c in active_claims(ROOT, now) if branch and c["枝"] == branch]
            sender = a.from_claim or (mine[0] if mine else "")
            print(request(ROOT, a.role, a.purpose, a.area, now, a.for_claim, sender))
        elif a.cmd == "answer":
            answer(ROOT, a.name, a.did, now)
        else:
            rows = [_claim_line(c, now) for c in active_claims(ROOT, now)]
            print("\n".join(rows) or "なし")
    except Refused as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
