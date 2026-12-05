"""チャット間の連携の受け箱。UserPromptSubmit のフックとして、作業中のチャットへ新しい依頼・回答・重なりを届ける。

設計: docs/workflow/roles.md の「チャット間の届け方」。
- 自分の宣言は、今の作業コピーの枝と、宣言の「枝」が同じものです。
- origin/main が前回から動いていなければ、git を1回も起動せずに終わります(ファイルを2つ読むだけ)。
- 取り込みが古ければ、git fetch を切り離して起動し、待ちません。結果は次の入力で届きます。
- 同じ知らせは1回だけ出します。出した印は git の共通フォルダ(追跡されない)に枝ごとに置きます。
- 失敗しても入力を止めません(何も出さずに終了コード0)。
"""

import datetime as dt
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_LINES = 6
MAX_CHARS = 220
# origin/main が動かなくても、時間で決まる回送(24時間・2日)を届けるため、この秒数ごとに読み直す
RECHECK_SECONDS = 3600


# {
#   "責務": {"_worklog": "同じフォルダの worklog.py を読み込む(宣言と依頼の読み方と回送の決まりを共有する)"},
#   "引数": [],
#   "戻り値": ["worklog のモジュール"]
# }
def _worklog():
    spec = importlib.util.spec_from_file_location("worklog", HERE / "worklog.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {
#   "責務": {"locate": "git を起動せずに、作業コピーの直下・今の枝・共通フォルダを見つける"},
#   "処理": ["上の階層へ .git を探す", ".git がファイル(別の作業コピー)なら gitdir と commondir をたどる", "HEAD から枝の名前を読む"],
#   "引数": {"start": "探し始める場所"},
#   "戻り値": ["(枝の名前, 共通フォルダ)。リポジトリでなければ (\"\", None)"]
# }
def locate(start: Path) -> tuple[str, Path | None]:
    for top in [start, *start.parents]:
        dot = top / ".git"
        if dot.is_dir():
            gitdir = common = dot
            break
        if dot.is_file():
            m = re.match(r"gitdir:\s*(.+)", dot.read_text(encoding="utf-8").strip())
            if not m:
                return "", None
            gitdir = (top / m.group(1).strip()).resolve()
            pointer = gitdir / "commondir"
            common = (
                (gitdir / pointer.read_text(encoding="utf-8").strip()).resolve()
                if pointer.exists()
                else gitdir
            )
            break
    else:
        return "", None
    head = (
        (gitdir / "HEAD").read_text(encoding="utf-8").strip() if (gitdir / "HEAD").exists() else ""
    )
    return head.removeprefix("ref: refs/heads/") if head.startswith("ref: ") else "", common


# {
#   "責務": {"origin_sha": "origin/main の識別子を、参照のファイルから読む"},
#   "引数": {"common": "git の共通フォルダ"},
#   "戻り値": ["識別子。読めなければ空"]
# }
def origin_sha(common: Path) -> str:
    loose = common / "refs/remotes/origin/main"
    if loose.exists():
        return loose.read_text(encoding="utf-8").strip()
    packed = common / "packed-refs"
    if packed.exists():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line.endswith(" refs/remotes/origin/main"):
                return line.split()[0]
    return ""


# {
#   "責務": {"_seen_path": "枝ごとの、出した知らせの印のファイル"},
#   "引数": {"common": "git の共通フォルダ", "branch": "枝"},
#   "戻り値": ["ファイルの場所"]
# }
def _seen_path(common: Path, branch: str) -> Path:
    return common / "coord-inbox" / f"{re.sub(r'[^\w\-]+', '-', branch or 'detached')}.json"


# {
#   "責務": {"load_seen": "出した知らせの印を読む"},
#   "引数": {"common": "git の共通フォルダ", "branch": "枝"},
#   "戻り値": ["{sha, keys, fetch}。無ければ空の形"]
# }
def load_seen(common: Path, branch: str) -> dict:
    try:
        return json.loads(_seen_path(common, branch).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {"sha": "", "keys": [], "fetch": 0}


# {
#   "責務": {"save_seen": "出した知らせの印を書く"},
#   "引数": {"common": "git の共通フォルダ", "branch": "枝", "state": "{sha, keys, fetch}"},
#   "戻り値": [],
#   "副作用": ["<共通フォルダ>/coord-inbox/<枝>.json を書く"]
# }
def save_seen(common: Path, branch: str, state: dict) -> None:
    path = _seen_path(common, branch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


# {
#   "責務": {"_spawn_fetch": "git fetch を切り離して起動し、待たない"},
#   "引数": {"root": "作業コピーの直下"},
#   "戻り値": [],
#   "副作用": ["origin の取り込みを始める"]
# }
def _spawn_fetch(root: Path) -> None:
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    subprocess.Popen(
        ["git", "-C", str(root), "fetch", "-q", "origin"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        start_new_session=os.name != "nt",
    )


# {
#   "責務": {"_cut": "1行を上限の長さに切る"},
#   "引数": {"text": "行"},
#   "戻り値": ["切った行"]
# }
def _cut(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 1] + "…"


# {
#   "責務": {"inbox": "この枝のチャットに届ける知らせを決める(純粋な計算)"},
#   "処理": [
#     "自分の宣言(作業中で、枝が同じ)と担当を集める。無ければ何も届けない",
#     "未対応の依頼は、回送の決まり(worklog.route)で受け手を決め、自分の宣言か担当宛てのものを届ける",
#     "自分の宣言が出した依頼に回答が付いたら届ける",
#     "別の枝の作業中の宣言が、自分の場所と重なれば届ける",
#     "印のある知らせは出さない"
#   ],
#   "引数": {"reqs": "{名前: 依頼}", "claims": "{名前: 宣言}(状態を問わない)", "branch": "今の枝", "seen": "出した印の集合", "now": "時刻", "shared": "重なりに数えない共有の表"},
#   "戻り値": ["(届ける行の一覧, 今回までの印の集合)"]
# }
def inbox(
    reqs: dict, claims: dict, branch: str, seen: set, now: dt.datetime, shared=()
) -> tuple[list[str], set]:
    w = _worklog()
    mine = {
        n: c
        for n, c in claims.items()
        if branch
        and c.get("枝") == branch
        and c.get("状態") == "作業中"
        and w._age(c, now) <= w.STALE_DAYS
    }
    if not mine:
        return [], set(seen)
    roles = {c.get("担当", "") for c in mine.values()}
    found: list[tuple[str, str]] = []
    for name, d in reqs.items():
        if d.get("状態") == "未対応":
            role, target, why = w.route(d, claims, now)
            if (target and w._slug(target) in mine) or (not target and role in roles):
                moved = f" 回送: {why}" if why else ""
                to = d.get("宛先の宣言") or d.get("宛先", "")
                found.append(
                    (
                        f"req:{name}:open",
                        f"[依頼] {d.get('差出', '')}→{to}{moved}: {d.get('依頼', '')}"
                        f' (応える: worklog.py answer --name {name} --did "...")',
                    )
                )
        elif w._slug(d.get("差出の宣言", "") or "-") in mine or (
            not d.get("差出の宣言") and d.get("差出") in roles
        ):
            found.append((f"req:{name}:done", f"[回答] {name}: {d.get('対応', '')}"))
    files = [f for c in mine.values() for f in c.get("場所", "").split() if f not in shared]
    for name, c in claims.items():
        if name in mine or c.get("状態") != "作業中" or w._age(c, now) > w.STALE_DAYS:
            continue
        hit = w._overlap(files, [f for f in c.get("場所", "").split() if f not in shared])
        if hit:
            found.append(
                (
                    f"claim:{name}:{c.get('開始', '')}",
                    f"[重なり] 宣言 {name}<{c.get('担当', '')}>(枝 {c.get('枝', '')}) が"
                    f" {', '.join(hit[:2])} を触ります: {c.get('目的', '')}",
                )
            )
    new = [(k, t) for k, t in found if k not in seen]
    lines = [_cut(t) for _, t in new[:MAX_LINES]]
    if len(new) > MAX_LINES:
        lines.append(f"他 {len(new) - MAX_LINES} 件は knowledge.py brief で読めます")
    return lines, set(seen) | {k for k, _ in new}


# {
#   "責務": {"_read_state": "origin/main と自分の作業コピーの宣言と依頼を読む"},
#   "処理": ["origin/main は git の2回の起動でまとめて読む", "自分の作業コピーの未公開の記録はファイルから読み、新しい方を使う"],
#   "引数": {"w": "worklog のモジュール", "root": "作業コピーの直下"},
#   "戻り値": ["(依頼, 宣言)"]
# }
def _read_state(w, root: Path) -> tuple[dict, dict]:
    out = []
    for folder in (w.REQUESTS, w.CLAIMS):
        merged = {k: w._parse(v) for k, v in w._published(root, folder).items()}
        for f in (root / folder).glob("*.md"):
            d = w._parse(w._read(f))
            if f.stem not in merged or w._stamp(d) > w._stamp(merged[f.stem]):
                merged[f.stem] = d
        out.append(merged)
    return out[0], out[1]


# {
#   "責務": {"run": "受け箱の1回分。届ける行を返し、印を更新する"},
#   "処理": [
#     "リポジトリでなければ何もしない",
#     "取り込みが古く、最近起動していなければ、取り込みを切り離して起動する",
#     "origin/main が前回と同じなら、git を起動せずに終わる",
#     "動いていれば読み、新しい知らせを決めて印を書く"
#   ],
#   "引数": {"start": "チャットの作業場所", "now": "時刻", "fetch_minutes": "取り込みの間隔(分)", "spawn": "取り込みの起動(テストで差し替える)"},
#   "戻り値": ["届ける行の一覧"],
#   "副作用": ["印のファイルを書く", "git fetch を起動することがある"]
# }
def run(start: Path, now: dt.datetime, fetch_minutes: int = 10, spawn=None) -> list[str]:
    branch, common = locate(start)
    if common is None:
        return []
    root = next(p for p in [start, *start.parents] if (p / ".git").exists())
    state = load_seen(common, branch)
    fetched = common / "FETCH_HEAD"
    age = time.time() - (fetched.stat().st_mtime if fetched.exists() else 0)
    if age > fetch_minutes * 60 and time.time() - state.get("fetch", 0) > fetch_minutes * 60:
        (spawn or _spawn_fetch)(root)
        state["fetch"] = time.time()
        save_seen(common, branch, state)
    sha = origin_sha(common)
    fresh = time.time() - state.get("checked", 0) < RECHECK_SECONDS
    if not sha or (sha == state.get("sha") and fresh):
        return []
    w = _worklog()
    reqs, claims = _read_state(w, root)
    _, shared = w._roles(root)
    lines, keys = inbox(reqs, claims, branch, set(state.get("keys", [])), now, shared)
    save_seen(common, branch, state | {"sha": sha, "keys": sorted(keys), "checked": time.time()})
    return lines


# {
#   "責務": {"main": "フックの入力を読み、届ける行があれば追加の文脈として出す"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"stdout": "追加文脈のJSON(ASCIIの表記)"}
# }
def main() -> None:
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace") or "{}")
        lines = run(Path(data.get("cwd") or os.getcwd()), dt.datetime.now(dt.UTC))
    except Exception:  # noqa: BLE001  フックの失敗で入力を止めない
        return
    if lines:
        text = "[他のチャットからの連携] docs/workflow/roles.md\n" + "\n".join(lines)
        out = {
            "hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}
        }
        print(json.dumps(out))


if __name__ == "__main__":
    main()
