"""エンジニアリング分析で毎回見る状態を、既にある検査を順に呼んでまとめる。

実行: `.venv/Scripts/python.exe scripts/ops/engineering_review.py --root <data/ のあるリポジトリ>`。
検査そのものはここで作り直しません。全テスト(scripts/check.ps1)は時間がかかるため別に実行します。
結果は <root>/results/ops/engineering_review.json に残し、前回との違いを出します。
終了コード: 全部の項目が良ければ0、1つでも悪ければ1。
手順: docs/workflow/engineering-review.md
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

OUT = Path("results/ops/engineering_review.json")
STATUS = Path("results/ops/daily_status.json")
MAX_AGE_H = 36  # 毎日の確認が1回抜けたら気づける長さ

# 値は、この道具を動かしている Python に渡す引数です(読み取りだけの検査に限ります)。
CHECKS = {
    "整形": ("-m", "ruff", "format", "--check", "."),
    "静的検査": ("-m", "ruff", "check", "."),
    "研究の決まり": ("scripts/ops/check_research_rules.py",),
    "コード対応表": ("scripts/ops/check_code_doc_map.py",),
    "記録の稼働": ("scripts/ops/check_recorders.py",),
    "記録の控え": ("scripts/ops/backup_stores.py", "--check"),
}


# {
#   "責務": {"run_check": "検査を1つ実行して、終了コードと末尾の行を返す"},
#   "処理": ["root を作業フォルダにして実行する", "出力の末尾3行を残す"],
#   "引数": {"root": "調べるリポジトリ", "argv": "実行する命令", "timeout": "打ち切るまでの秒"},
#   "戻り値": {"result": "ok・exit(実行できなければNone)・detail"}
# }
def run_check(root: Path, argv: tuple, timeout: int = 600) -> dict:
    try:
        done = subprocess.run(
            argv,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "exit": None, "detail": [type(error).__name__]}
    lines = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
    return {"ok": done.returncode == 0, "exit": done.returncode, "detail": lines[-3:]}


# {
#   "責務": {"daily_status": "毎日の確認の最後の結果が新しく、警告がないかを調べる"},
#   "引数": {"root": "調べるリポジトリ", "now": "今の時刻"},
#   "戻り値": {"result": "ok・exit(常にNone)・detail(実行の時刻と警告)"}
# }
def daily_status(root: Path, now: dt.datetime) -> dict:
    try:
        body = json.loads((root / STATUS).read_text(encoding="utf-8"))
        ran_at = dt.datetime.fromisoformat(body["ran_at"])
        alerts = list(body["alerts"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"ok": False, "exit": None, "detail": [f"読めません: {type(error).__name__}"]}
    # 未来の時刻は時計か書き込みの誤りなので、新しい記録とは数えません(数分のずれは許します)。
    age = now - ran_at
    wrong = not dt.timedelta(minutes=-5) <= age <= dt.timedelta(hours=MAX_AGE_H)
    detail = [f"実行 {body['ran_at']}", *alerts]
    return {"ok": not wrong and not alerts, "exit": None, "detail": detail}


# {
#   "責務": {"changes": "前回から良し悪しが変わった項目を返す"},
#   "引数": {"before": "前回の項目", "after": "今回の項目"},
#   "戻り値": {"diff": "悪化(新しく現れた失敗を含む)と改善の名前"}
# }
def changes(before: dict, after: dict) -> dict:
    worse = [k for k, v in after.items() if not v["ok"] and before.get(k, {"ok": True})["ok"]]
    better = [k for k, v in after.items() if v["ok"] and not before.get(k, {"ok": True})["ok"]]
    return {"悪化": worse, "改善": better}


# {
#   "責務": {"main": "全部の項目を調べて、表示と保存をする"},
#   "処理": ["gitの状態を控える", "検査を順に実行する", "前回と比べる", "JSONへ保存する"],
#   "引数": {"argv": "コマンドの引数"},
#   "戻り値": {"code": "全部良ければ0、悪い項目があれば1"},
#   "副作用": ["<root>/results/ops/engineering_review.json を書き換える"]
# }
def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="エンジニアリング分析の状態をまとめます")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    root = args.root.resolve()
    now = dt.datetime.now(dt.UTC)

    # 作業中の変更があると、整形などの結果はコミット済みの状態と違います。読み手が分かるように残します。
    git = {
        "head": run_check(root, ("git", "log", "-1", "--format=%h %s")),
        "ahead_behind": run_check(
            root, ("git", "rev-list", "--left-right", "--count", "HEAD...origin/main")
        ),
        "uncommitted": run_check(root, ("git", "status", "--porcelain", "-uno")),
    }
    items = {name: run_check(root, (sys.executable, *cmd)) for name, cmd in CHECKS.items()}
    items["毎日の確認"] = daily_status(root, now)

    out = root / OUT
    try:
        saved = json.loads(out.read_text(encoding="utf-8"))["items"]
        before = {k: v for k, v in saved.items() if isinstance(v, dict) and "ok" in v}
    except OSError, ValueError, KeyError, TypeError, AttributeError:
        before = {}  # 壊れた前回の結果は、初回と同じに扱います
    diff = changes(before, items)
    body = {
        "measured_at": now.isoformat(timespec="seconds"),
        "git": {k: v["detail"] for k, v in git.items()},
        "items": items,
        "changes": diff,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for name, item in items.items():
        print(f"{'良' if item['ok'] else '否'} {name} {' / '.join(item['detail'])}"[:300])
    print(f"git {' / '.join(git['head']['detail'])}")
    print(f"HEADとorigin/mainのずれ {' '.join(git['ahead_behind']['detail'])}")
    print(f"前回からの悪化 {diff['悪化']} 改善 {diff['改善']}")
    return int(not all(item["ok"] for item in items.values()))


if __name__ == "__main__":
    raise SystemExit(main())
