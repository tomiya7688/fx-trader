"""記録の保存先を、別の物理ディスクへ写し、写しを確かめる。

実行: data/ のあるリポジトリの直下で `.venv/Scripts/python.exe scripts/ops/backup_stores.py`。
写し先は --dest、環境変数 FX_TRADER_BACKUP_DIR、追跡しない data/backup_dest.txt の順に読みます。
保存先ごとに新しい2世代を残します。消すのは、この道具の名前の型の古い写しだけです。
--check は最後の控えの結果と古さだけを調べます(毎日の確認が使います)。
定期実行の登録は scripts/register-backup.ps1。
設計: docs/features/data-collection.md
"""

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from collections.abc import Callable
from pathlib import Path

from fx_trader.ledger.backup import copy_database

ENV = "FX_TRADER_BACKUP_DIR"
DEST_FILE = "backup_dest.txt"
KEEP = 2
REPORT = "last_backup.json"
MAX_AGE_H = 36  # 毎日の控えが1回抜けたら気づける長さ
STALE_WORK_S = 12 * 3600  # これより古い作業用のファイルは、強制終了で残ったものとみなす


# {
#   "責務": {"destination": "写し先を決める"},
#   "引数": {"arg": "引数の指定", "env": "環境変数", "data": "保存先のフォルダ"},
#   "戻り値": ["写し先。どこにも指定がなければNone"]
# }
def destination(arg: str | None, env: dict, data: Path) -> Path | None:
    if value := arg or env.get(ENV):
        return Path(value)
    try:
        value = (data / DEST_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return Path(value) if value else None


# {
#   "責務": {"physical_disk": "ファイルの置かれた物理ディスクの番号を調べる(Windows)"},
#   "処理": ["接続先を解決し、ドライブの装置番号を読み取りの権限なしで問い合わせる"],
#   "引数": {"path": "ファイルかフォルダ"},
#   "戻り値": ["番号。Windows以外や、調べられない場合はNone"]
# }
def physical_disk(path: Path) -> int | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    drive = Path(path).resolve().drive
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    handle = kernel.CreateFileW(f"\\\\.\\{drive}", 0, 3, None, 3, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        return None
    try:
        out = (wintypes.DWORD * 3)()  # 装置の種類、装置番号、区画番号
        size = wintypes.DWORD()
        ok = kernel.DeviceIoControl(
            wintypes.HANDLE(handle),
            0x2D1080,  # IOCTL_STORAGE_GET_DEVICE_NUMBER
            None,
            0,
            ctypes.byref(out),
            ctypes.sizeof(out),
            ctypes.byref(size),
            None,
        )
        return int(out[1]) if ok else None
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


# {
#   "責務": {"latest_rows": "表ごとの最後の行番号を読む(写しの新しさの比較に使う)"},
#   "引数": {"path": "保存先"},
#   "戻り値": ["{表の名前: 最後の行番号}。行番号を持たない表は含めない"]
# }
def latest_rows(path: Path) -> dict[str, int]:
    c = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        out = {}
        names = c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        for (name,) in names:
            quoted = name.replace('"', '""')
            try:
                out[name] = c.execute(f'SELECT MAX(rowid) FROM "{quoted}"').fetchone()[0] or 0
            except sqlite3.OperationalError as e:
                if "rowid" not in str(e):
                    raise
                # WITHOUT ROWID の表(価格の quotes など)は比べない。quick_checkは行う
        return out
    finally:
        c.close()


# {
#   "責務": {"verify": "写しが壊れておらず、写す前の元の行を含むことを確かめる"},
#   "引数": {"copy": "写し", "marks": "写す前の元の、表ごとの最後の行番号"},
#   "戻り値": [],
#   "エラー": {"ValueError": "quick_checkの失敗、表の欠け、行の不足"}
# }
def verify(copy: Path, marks: dict[str, int]) -> None:
    c = sqlite3.connect(copy)
    try:
        found = [r[0] for r in c.execute("PRAGMA quick_check").fetchall()]
    finally:
        c.close()
    if found != ["ok"]:
        raise ValueError(f"quick_check: {found[:3]}")
    have = latest_rows(copy)
    short = [t for t, v in marks.items() if have.get(t, -1) < v]
    if short:
        raise ValueError(f"写しの行が元より少ない表: {', '.join(short)}")


# {
#   "責務": {"stores": "控えを取る保存先を一覧にする"},
#   "引数": {"data": "保存先のフォルダ"},
#   "戻り値": ["直下のSQLiteのファイル。壊れたものとして残した保存先(名前にcorrupt)は除く"]
# }
def stores(data: Path) -> list[Path]:
    found = [p for ext in ("*.sqlite3", "*.sqlite") for p in data.glob(ext)]
    return sorted(p for p in found if "corrupt" not in p.name and p.is_file())


# {
#   "責務": {"prune": "この道具が作った古い世代の写しを消す"},
#   "引数": {"dest": "写し先", "source": "元の保存先", "keep": "残す世代の数"},
#   "戻り値": ["消したファイルの名前"],
#   "副作用": {"ファイル": "名前が「元の名前-8桁の日付」の型の写しだけを消す"}
# }
def prune(dest: Path, source: Path, keep: int = KEEP) -> list[str]:
    pattern = re.compile(re.escape(source.stem) + r"-\d{8}" + re.escape(source.suffix))
    old = sorted(p for p in dest.iterdir() if pattern.fullmatch(p.name))[:-keep]
    for p in old:
        p.unlink()
    return [p.name for p in old]


# {
#   "責務": {"prune_work": "強制終了で残った、この道具の古い作業用のファイルを消す"},
#   "引数": {"dest": "写し先", "source": "元の保存先", "now": "現在の時刻(秒)"},
#   "戻り値": ["消したファイルの名前"],
#   "副作用": {"ファイル": "この道具の作業用の名前の型で、12時間より古いものだけを消す"}
# }
def prune_work(dest: Path, source: Path, now: float) -> list[str]:
    name = re.escape(source.stem) + r"-\d{8}" + re.escape(source.suffix)
    pattern = re.compile(name + r"\.\d+\.tmp(-wal|-shm)?")
    old = [
        p
        for p in dest.iterdir()
        if pattern.fullmatch(p.name) and now - p.stat().st_mtime > STALE_WORK_S
    ]
    for p in old:
        p.unlink()
    return sorted(p.name for p in old)


# {
#   "責務": {"run": "全ての保存先を写し、確かめ、古い世代を消す"},
#   "処理": [
#     "写し先が元と同じ物理ディスクなら何もしない",
#     "保存先ごとに空きを確かめ、写して検査し、成功した保存先だけ古い世代を消す"
#   ],
#   "引数": {
#     "data": "保存先のフォルダ", "dest": "写し先", "day": "写しの名前の日付",
#     "disk": "物理ディスクの番号を調べる関数"
#   },
#   "戻り値": ["結果の辞書。okは全ての保存先が成功した場合だけ真"],
#   "副作用": {"ファイル": "写し先へ書く。元は変えない"}
# }
def run(
    data: Path, dest: Path, day: str, disk: Callable[[Path], int | None] = physical_disk
) -> dict:
    sources = stores(data)
    if not sources:
        return {"ok": False, "error": f"保存先がありません: {data}", "stores": {}}
    dest.mkdir(parents=True, exist_ok=True)
    disks = {"data": disk(sources[0]), "dest": disk(dest)}
    if disks["data"] is not None and disks["data"] == disks["dest"]:
        return {"ok": False, "error": f"写し先が同じ物理ディスクです: {disks}", "stores": {}}
    result: dict = {"ok": True, "disks": disks, "stores": {}}
    for source in sources:
        start = time.monotonic()
        item: dict = {"bytes": source.stat().st_size}
        wal = Path(f"{source}-wal")
        item["wal_before"] = wal.stat().st_size if wal.exists() else 0
        try:
            item["removed_work"] = prune_work(dest, source, time.time())
            free = shutil.disk_usage(dest).free
            if free < item["bytes"] * 1.1:
                raise OSError(f"空きが足りません: {free} バイト")
            marks = latest_rows(source)
            target = dest / f"{source.stem}-{day}{source.suffix}"
            copy_database(source, target, lambda work, m=marks: verify(work, m))
            item["removed"] = prune(dest, source)
            item["ok"] = True
        except (OSError, ValueError, sqlite3.Error) as e:
            item["ok"] = False
            item["error"] = f"{type(e).__name__}: {e}"
            result["ok"] = False
        item["wal_after"] = wal.stat().st_size if wal.exists() else 0
        item["seconds"] = round(time.monotonic() - start, 1)
        result["stores"][source.name] = item
        print(
            f"{source.name}: {'成功' if item['ok'] else item['error']} {item['seconds']}秒",
            flush=True,
        )
    return result


# {
#   "責務": {"problem": "最後の控えの結果と古さを調べる"},
#   "引数": {"dest": "写し先", "now": "現在の時刻(UTC)"},
#   "戻り値": ["問題の説明。問題がなければNone"]
# }
def problem(dest: Path, now: dt.datetime) -> str | None:
    try:
        report = json.loads((dest / REPORT).read_text(encoding="utf-8"))
        hours = (now - dt.datetime.fromisoformat(report["started"])).total_seconds() / 3600
    except (OSError, ValueError, KeyError) as e:
        return f"控えの記録がありません: {type(e).__name__}"
    if not report.get("ok"):
        return "最後の控えは失敗しています"
    if hours > MAX_AGE_H:
        return f"最後の控えが古くなっています: {hours:.0f}時間前"
    return None


# {
#   "責務": {"main": "写し先を決めて控えを取り、結果を写し先に残す。--checkは確認だけ"},
#   "引数": [],
#   "戻り値": ["終了コード。全て成功は0、未設定か失敗は1"]
# }
def main() -> int:
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--dest")
    parser.add_argument("--check", action="store_true", help="最後の控えの結果と古さだけを調べる")
    args = parser.parse_args()
    dest = destination(args.dest, dict(os.environ), args.data)
    if dest is None:
        print(f"控えの写し先が未設定です(--dest、{ENV}、{args.data / DEST_FILE})")
        return 1
    started = dt.datetime.now(dt.UTC)
    if args.check:
        found = problem(dest, started)
        print(found or "控えは新しく、最後の回は成功しています")
        return 1 if found else 0
    result = run(args.data, dest, started.strftime("%Y%m%d"))
    result["started"] = started.isoformat(timespec="seconds")
    if dest.is_dir():
        text = json.dumps(result, ensure_ascii=False, indent=1)
        (dest / REPORT).write_text(text, encoding="utf-8")
    if not result["ok"]:
        print(f"控えに失敗しました: {result.get('error', '保存先ごとの結果を参照')}")
    elif None in result["disks"].values():
        print("控えは成功。物理ディスクが別かは未確認です")
    else:
        print(f"控えは成功。物理ディスクの番号: {result['disks']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
