# {
#   "責務": {"ledger.backup": "SQLiteの保存先を一貫した状態で複製する"}
# }
import os
import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from fx_trader.reports import JST


# {
#   "責務": {"copy_database": "SQLiteの保存先を、書き込み中でも一貫した状態で写す"},
#   "処理": [
#     "元を読み取り専用で開き、SQLiteの複製の機能で作業用のファイルに写す",
#     "作業用のファイルを検査し、成功したら出力先に置き換える。失敗したら消す"
#   ],
#   "引数": {
#     "db_path": "保存先のファイル", "target": "出力先",
#     "check": "作業用のファイルを調べる関数。例外で失敗。省略できる"
#   },
#   "戻り値": {"target": "出力先"},
#   "副作用": {"ファイル": "出力先を上書きする。元のファイルは変えない"},
#   "エラー": {"sqlite3.Error": "元がない、複製できない"}
# }
def copy_database(db_path: Path, target: Path, check: Callable[[Path], None] | None = None) -> Path:
    target = Path(target)
    # 読み取り専用で開くので、元がない時に空の保存先を作らない
    source = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    work = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        copy = sqlite3.connect(work)
        try:
            # 全ページを1回で写す。WALの元は、写している間も書き込める
            source.backup(copy)
        finally:
            copy.close()
        if check:
            check(work)
        work.replace(target)
    finally:
        source.close()
        for suffix in ("", "-wal", "-shm"):
            Path(f"{work}{suffix}").unlink(missing_ok=True)
    return target


# {
#   "責務": {"backup_ledger": "記録のファイルのバックアップを、日本時間の日付の名前で作る"},
#   "処理": [
#     "日本時間の日付の名前で、copy_databaseで写す"
#   ],
#   "引数": {
#     "db_path": "保存先のファイル", "directory": "バックアップのフォルダ", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"path": "バックアップのファイル"},
#   "副作用": {"ファイル": "同じ日のバックアップは上書きする。元のファイルは変えない"},
#   "エラー": {"sqlite3.Error": "複製できない"}
# }
def backup_ledger(db_path: Path, directory: Path, now_ms: int) -> Path:
    stamp = datetime.fromtimestamp(now_ms // 1000, JST).strftime("%Y%m%d")
    return copy_database(db_path, Path(directory) / f"ledger-{stamp}.sqlite3")
