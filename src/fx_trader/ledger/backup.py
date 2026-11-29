# {
#   "責務": {"ledger.backup": "記録のファイルを、日付の名前で複製する"}
# }
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from fx_trader.reports import JST


# {
#   "責務": {"backup_ledger": "記録のファイルのバックアップを、日本時間の日付の名前で作る"},
#   "処理": [
#     "作業用のファイルにSQLiteの複製の機能で写す",
#     "書き終えたら出力先に置き換える。失敗したら作業用のファイルを消す"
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
    path = Path(directory) / f"ledger-{stamp}.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    work = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    source = sqlite3.connect(db_path)
    try:
        target = sqlite3.connect(work)
        try:
            source.backup(target)
        finally:
            target.close()
        work.replace(path)
    finally:
        source.close()
        work.unlink(missing_ok=True)
    return path
