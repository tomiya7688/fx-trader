# {
#   "責務": {"dbcheck": "保存先のSQLiteが壊れていないか、読み取り専用で調べる"},
#   "補足": ["削除、修復、作成はしません"]
# }
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from fx_trader.config import Config

# 記録の書き込みの終わりを待つ秒
_BUSY_TIMEOUT_S = 60.0
# 表示する問題の数の上限
_MAX_PROBLEMS = 5


# {
#   "責務": {"DatabaseCheck": "1つの保存先の確認の結果を表す"},
#   "フィールド": {
#     "name": "保存先の呼び名", "path": "ファイルの場所",
#     "ok": "問題がないか、確認が不要ならTrue", "message": "結果の説明"
#   }
# }
@dataclass(frozen=True)
class DatabaseCheck:
    name: str
    path: Path
    ok: bool
    message: str


# {
#   "責務": {"check_database": "1つのSQLiteのファイルを、PRAGMA quick_checkで調べる"},
#   "処理": [
#     "ファイルがなければ、作らずに終わる",
#     "読み取り専用で開いて調べる",
#     "開けないか調べられない失敗と、壊れていることを分ける"
#   ],
#   "引数": {"path": "ファイルの場所"},
#   "戻り値": ["状態。ok、missing、corrupt、errorのどれか", "日本語の説明"],
#   "補足": ["大きいファイルでは数分かかる場合があります"]
# }
def check_database(path: Path) -> tuple[str, str]:
    path = Path(path)
    if not path.exists():
        return "missing", "ファイルがありません"
    try:
        uri = f"{path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT_S)) as db:
            problems = [str(row[0]) for row in db.execute("PRAGMA quick_check")]
    except (sqlite3.OperationalError, OSError) as error:
        # 使用中や読み取りの失敗は、壊れているとは判断できない
        return "error", f"確認できません: {error}"
    except sqlite3.DatabaseError as error:
        return "corrupt", f"壊れています: {error}"
    if problems != ["ok"]:
        return "corrupt", f"壊れています: {' / '.join(problems[:_MAX_PROBLEMS])}"
    return "ok", "正常です"


# {
#   "責務": {"check_databases": "価格、板と約定、仮想取引の記録、記録中の約定の足の保存先を調べる"},
#   "処理": [
#     "4つの保存先を順に調べる",
#     "価格の保存先の他は、ない場合は記録していないとみなして失敗にしない"
#   ],
#   "引数": {"config": "設定"},
#   "戻り値": {"results": "価格、板と約定、仮想取引、記録中の約定の足の順の結果"}
# }
def check_databases(config: Config) -> list[DatabaseCheck]:
    results = []
    for name, path, required in (
        ("価格の保存先", config.db_path, True),
        ("板と約定の保存先", config.book_db_path, False),
        ("仮想取引の記録", config.paper_db_path, False),
        ("記録中の約定の足", config.live_bar_db_path, False),
    ):
        status, message = check_database(path)
        if status == "missing" and not required:
            message = f"{message}(記録していないため、確認していません)"
        ok = status == "ok" or (status == "missing" and not required)
        results.append(DatabaseCheck(name, path, ok, message))
    return results
