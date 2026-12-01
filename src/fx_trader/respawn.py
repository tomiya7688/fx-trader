# {
#   "責務": {"respawn": "保存先の読み書きが壊れた記録を、新しいプロセスに入れ替える"},
#   "補足": [
#     "外付けの保存先が一瞬切れると、同じプロセスの中のSQLiteは直らないことがあります",
#     "設計は docs/features/recording.md の「保存先が切れた時」です"
#   ]
# }
import logging
import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

# 続けてこの回数だけ保存の失敗が起きたら、プロセスを入れ替える
STORAGE_FAILURE_LIMIT = 3
# 保存先が戻るのを確かめる間隔(秒)
_PROBE_WAIT_S = 60.0
# 保存先の媒体や接続が原因の失敗。他が書き込み中(locked)と、ファイルの破損は含めない
_STORAGE_MESSAGES = ("disk i/o error", "unable to open database file")

log = logging.getLogger("fx_trader")


# {
#   "責務": {"NeedsFreshProcess": "このプロセスでは続けられず、入れ替えが要ることを表す"},
#   "フィールド": {}
# }
class NeedsFreshProcess(Exception):
    pass


# {
#   "責務": {"is_storage_failure": "例外が、保存先の媒体や接続の失敗かを見分ける"},
#   "処理": ["束ねた例外は中を調べる", "SQLiteの操作の失敗で、決まった文言を含むものだけを選ぶ"],
#   "引数": {"error": "例外"},
#   "戻り値": {"found": "保存先の失敗ならTrue"}
# }
def is_storage_failure(error: BaseException) -> bool:
    if isinstance(error, BaseExceptionGroup):
        return any(is_storage_failure(inner) for inner in error.exceptions)
    if not isinstance(error, sqlite3.OperationalError):
        return False
    text = str(error).lower()
    return any(message in text for message in _STORAGE_MESSAGES)


# {
#   "責務": {"wait_until_writable": "保存先のフォルダに書けるようになるまで待つ"},
#   "処理": [
#     "確認のファイルを作る", "書けなければ待って繰り返す", "書けたら消す。消せなくても終える"
#   ],
#   "引数": {"directory": "保存先のフォルダ", "sleep": "待つ関数(試験で差し替える)"},
#   "戻り値": [],
#   "副作用": {"ファイル": "確認のファイルを一時的に作ります"},
#   "補足": ["切れた媒体にフォルダを作らないように、フォルダがある時だけ書きます"]
# }
def wait_until_writable(directory: Path, sleep: Callable[[float], None] = time.sleep) -> None:
    probe = Path(directory) / f".write-probe-{os.getpid()}"
    while True:
        try:
            probe.write_bytes(b"ok")
        except OSError as error:
            log.warning("保存先に書けないため待ちます: %s", error)
            sleep(_PROBE_WAIT_S)
            continue
        # 書けたなら待ちは終わり。後片付けの失敗では、書ける保存先を待ち続けない
        try:
            probe.unlink()
        except OSError as error:
            log.warning("確認のファイルを消せませんでした: %s", error)
        return


# {
#   "責務": {"spawn_replacement": "同じ引数の記録を、切り離した新しいプロセスで起こす"},
#   "処理": [
#     "同じインタプリタで -m fx_trader と引数を実行する",
#     "親の画面とジョブから切り離す。切り離しを断られたら、ジョブは引き継ぐ"
#   ],
#   "引数": {"arguments": "fx_trader に渡した引数"},
#   "戻り値": [],
#   "副作用": {"プロセス": "新しいプロセスを起こします"}
# }
def spawn_replacement(arguments: Sequence[str]) -> None:
    command = [sys.executable, "-X", "utf8", "-u", "-m", "fx_trader", *arguments]
    options = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform != "win32":
        subprocess.Popen(command, start_new_session=True, **options)
        return
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        subprocess.Popen(
            command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **options
        )
    except PermissionError:
        # 親のジョブから切り離せない環境では、親の終了で子が止まることがあります
        log.warning("ジョブから切り離せないため、同じジョブで新しいプロセスを起こします")
        subprocess.Popen(command, creationflags=flags, **options)


# {
#   "責務": {"replace_process": "保存先が戻るのを待ち、代わりの記録を起こす"},
#   "処理": ["書けるまで待つ", "代わりを起こす", "記録する"],
#   "引数": {"directory": "保存先のフォルダ", "arguments": "fx_trader に渡した引数"},
#   "戻り値": [],
#   "副作用": {"プロセス": "新しいプロセスを起こします"}
# }
def replace_process(directory: Path, arguments: Sequence[str]) -> None:
    wait_until_writable(directory)
    spawn_replacement(arguments)
    log.error("保存先の失敗が続いたため、新しいプロセスに入れ替えました")
