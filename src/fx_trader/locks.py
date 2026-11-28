# {
#   "責務": {"locks": "同じ処理が同時に2つ動かないようにする"}
# }
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import msvcrt

    # {
    #   "責務": {"_lock": "開いたファイルを、待たずに排他でロックする(Windows)"},
    #   "処理": ["先頭1バイトをロックする"],
    #   "引数": {"handle": "ファイルの番号"},
    #   "戻り値": [],
    #   "エラー": {"OSError": "他の処理がロックしている"}
    # }
    def _lock(handle: int) -> None:
        msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)

    # {
    #   "責務": {"_unlock": "ロックを外す(Windows)"},
    #   "処理": ["先頭へ戻して1バイトのロックを外す"],
    #   "引数": {"handle": "ファイルの番号"},
    #   "戻り値": []
    # }
    def _unlock(handle: int) -> None:
        os.lseek(handle, 0, os.SEEK_SET)
        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)

else:
    # 検査をLinux(クラウド環境)でも実行できるようにする
    import fcntl

    # {
    #   "責務": {"_lock": "開いたファイルを、待たずに排他でロックする(Windows以外)"},
    #   "処理": ["ファイル全体の排他ロックを取る"],
    #   "引数": {"handle": "ファイルの番号"},
    #   "戻り値": [],
    #   "エラー": {"OSError": "他の処理がロックしている"}
    # }
    def _lock(handle: int) -> None:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    # {
    #   "責務": {"_unlock": "ロックを外す(Windows以外)"},
    #   "処理": ["ファイル全体のロックを外す"],
    #   "引数": {"handle": "ファイルの番号"},
    #   "戻り値": []
    # }
    def _unlock(handle: int) -> None:
        fcntl.flock(handle, fcntl.LOCK_UN)


# {
#   "責務": {"AlreadyRunning": "同じ処理がすでに動いていることを表す"},
#   "フィールド": {}
# }
class AlreadyRunning(Exception):
    pass


# {
#   "責務": {"single_instance": "ロックファイルを持つ間だけ処理を実行する"},
#   "処理": [
#     "ファイルを開いて排他でロックする", "処理を実行する", "ロックを外して閉じる"
#   ],
#   "引数": {"path": "ロックファイルの場所"},
#   "戻り値": {"guard": "with文で使う文脈"},
#   "エラー": {"AlreadyRunning": "他の処理がロックしている"}
# }
@contextmanager
def single_instance(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        try:
            _lock(handle)
        except OSError as error:
            raise AlreadyRunning(f"すでに実行中です: {path.name}") from error
        try:
            yield
        finally:
            _unlock(handle)
    finally:
        os.close(handle)
