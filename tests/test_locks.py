"""二重起動を防ぐ排他の、Windows以外の分岐の確認。"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

import fx_trader.locks


# {
#   "責務": {"_posix_locks": "Windows以外として読み込んだ排他の部品と、呼び出しの記録を作る"},
#   "処理": ["OSの名前と仮のfcntlを差し替えて、部品を別の名前で読み込む"],
#   "引数": {"monkeypatch": "差し替え", "busy": "他がロックしている状態にするか"},
#   "戻り値": ["読み込んだ部品", "flockに渡った操作の一覧"]
# }
def _posix_locks(monkeypatch, busy: bool = False):
    calls: list[int] = []

    def flock(handle, operation):
        calls.append(operation)
        if busy:
            raise BlockingIOError

    fake = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=flock)
    monkeypatch.setitem(sys.modules, "fcntl", fake)
    monkeypatch.setattr(sys, "platform", "linux")
    spec = importlib.util.spec_from_file_location("posix_locks", Path(fx_trader.locks.__file__))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


# {
#   "責務": {"test_posix_lock_and_unlock": "排他ロックを取り、終わったら外すことを確かめる"},
#   "処理": ["Windows以外の分岐で排他の中を実行する"],
#   "引数": {"tmp_path": "作業フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_posix_lock_and_unlock(tmp_path, monkeypatch):
    module, calls = _posix_locks(monkeypatch)
    with module.single_instance(tmp_path / "a.lock"):
        assert calls == [2 | 4]
    assert calls == [2 | 4, 8]


# {
#   "責務": {"test_posix_busy": "他がロックしている場合に実行中の失敗になることを確かめる"},
#   "処理": ["ロックの取得が失敗する状態で実行する"],
#   "引数": {"tmp_path": "作業フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_posix_busy(tmp_path, monkeypatch):
    module, _ = _posix_locks(monkeypatch, busy=True)
    with pytest.raises(module.AlreadyRunning), module.single_instance(tmp_path / "a.lock"):
        pytest.fail("ロックを取れた")
