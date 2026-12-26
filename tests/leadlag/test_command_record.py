"""record-leadlag の起動の確認。記録と資源の制限は差し替え、鍵と終了の扱いだけを調べる。"""

import argparse
import sqlite3
from types import SimpleNamespace

from fx_trader import respawn
from fx_trader.leadlag import command
from fx_trader.locks import single_instance


# {
#   "責務": {"_args": "record-leadlag の引数を作る"},
#   "処理": ["保存先を一時フォルダにした引数の名前空間を返す"],
#   "引数": {"db": "保存先のファイル"},
#   "戻り値": {"args": "引数"}
# }
def _args(db):
    return argparse.Namespace(db=db, pairs=None, hours=None, bucket_ms=100, silence_s=120.0)


# {
#   "責務": {"_stats": "記録の結果の偽の値を作る"},
#   "処理": ["件数をすべて0にした値を返す"],
#   "引数": [],
#   "戻り値": {"stats": "記録の結果"}
# }
def _stats():
    return SimpleNamespace(ticks=0, tops=0, fills=0, written=0, reconnects=0)


# {
#   "責務": {"test_record_refuses_when_lock_held": "鍵を他が持つなら、記録せず終了コード2を返す"},
#   "処理": [
#     "鍵を先に取る", "_recordを呼ぶ", "記録は呼ばれず、終了コード2と1行の表示になることを調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具", "capsys": "表示の記録"},
#   "戻り値": []
# }
def test_record_refuses_when_lock_held(tmp_path, monkeypatch, capsys) -> None:
    called = []
    monkeypatch.setattr(command, "_setup_log", lambda path: None)
    monkeypatch.setattr(command, "limit_to_one_core_low_priority", lambda: called.append("limit"))

    async def fake_run(*args, **kwargs):
        called.append("run")
        return _stats()

    monkeypatch.setattr(command, "run_recorder", fake_run)
    with single_instance(tmp_path / "leadlag.lock"):
        code = command._record(SimpleNamespace(argv=["x"]), _args(tmp_path / "leadlag.sqlite3"))
    assert code == 2
    assert "run" not in called
    assert "実行中" in capsys.readouterr().out


# {
#   "責務": {"test_record_limits_then_releases_lock": "資源を制限して記録し、終わったら鍵を放す"},
#   "処理": ["制限の呼び出しを記録し、終わった後で同じ鍵が取れることを調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_record_limits_then_releases_lock(tmp_path, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(command, "_setup_log", lambda path: None)
    monkeypatch.setattr(command, "limit_to_one_core_low_priority", lambda: called.append("limit"))

    async def fake_run(*args, **kwargs):
        called.append("run")
        return _stats()

    monkeypatch.setattr(command, "run_recorder", fake_run)
    db = tmp_path / "leadlag.sqlite3"
    assert command._record(SimpleNamespace(argv=["x"]), _args(db)) == 0
    assert called == ["limit", "run"]
    with single_instance(tmp_path / "leadlag.lock"):
        pass


# {
#   "責務": {"test_storage_failure_replaces_after_unlock": "入れ替えの時、鍵は放してある"},
#   "処理": [
#     "保存の失敗を起こす", "入れ替えの関数の中で鍵が取れることを調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_storage_failure_replaces_after_unlock(tmp_path, monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(command, "_setup_log", lambda path: None)
    monkeypatch.setattr(command, "limit_to_one_core_low_priority", lambda: None)

    async def failing_run(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    def fake_replace(directory, arguments):
        with single_instance(tmp_path / "leadlag.lock"):
            seen.append("unlocked")

    monkeypatch.setattr(command, "run_recorder", failing_run)
    monkeypatch.setattr(respawn, "is_storage_failure", lambda error: True)
    monkeypatch.setattr(respawn, "replace_process", fake_replace)
    assert command._record(SimpleNamespace(argv=["x"]), _args(tmp_path / "leadlag.sqlite3")) == 0
    assert seen == ["unlocked"]
