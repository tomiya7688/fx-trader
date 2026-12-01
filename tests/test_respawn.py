"""保存先の読み書きの失敗が続く記録を、新しいプロセスに入れ替える仕組みを確かめます。"""

import json
import sqlite3
from pathlib import Path

import pytest

from fx_trader import cli, respawn
from fx_trader.config import ConfigError
from fx_trader.locks import single_instance


def _disk_error() -> sqlite3.OperationalError:
    return sqlite3.OperationalError("disk I/O error")


# {
#   "責務": {"test_storage_failure_is_found_inside_groups": "束ねた例外の中の保存の失敗も見分ける"},
#   "引数": {},
#   "戻り値": []
# }
def test_storage_failure_is_found_inside_groups():
    assert respawn.is_storage_failure(_disk_error())
    assert respawn.is_storage_failure(sqlite3.OperationalError("unable to open database file"))
    assert respawn.is_storage_failure(ExceptionGroup("g", [ValueError(), _disk_error()]))
    assert not respawn.is_storage_failure(sqlite3.OperationalError("database is locked"))
    assert not respawn.is_storage_failure(ValueError("disk I/O error"))


# {
#   "責務": {"_loop": "指定の失敗を順に起こして、再開の繰り返しを動かす"},
#   "引数": {"errors": "順に起こす例外", "monkeypatch": "差し替え"},
#   "戻り値": ["残った例外の列"]
# }
def _loop(errors: list, monkeypatch) -> list:
    async def fake_run(context):
        raise errors.pop(0)

    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    cli._record_until_stopped(None, fake_run)
    return errors


# {
#   "責務": {"test_repeated_storage_failures_ask_for_new_process": "続く保存の失敗は入れ替える"},
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_repeated_storage_failures_ask_for_new_process(monkeypatch):
    errors = [_disk_error() for _ in range(5)]
    with pytest.raises(respawn.NeedsFreshProcess):
        _loop(errors, monkeypatch)
    assert len(errors) == 5 - respawn.STORAGE_FAILURE_LIMIT


# {
#   "責務": {"test_other_failures_keep_retrying": "保存でない失敗は、同じプロセスで再開し続ける"},
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_other_failures_keep_retrying(monkeypatch):
    # 間に別の失敗が入ると、続いた回数は数え直します
    errors = [_disk_error(), _disk_error(), ConfigError("temporary"), _disk_error()]
    errors += [KeyboardInterrupt()]
    assert _loop(errors, monkeypatch) == []


# {
#   "責務": {"test_replacement_starts_after_lock_is_free": "ロックを放してから新しい記録を起こす"},
#   "引数": {"tmp_path": "作業フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_replacement_starts_after_lock_is_free(tmp_path, monkeypatch):
    default = Path(__file__).parent.parent / "config" / "default.toml"
    database = json.dumps((tmp_path / "data" / "fx.sqlite3").as_posix())
    config = tmp_path / "config.toml"
    text = default.read_text(encoding="utf-8").replace('"data/fx_trader.sqlite3"', database)
    config.write_text(text, encoding="utf-8")
    started = []

    async def fake_run(context):
        raise _disk_error()

    def fake_spawn(arguments):
        # ロックが残っていれば、ここでAlreadyRunningになります
        with single_instance(tmp_path / "data" / "recorder.lock"):
            started.append(list(arguments))

    monkeypatch.setattr(cli, "_run_recorder", fake_run)
    monkeypatch.setattr(cli, "_setup_log", lambda path: None)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(respawn, "spawn_replacement", fake_spawn)
    arguments = ["--config", str(config), "record"]
    assert cli.main(arguments) == 0
    assert started == [arguments]


# {
#   "責務": {"test_waits_until_storage_is_writable": "保存先が戻るまで待つ"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_waits_until_storage_is_writable(tmp_path):
    target = tmp_path / "drive" / "data"
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            target.mkdir(parents=True)

    respawn.wait_until_writable(target, sleep=sleep)
    assert len(waits) == 2
    assert list(target.iterdir()) == []


# {
#   "責務": {"test_spawn_uses_same_command": "同じインタプリタと引数で、切り離して起こす"},
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_spawn_uses_same_command(monkeypatch):
    calls = []
    monkeypatch.setattr(
        respawn.subprocess, "Popen", lambda command, **kw: calls.append((command, kw))
    )
    respawn.spawn_replacement(["record"])
    command, options = calls[0]
    assert command[0] == respawn.sys.executable
    assert command[-3:] == ["-m", "fx_trader", "record"]
    assert options["stdin"] == respawn.subprocess.DEVNULL


# {
#   "責務": {"test_probe_cleanup_failure_does_not_block": "消せなくても、書けたなら待ちを終える"},
#   "引数": {"tmp_path": "作業フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_probe_cleanup_failure_does_not_block(tmp_path, monkeypatch):
    def broken_unlink(self, *args, **kwargs):
        raise PermissionError("locked by another program")

    monkeypatch.setattr(Path, "unlink", broken_unlink)
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        # 待ちが終わらない不具合でも、試験が止まらないようにします
        assert len(waits) < 3, "書けるのに待ち続けています"

    respawn.wait_until_writable(tmp_path, sleep=sleep)
    assert waits == []


# {
#   "責務": {"test_spawn_logs_when_job_breakaway_is_refused": "切り離せない時は、ログに残す"},
#   "引数": {"monkeypatch": "差し替え", "caplog": "ログの捕捉"},
#   "戻り値": []
# }
def test_spawn_logs_when_job_breakaway_is_refused(monkeypatch, caplog):
    calls = []

    def popen(command, **options):
        calls.append(options["creationflags"])
        if len(calls) == 1:
            raise PermissionError("breakaway refused")

    monkeypatch.setattr(respawn.sys, "platform", "win32")
    monkeypatch.setattr(respawn.subprocess, "Popen", popen)
    monkeypatch.setattr(respawn.subprocess, "CREATE_NO_WINDOW", 1, raising=False)
    monkeypatch.setattr(respawn.subprocess, "CREATE_NEW_PROCESS_GROUP", 2, raising=False)
    monkeypatch.setattr(respawn.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 4, raising=False)
    with caplog.at_level("WARNING", logger="fx_trader"):
        respawn.spawn_replacement(["record"])
    assert calls == [7, 3]
    assert any("ジョブ" in r.message for r in caplog.records)
