import asyncio
import json
import logging
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from fx_trader import cli
from fx_trader.book_storage import BookStore
from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.dbcheck import check_database, check_databases
from fx_trader.live_bars import LiveBarStore
from fx_trader.models import to_ms
from fx_trader.paper.store import PaperStore
from fx_trader.reconcile import is_check_day
from fx_trader.storage import Store

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
JST = timezone(timedelta(hours=9))


# {
#   "責務": {"make_database": "複数のページを持つSQLiteのファイルを作る"},
#   "処理": ["表を作り、長い文字の行を入れる"],
#   "引数": {"path": "ファイルの場所"},
#   "戻り値": {"path": "作ったファイル"},
#   "副作用": {"ファイル": "データベースを作る"}
# }
def make_database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, text TEXT)")
        db.executemany("INSERT INTO items (text) VALUES (?)", [("x" * 500,)] * 200)
    return path


# {
#   "責務": {"damage": "データベースの2ページ目を意味のない値に書き換える"},
#   "処理": ["2ページ目の位置を同じ値で上書きする"],
#   "引数": {"path": "データベースのファイル"},
#   "戻り値": [],
#   "副作用": {"ファイル": "内容を壊す"}
# }
def damage(path):
    content = bytearray(path.read_bytes())
    content[4096:8192] = b"\xab" * 4096
    path.write_bytes(bytes(content))


# {
#   "責務": {"make_config": "4つの保存先を一時フォルダにした設定を作る"},
#   "処理": ["保存先の場所を置き換える"],
#   "引数": {"folder": "一時フォルダ"},
#   "戻り値": {"config": "設定"}
# }
def make_config(folder):
    return replace(
        load_config(DEFAULT),
        db_path=folder / "data" / "fx.sqlite3",
        book_db_path=folder / "data" / "book.sqlite3",
        paper_db_path=folder / "data" / "paper.sqlite",
        live_bar_db_path=folder / "data" / "live_bars.sqlite3",
    )


# {
#   "責務": {
#     "test_healthy_database_is_not_changed": "正常な保存先を変えずに確認することを確かめる"
#   },
#   "処理": ["特別な文字を含む場所のファイルを調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_healthy_database_is_not_changed(tmp_path):
    # URIで特別な意味を持つ文字と日本語を含む場所
    path = make_database(tmp_path / "保存 #1%" / "fx.sqlite3")
    before = path.read_bytes()
    assert check_database(path) == ("ok", "正常です")
    assert path.read_bytes() == before


# {
#   "責務": {
#     "test_database_in_use_by_a_writer_is_checked":
#       "書き込みの接続がある保存先を確認できることを確かめる"
#   },
#   "処理": ["開いたままの保存先を調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_database_in_use_by_a_writer_is_checked(tmp_path):
    path = tmp_path / "fx.sqlite3"
    with Store(path):
        assert check_database(path)[0] == "ok"


# {
#   "責務": {
#     "test_corrupt_database_is_reported": "壊れた保存先を検出して変えないことを確かめる"
#   },
#   "処理": ["ページか全体を壊したファイルを調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "kind": "壊し方"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", ["page", "garbage"])
def test_corrupt_database_is_reported(tmp_path, kind):
    path = make_database(tmp_path / "fx.sqlite3")
    if kind == "page":
        damage(path)
    else:
        path.write_bytes(b"not a database" * 100)
    before = path.read_bytes()
    status, message = check_database(path)
    assert status == "corrupt"
    assert message.startswith("壊れています")
    assert path.read_bytes() == before


# {
#   "責務": {"test_missing_database_is_not_created": "ない保存先を作らないことを確かめる"},
#   "処理": ["ない場所を調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "none" / "fx.sqlite3"
    assert check_database(path) == ("missing", "ファイルがありません")
    assert not path.parent.exists()


# {
#   "責務": {
#     "test_unreadable_database_is_reported": "開けない保存先は確認できないと返すことを確かめる"
#   },
#   "処理": ["フォルダを調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_unreadable_database_is_reported(tmp_path):
    status, message = check_database(tmp_path)
    assert status == "error"
    assert message.startswith("確認できません")


# {
#   "責務": {
#     "test_check_databases_requires_only_the_price_database":
#       "価格の保存先だけを必須にすることを確かめる"
#   },
#   "処理": ["保存先がない場合と作った後を調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_check_databases_requires_only_the_price_database(tmp_path):
    config = make_config(tmp_path)
    main_result, book, paper, live = check_databases(config)
    # 価格の保存先がないことは失敗。板の記録と仮想取引をしていない場合は失敗にしない
    assert (main_result.name, main_result.ok) == ("価格の保存先", False)
    assert (book.name, book.ok) == ("板と約定の保存先", True)
    assert (paper.name, paper.ok, paper.path) == ("仮想取引の記録", True, config.paper_db_path)
    assert (live.name, live.ok, live.path) == ("記録中の約定の足", True, config.live_bar_db_path)
    assert all("確認していません" in item.message for item in (book, paper, live))
    with Store(config.db_path), BookStore(config.book_db_path), PaperStore(config.paper_db_path):
        pass
    with LiveBarStore(config.live_bar_db_path):
        pass
    assert [result.ok for result in check_databases(config)] == [True, True, True, True]


# {
#   "責務": {"config_file": "保存先を一時フォルダにした設定ファイルを書く"},
#   "処理": ["4つの保存先の場所を置き換えて保存する"],
#   "引数": {"folder": "一時フォルダ"},
#   "戻り値": {"path": "設定ファイル", "config": "読み込んだ設定"}
# }
def config_file(folder):
    config = make_config(folder)
    text = DEFAULT.read_text(encoding="utf-8")
    for name, db in (
        ("fx_trader.sqlite3", config.db_path),
        ("book.sqlite3", config.book_db_path),
        ("paper.sqlite", config.paper_db_path),
        ("live_bars.sqlite3", config.live_bar_db_path),
    ):
        text = text.replace(f'"data/{name}"', json.dumps(db.as_posix()))
    path = folder / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path, load_config(path)


# {
#   "責務": {"test_check_db_command": "確認のコマンドの終了コードと表示を確かめる"},
#   "処理": ["正常な場合と、片方を壊した場合を実行する"],
#   "引数": {
#     "tmp_path": "一時フォルダ",
#     "capsys": "出力の記録",
#     "broken": "壊す保存先の設定の名前かNone"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "broken", [None, "db_path", "book_db_path", "paper_db_path", "live_bar_db_path"]
)
def test_check_db_command(tmp_path, capsys, broken):
    path, config = config_file(tmp_path)
    for db in (config.db_path, config.book_db_path, config.paper_db_path, config.live_bar_db_path):
        make_database(db)
    if broken:
        damage(getattr(config, broken))

    code = main(["--config", str(path), "check-db"])

    output = capsys.readouterr()
    assert code == (1 if broken else 0)
    if broken:
        assert "壊れています" in output.err
        assert "削除も修復もしていません" in output.err
    else:
        assert output.out.count("正常です") == 4
        assert output.err == ""


# {
#   "責務": {
#     "test_check_day_is_saturday_in_japan": "確認する日が日本時間の土曜であることを確かめる"
#   },
#   "処理": ["金曜、土曜、日曜の照合の時刻を調べる"],
#   "引数": {"day": "11月の日", "expected": "確認する日か"},
#   "戻り値": []
# }
@pytest.mark.parametrize(("day", "expected"), [(27, False), (28, True), (29, False)])
def test_check_day_is_saturday_in_japan(day, expected):
    # 2026-11-28は土曜。日本時間7時10分はUTCでは前の日
    assert is_check_day(to_ms(datetime(2026, 11, day, 7, 10, tzinfo=JST))) is expected


# {
#   "責務": {"python_command": "指定のPythonのコードを実行するコマンドを作る"},
#   "処理": ["今のPythonで実行する引数にする"],
#   "引数": {"code": "コード"},
#   "戻り値": {"command": "コマンド"}
# }
def python_command(code):
    return [sys.executable, "-c", code]


# 確認の代わりの別プロセス。壊れた結果を表示して終了コード1にする
FAILING_CHECK = "import sys; print('価格の保存先: 壊れています: x'); sys.exit(1)"


# {
#   "責務": {"run_daily": "指定の日の7時10分の直前から、毎日の照合を2回動かす"},
#   "処理": [
#     "照合と、保存先の確認のコマンドを差し替える",
#     "2回目の照合の中で停止を指示して終わらせる"
#   ],
#   "引数": {
#     "monkeypatch": "差し替え", "folder": "一時フォルダ", "day": "11月の日",
#     "code": "確認の別プロセスで実行するコード",
#     "reconcile_error": "照合で起こす例外。Noneは成功"
#   },
#   "戻り値": {"calls": "呼んだ処理の名前の順の一覧"}
# }
def run_daily(monkeypatch, folder, day, code=FAILING_CHECK, reconcile_error=None):
    now = to_ms(datetime(2026, 11, day, 7, 10, tzinfo=JST)) - 1
    context = cli.Context(make_config(folder), None, now)
    calls = []

    # {
    #   "責務": {"scenario": "停止の指示を持って、毎日の照合を動かす"},
    #   "処理": ["照合と確認のコマンドを差し替えて、終わるまで待つ"],
    #   "引数": {},
    #   "戻り値": []
    # }
    async def scenario():
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()

        # {
        #   "責務": {"reconcile": "呼び出しを記録して、2回目に停止を指示する"},
        #   "処理": ["2回目は停止を指示し、指定があれば失敗する"],
        #   "引数": {"context": "実行の情報"},
        #   "戻り値": {"failures": "空の一覧"},
        #   "エラー": {"reconcile_error": "指定した場合"}
        # }
        def reconcile(context):
            calls.append("reconcile")
            if calls.count("reconcile") == 2:
                loop.call_soon_threadsafe(stop.set)
            if reconcile_error:
                raise reconcile_error
            return []

        # {
        #   "責務": {"command": "呼び出しを記録して、指定のコードのコマンドを返す"},
        #   "処理": ["名前を足してコマンドを作る"],
        #   "引数": {"context": "実行の情報"},
        #   "戻り値": {"command": "コマンド"}
        # }
        def command(context):
            calls.append("check")
            return python_command(code)

        monkeypatch.setattr(cli, "_run_reconcile", reconcile)
        monkeypatch.setattr(cli, "_check_command", command)
        await asyncio.wait_for(cli._daily_reconcile(context, stop), 30)

    asyncio.run(scenario())
    return calls


# {
#   "責務": {"messages": "指定の重さの、保存先の確認のログの文を返す"},
#   "処理": ["重さと言葉で選ぶ"],
#   "引数": {"caplog": "ログの記録", "level": "重さ"},
#   "戻り値": {"messages": "文の一覧"}
# }
def messages(caplog, level):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == level and "保存先の確認" in record.getMessage()
    ]


# {
#   "責務": {
#     "test_saturday_reconcile_checks_the_databases":
#       "土曜の照合が別プロセスで確認して失敗をERRORで残すことを確かめる"
#   },
#   "処理": [
#     "照合が成功する場合と失敗する場合を動かす",
#     "停止を指示した後の照合では、確認を始めないことも調べる"
#   ],
#   "引数": {
#     "tmp_path": "一時フォルダ",
#     "monkeypatch": "差し替え",
#     "caplog": "ログの記録",
#     "reconcile_error": "照合の例外"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("reconcile_error", [None, OSError("失敗")])
def test_saturday_reconcile_checks_the_databases(tmp_path, monkeypatch, caplog, reconcile_error):
    with caplog.at_level(logging.INFO):
        calls = run_daily(monkeypatch, tmp_path, 28, reconcile_error=reconcile_error)
    assert calls == ["reconcile", "check", "reconcile"]
    (error,) = messages(caplog, logging.ERROR)
    assert "価格の保存先" in error and "壊れています" in error
    assert "終了コード1" in error and "秒" in error


# {
#   "責務": {
#     "test_other_days_do_not_check_the_databases": "土曜以外は確認しないことを確かめる"
#   },
#   "処理": ["金曜の照合を動かす"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_other_days_do_not_check_the_databases(tmp_path, monkeypatch):
    assert run_daily(monkeypatch, tmp_path, 27) == ["reconcile", "reconcile"]


# {
#   "責務": {
#     "test_check_error_does_not_stop_the_recorder":
#       "確認を始められなくても照合の処理が続くことを確かめる"
#   },
#   "処理": ["ない実行ファイルのコマンドで土曜の照合を動かす"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_check_error_does_not_stop_the_recorder(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "none.exe"))
    with caplog.at_level(logging.INFO):
        calls = run_daily(monkeypatch, tmp_path, 28)
    assert calls == ["reconcile", "check", "reconcile"]
    assert messages(caplog, logging.ERROR)


# {
#   "責務": {"running_check": "長く掛かる確認を始めて、指定の止め方で止める"},
#   "処理": [
#     "処理番号を書いて眠る別プロセスを確認にする",
#     "別プロセスが動く間も、イベントループの他の処理が進むことを数える",
#     "停止の指示か取り消しで止める"
#   ],
#   "引数": {"monkeypatch": "差し替え", "folder": "一時フォルダ", "cancel": "取り消しで止めるか"},
#   "戻り値": ["別プロセスの処理番号", "動き出すまでに進んだ回数"]
# }
def running_check(monkeypatch, folder, cancel):
    marker = folder / "child.pid"
    code = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(120)"
    )
    context = cli.Context(make_config(folder), None, 0)
    monkeypatch.setattr(cli, "_check_command", lambda context: python_command(code))

    # {
    #   "責務": {"scenario": "確認を始めて、動き出した後に止める"},
    #   "処理": ["処理番号が書かれるまで待ち、止めて終わりを待つ"],
    #   "引数": {},
    #   "戻り値": {"ticks": "待った回数"}
    # }
    async def scenario():
        stop = asyncio.Event()
        logger = logging.getLogger("fx_trader.reconcile")
        task = asyncio.create_task(cli._weekly_check(context, logger, stop))
        ticks = 0
        while not (marker.exists() and marker.read_text()):
            assert not task.done() and ticks < 3000
            await asyncio.sleep(0.01)
            ticks += 1
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 10)
        else:
            stop.set()
            await asyncio.wait_for(task, 10)
        return ticks

    ticks = asyncio.run(scenario())
    return int(marker.read_text()), ticks


# {
#   "責務": {"is_running": "処理番号の処理が動いているか調べる"},
#   "処理": ["Windowsは処理の一覧を調べる。他は信号0を送る"],
#   "引数": {"pid": "処理番号"},
#   "戻り値": {"running": "動いていればTrue"}
# }
def is_running(pid):
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    listed = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, check=True
    )
    return str(pid).encode() in listed.stdout


# {
#   "責務": {"wait_gone": "処理が終わるまで少し待って、終わったか返す"},
#   "処理": ["終わるか、待ちの上限まで調べる"],
#   "引数": {"pid": "処理番号"},
#   "戻り値": {"gone": "終わればTrue"}
# }
def wait_gone(pid):
    deadline = time.monotonic() + 10
    while is_running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.1)
    return True


# {
#   "責務": {
#     "test_stopping_the_recorder_terminates_the_check":
#       "停止の指示と取り消しで、確認の別プロセスが終わることを確かめる"
#   },
#   "処理": ["長く掛かる確認を止めて、別プロセスと残りのログを調べる"],
#   "引数": {
#     "tmp_path": "一時フォルダ", "monkeypatch": "差し替え", "caplog": "ログの記録",
#     "cancel": "取り消しで止めるか"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("cancel", [False, True])
def test_stopping_the_recorder_terminates_the_check(tmp_path, monkeypatch, caplog, cancel):
    with caplog.at_level(logging.INFO):
        pid, ticks = running_check(monkeypatch, tmp_path, cancel)
    assert ticks > 0
    assert wait_gone(pid)
    assert any("中止" in message for message in messages(caplog, logging.WARNING))


# {
#   "責務": {
#     "test_weekly_check_runs_check_db_below_normal_priority":
#       "本物のcheck-dbを別プロセスで実行し、結果と時間を残すことを確かめる"
#   },
#   "処理": [
#     "3つの保存先を作り、本物のコマンドで確認する",
#     "Windowsでは、別プロセスの優先度が通常以下であることも調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_weekly_check_runs_check_db_below_normal_priority(tmp_path, monkeypatch, caplog):
    path, config = config_file(tmp_path)
    for db in (config.db_path, config.book_db_path, config.paper_db_path):
        make_database(db)
    context = cli.Context(config, None, 0, config_path=path)
    logger = logging.getLogger("fx_trader.reconcile")
    monkeypatch.setenv("PYTHONPATH", str(Path(cli.__file__).parents[1]))
    with caplog.at_level(logging.INFO):
        # 確認は通常以下の優先度なので、計算機が混むと数分掛かる。時間切れは固まりの検出だけに使う
        asyncio.run(asyncio.wait_for(cli._weekly_check(context, logger, asyncio.Event()), 600))
    (done,) = messages(caplog, logging.INFO)
    assert done.count("正常です") == 3 and "秒" in done
    if sys.platform == "win32":
        code = (
            "import ctypes; k = ctypes.windll.kernel32; "
            "k.GetCurrentProcess.restype = ctypes.c_void_p; "
            "k.GetPriorityClass.argtypes = (ctypes.c_void_p,); "
            "print('priority', k.GetPriorityClass(k.GetCurrentProcess()))"
        )
        monkeypatch.setattr(cli, "_check_command", lambda context: python_command(code))
        caplog.clear()
        with caplog.at_level(logging.INFO):
            asyncio.run(cli._weekly_check(context, logger, asyncio.Event()))
        (done,) = messages(caplog, logging.INFO)
        # BELOW_NORMAL_PRIORITY_CLASS
        assert f"priority {0x4000}" in done


# {
#   "責務": {
#     "test_check_db_exits_when_the_parent_goes_away":
#       "呼び出し元との接続が切れたcheck-dbが、確認を続けずに終わることを確かめる"
#   },
#   "処理": ["長く掛かる確認にしたcheck-dbを起動して、標準入力を閉じる"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_check_db_exits_when_the_parent_goes_away(tmp_path, monkeypatch):
    path, _ = config_file(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(Path(cli.__file__).parents[1]))
    code = (
        "import sys, time; from fx_trader import cli; "
        "cli.check_databases = lambda config: (print('start', flush=True), time.sleep(120)); "
        f"sys.exit(cli.main(['--config', {str(path)!r}, 'check-db', '--exit-with-stdin']))"
    )
    with subprocess.Popen(
        python_command(code), stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        try:
            assert child.stdout.readline().strip() == b"start"
            child.stdin.close()
            assert child.wait(10) != 0
        finally:
            child.kill()
