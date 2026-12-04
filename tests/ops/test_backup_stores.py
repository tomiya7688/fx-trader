"""保存先の控えが、書き込み中でも取れて、確かめてから置き換わり、古い世代だけを消すことを確かめます。"""

import datetime as dt
import importlib.util
import os
import sqlite3
import time
from pathlib import Path

import pytest

from fx_trader.ledger.backup import copy_database

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location(
        "backup_stores", ROOT / "scripts" / "ops" / "backup_stores.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make(path: Path, rows: int = 3) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE t(v INTEGER)")
    c.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(rows)])
    c.commit()
    return c


def _count(path: Path) -> int:
    c = sqlite3.connect(path)
    try:
        return c.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    finally:
        c.close()


# {
#   "責務": {
#     "test_copy_while_writing":
#     "未確定の書き込みがあるWALの保存先を、確定した分だけ写す"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_copy_while_writing(tmp_path):
    writer = _make(tmp_path / "a.sqlite3")
    writer.execute("INSERT INTO t VALUES (99)")  # 未確定のまま
    out = copy_database(tmp_path / "a.sqlite3", tmp_path / "out" / "a.sqlite3")
    writer.commit()  # 書き込みは止まらない
    writer.close()
    assert _count(out) == 3


# {
#   "責務": {
#     "test_failed_check_keeps_previous":
#     "検査が失敗したら前の控えを残し、作業用のファイルを消す"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_failed_check_keeps_previous(tmp_path):
    _make(tmp_path / "a.sqlite3", 3).close()
    target = tmp_path / "out" / "a.sqlite3"
    _make(target, 1).close()

    def reject(_path):
        raise ValueError("壊れた写し")

    with pytest.raises(ValueError):
        copy_database(tmp_path / "a.sqlite3", target, reject)
    assert _count(target) == 1
    assert sorted(p.name for p in target.parent.iterdir()) == ["a.sqlite3"]


# {
#   "責務": {
#     "test_missing_source":
#     "元がなければ失敗し、空の保存先を作らない"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_missing_source(tmp_path):
    with pytest.raises(sqlite3.Error):
        copy_database(tmp_path / "none.sqlite3", tmp_path / "out" / "none.sqlite3")
    assert not (tmp_path / "none.sqlite3").exists()
    assert not (tmp_path / "out" / "none.sqlite3").exists()


# {
#   "責務": {
#     "test_verify_detects_stale_copy":
#     "写しの行が、写す前の元より少なければ失敗にする"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_verify_detects_stale_copy(tmp_path):
    tool = _tool()
    _make(tmp_path / "new.sqlite3", 5).close()
    _make(tmp_path / "old.sqlite3", 2).close()
    c = sqlite3.connect(tmp_path / "new.sqlite3")
    c.execute("CREATE TABLE w(k INTEGER PRIMARY KEY) WITHOUT ROWID")
    c.close()
    marks = tool.latest_rows(tmp_path / "new.sqlite3")
    assert marks == {"t": 5}
    tool.verify(tmp_path / "new.sqlite3", marks)
    with pytest.raises(ValueError, match="t"):
        tool.verify(tmp_path / "old.sqlite3", marks)


# {
#   "責務": {
#     "test_run_keeps_generations_and_skips_corrupt":
#     "新しい2世代を残し、壊れた保存先と他の名前に触れない"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_run_keeps_generations_and_skips_corrupt(tmp_path):
    tool = _tool()
    data, dest = tmp_path / "data", tmp_path / "dest"
    _make(data / "book.sqlite3").close()
    _make(data / "book.corrupt-20261128.sqlite3").close()
    dest.mkdir()
    (dest / "book-manual.sqlite3").write_bytes(b"x")
    for day in ("20261201", "20261202", "20261203"):
        result = tool.run(data, dest, day, disk=lambda _p: None)
        assert result["ok"], result
    assert sorted(p.name for p in dest.glob("*.sqlite3")) == [
        "book-20261202.sqlite3",
        "book-20261203.sqlite3",
        "book-manual.sqlite3",
    ]
    assert list(result["stores"]) == ["book.sqlite3"]


# {
#   "責務": {
#     "test_run_refuses_same_disk":
#     "写し先が元と同じ物理ディスクなら、写さずに失敗にする"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_run_refuses_same_disk(tmp_path):
    tool = _tool()
    _make(tmp_path / "data" / "book.sqlite3").close()
    result = tool.run(tmp_path / "data", tmp_path / "dest", "20261201", disk=lambda _p: 4)
    assert not result["ok"]
    assert "同じ物理ディスク" in result["error"]
    assert not list((tmp_path / "dest").glob("*.sqlite3"))


# {
#   "責務": {
#     "test_destination_from_env_or_local_file":
#     "写し先は引数、環境変数、手元のファイルの順。未設定はNone"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_destination_from_env_or_local_file(tmp_path):
    tool = _tool()
    assert tool.destination(None, {}, tmp_path) is None
    (tmp_path / "backup_dest.txt").write_text("from-file\n", encoding="utf-8")
    assert tool.destination(None, {}, tmp_path) == Path("from-file")
    assert tool.destination(None, {tool.ENV: "from-env"}, tmp_path) == Path("from-env")
    assert tool.destination("from-arg", {tool.ENV: "from-env"}, tmp_path) == Path("from-arg")


# {
#   "責務": {
#     "test_freshness":
#     "最後の控えがない、失敗、36時間より古い場合は問題にする"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_freshness(tmp_path):
    tool = _tool()
    now = dt.datetime(2026, 12, 5, 12, tzinfo=dt.UTC)
    assert "記録がありません" in tool.problem(tmp_path, now)
    report = tmp_path / tool.REPORT
    report.write_text('{"ok": false, "started": "2026-12-05T03:00:00+00:00"}', "utf-8")
    assert "失敗" in tool.problem(tmp_path, now)
    report.write_text('{"ok": true, "started": "2026-12-03T23:00:00+00:00"}', "utf-8")
    assert "37時間" in tool.problem(tmp_path, now)
    report.write_text('{"ok": true, "started": "2026-12-04T18:00:00+00:00"}', "utf-8")
    assert tool.problem(tmp_path, now) is None


# {
#   "責務": {
#     "test_stale_work_files_removed":
#     "強制終了で残った古い作業用のファイルだけを消す"
#   },
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_stale_work_files_removed(tmp_path):
    tool = _tool()
    old = tmp_path / "book-20261201.sqlite3.123.tmp"
    new = tmp_path / "book-20261202.sqlite3.456.tmp"
    other = tmp_path / "memo.tmp"
    for p in (old, new, other):
        p.write_bytes(b"x")
    past = time.time() - 24 * 3600
    for p in (old, other):
        os.utime(p, (past, past))
    assert tool.prune_work(tmp_path, Path("book.sqlite3"), time.time()) == [old.name]
    assert sorted(p.name for p in tmp_path.iterdir()) == [new.name, other.name]
