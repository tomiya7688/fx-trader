import datetime as dt
import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from fx_trader.flows import daycache

ROOT = Path(__file__).resolve().parents[2]
DAY_S = 86_400
CONFIG = """
registered = "2026-01-01"
first_day = "{first}"
delay_s = [1, 2]
max_age_s = 10
notional_jpy = 100000
usdjpy_source = "gmo_fx"

[groups.plain]
lookback_s = [60]
threshold_bp = [5.0]
hold_s = [60]

[judge]
group = "plain"
delay_s = 2
stop_days = 30
pass_days = 60
min_t = 1.5

[[symbols]]
lead = "BTCUSDT"
follow = "BTC_JPY"
"""


# {
#   "責務": {"_epoch": "UTCの日の最初の秒を返す"},
#   "引数": {"day": "日"},
#   "戻り値": ["秒"]
# }
def _epoch(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp())


# {
#   "責務": {"_load": "前向きの台本を読み込む"},
#   "引数": [],
#   "戻り値": ["台本のモジュール"]
# }
def _load():
    path = ROOT / "scripts/research/flow_xlag_forward_run.py"
    spec = importlib.util.spec_from_file_location("xlag_forward_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {
#   "責務": {"world": "2日分の小さい記録、ドル円の足、設定を作り、実行の関数を返す"},
#   "処理": [
#     "先行側は10分ごとに20bp跳ね、追随側は30秒遅れて同じだけ動く",
#     "台本の関数を呼び、追随側の読み取りの回数を数える"
#   ],
#   "引数": {"tmp_path": "作業フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": ["(実行の関数, パスの対応)"]
# }
@pytest.fixture
def world(tmp_path: Path, monkeypatch):
    today = dt.datetime.now(dt.UTC).date()
    first = today - dt.timedelta(days=3)
    records, bars = tmp_path / "records.sqlite3", tmp_path / "bars.sqlite3"
    with closing(sqlite3.connect(records)) as link, link:
        link.execute("CREATE TABLE ticks(symbol TEXT, recv_ms INTEGER, price REAL)")
        link.execute(
            "CREATE TABLE tops(symbol TEXT, recv_ms INTEGER, bid REAL, bid_size REAL, "
            "ask REAL, ask_size REAL)"
        )
        for k in range(2):
            low = _epoch(first + dt.timedelta(days=k))
            for step in range(0, 7200, 5):
                lead = 100.0 * (1.002 if step % 600 >= 300 else 1.0)
                follow = 15000.0 * (1.002 if (step - 30) % 600 >= 300 else 1.0)
                ms = (low + step) * 1000
                link.execute("INSERT INTO ticks VALUES('BTCUSDT',?,?)", (ms, lead))
                link.execute(
                    "INSERT INTO tops VALUES('BTC_JPY',?,?,10,?,10)",
                    (ms, follow - 0.5, follow + 0.5),
                )
    with closing(sqlite3.connect(bars)) as link, link:
        link.execute(
            "CREATE TABLE bars(source TEXT, symbol TEXT, timeframe TEXT, price_type TEXT, "
            "start_ms INTEGER, close TEXT)"
        )
        for minute in range(-60, 3 * 1440):
            ms = (_epoch(first) + minute * 60) * 1000
            for side in ("bid", "ask"):
                link.execute(
                    "INSERT INTO bars VALUES('gmo_fx','USD_JPY','1m',?,?,'150.0')", (side, ms)
                )
    config = tmp_path / "forward.toml"
    config.write_text(CONFIG.format(first=first.isoformat()), encoding="utf-8")
    paths = {"records": records, "bars": bars, "config": config, "first": first}
    paths["cache"] = tmp_path / "cache"

    def run(*extra: str, patch=None) -> tuple[dict, list[int]]:
        module = _load()
        # 前日の範囲が閉じた後の時刻に固定する。UTCの0時から1時10分は前日がまだ保存されないため
        late = _epoch(today) + 7200
        module.time = type("Clock", (), {"time": staticmethod(lambda: late)})
        if patch:
            patch(module)
        reads: list[int] = []
        original = module._follow

        def counted(link, symbol, start, count, setup):
            reads.append(start)
            return original(link, symbol, start, count, setup)

        module._follow = counted
        out = tmp_path / "out.json"
        argv = ["forward", "--records", str(records), "--db", str(bars), "--config", str(config)]
        argv += ["--out", str(out), "--cache", str(paths["cache"]), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        module.main()
        return json.loads(out.read_text(encoding="utf-8")), reads

    return run, paths


# {
#   "責務": {"test_second_run_reuses_days": "保存した日は読み直さず結果が同じと確かめる"},
#   "引数": {"world": "小さい記録"},
#   "戻り値": []
# }
def test_second_run_reuses_days(world) -> None:
    run, _ = world
    plain, _ = run("--no-cache")
    cold, cold_reads = run()
    warm, warm_reads = run()
    assert plain == cold == warm
    assert sum(r["trades"] for r in cold["rows"]) > 0
    # 3日目は記録が無いので行が出ないが、読み取りは日ごとに1回
    assert len(cold_reads) == 3
    assert warm_reads == []


# {
#   "責務": {"test_changed_inputs_recompute": "設定、記録の端、ドル円の変化で計算し直す"},
#   "引数": {"world": "小さい記録"},
#   "戻り値": []
# }
def test_changed_inputs_recompute(world) -> None:
    run, paths = world
    run()
    first = paths["first"]
    with closing(sqlite3.connect(paths["records"])) as link, link:
        # 1日目の範囲の端(翌日の1時の直前)に足す。範囲の中ほどの追加は見分けない
        ms = (_epoch(first) + DAY_S + 3599) * 1000
        link.execute("INSERT INTO ticks VALUES('BTCUSDT',?,100.0)", (ms,))
    _, reads = run()
    assert len(reads) == 1
    with closing(sqlite3.connect(paths["bars"])) as link, link:
        link.execute("UPDATE bars SET close='151.0' WHERE start_ms=?", (_epoch(first) * 1000,))
    _, reads = run()
    assert len(reads) >= 1
    text = paths["config"].read_text(encoding="utf-8")
    paths["config"].write_text(text.replace("[5.0]", "[6.0]"), encoding="utf-8")
    _, reads = run()
    assert len(reads) == 3


# {
#   "責務": {"test_rebuild_ignores_saved_days": "作り直しの指定は保存を使わないことを確かめる"},
#   "引数": {"world": "小さい記録"},
#   "戻り値": []
# }
def test_rebuild_ignores_saved_days(world) -> None:
    run, _ = world
    run()
    _, reads = run("--rebuild")
    assert len(reads) == 3


# {
#   "責務": {"test_saved_days_survive_a_later_failure": "途中で止まっても終えた日の保存が残る"},
#   "引数": {"world": "小さい記録", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_saved_days_survive_a_later_failure(world, monkeypatch) -> None:
    run, paths = world
    original = daycache.store
    saved: list[Path] = []

    def failing(path: Path, key: str, rows: list) -> None:
        if saved:
            raise KeyboardInterrupt
        original(path, key, rows)
        saved.append(path)

    monkeypatch.setattr(daycache, "store", failing)
    with pytest.raises(KeyboardInterrupt):
        run()
    monkeypatch.setattr(daycache, "store", original)
    _, reads = run()
    assert len(reads) == 2


# {
#   "責務": {"test_seal_uses_the_time_before_reading": "読む時に終わっていない日は保存しない"},
#   "引数": {"world": "小さい記録"},
#   "戻り値": [],
#   "補足": ["計算の間に時刻が進んでも、途中までの記録の結果を保存しないことを確かめます"]
# }
def test_seal_uses_the_time_before_reading(world) -> None:
    run, paths = world
    yesterday = paths["first"] + dt.timedelta(days=2)
    # 前日の範囲の終わり(今日の1時)の直前に読み始め、前日の計算の間に1時間進む
    clock = [_epoch(yesterday) + DAY_S + 3600 - 5]

    def patch(module) -> None:
        original = module._day_rows

        def slow(link, day, *args):
            found = original(link, day, *args)
            if day == yesterday:
                clock[0] += 3600
            return found

        module._day_rows = slow
        module.time = type("Clock", (), {"time": staticmethod(lambda: clock[0])})

    run(patch=patch)
    saved = [p.stem for p in paths["cache"].rglob("*.json")]
    assert yesterday.isoformat() not in saved
    assert len(saved) == 2


# {
#   "責務": {"test_open_window_is_not_sealed": "範囲が終わっていない日は保存しない"},
#   "引数": [],
#   "戻り値": []
# }
def test_open_window_is_not_sealed() -> None:
    end = 1_000_000
    assert not daycache.sealed(end, end)
    assert not daycache.sealed(end, end + daycache.SEAL_MARGIN_S - 1)
    assert daycache.sealed(end, end + daycache.SEAL_MARGIN_S)


# {
#   "責務": {"test_broken_or_stale_files_are_ignored": "壊れた保存と鍵の違う保存は使わない"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_broken_or_stale_files_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "a" / "2026-01-01.json"
    assert daycache.load(path, "k") is None
    daycache.store(path, "k", [{"x": 0.1}])
    assert daycache.load(path, "k") == [{"x": 0.1}]
    assert daycache.load(path, "other") is None
    path.write_text("{", encoding="utf-8")
    assert daycache.load(path, "k") is None


# {
#   "責務": {"test_digest_follows_file_contents": "鍵がファイルの中身と追加の値で変わる"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_digest_follows_file_contents(tmp_path: Path) -> None:
    file = tmp_path / "f.py"
    file.write_bytes(b"a = 1\n")
    one = daycache.digest([file], {"v": 1})
    assert daycache.digest([file], {"v": 2}) != one
    file.write_bytes(b"a = 2\n")
    assert daycache.digest([file], {"v": 1}) != one
    # 改行の形だけの違い(取り出し方の差)では変えない
    file.write_bytes(b"a = 1\r\n")
    assert daycache.digest([file], {"v": 1}) == one
