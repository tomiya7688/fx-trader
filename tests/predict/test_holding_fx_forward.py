# ruff: noqa: E501
"""持つ分(版B・1306.T)の前向きの記録が、開始日・今日・過去の行・二重の書き込みを正しく扱うことを確かめます。"""

import datetime as dt
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

from fx_trader.predict.holding_fx_forward import buy_plan, check_frozen, extend, value_row

ROOT = Path(__file__).resolve().parents[2]
COST = 0.0005 + 0.0003 / 2


def _script():
    spec = importlib.util.spec_from_file_location(
        "holding_fx_forward", ROOT / "scripts" / "ops" / "holding_fx_forward.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_buy(day, opened):
    return buy_plan(day, opened, 30000.0, COST, 10.0)


# {
#   "責務": {"test_buy_plan_floors_units_to_lot": "予算の範囲で、単元の刻みに切り捨てて買う"},
#   "引数": {},
#   "戻り値": []
# }
def test_buy_plan_floors_units_to_lot():
    buy = buy_plan("2026-12-28", 430.0, 30000.0, COST, 10.0)
    assert buy["units"] == 60
    assert buy["spent_yen"] == pytest.approx(60 * 430.0 * (1 + COST))
    assert buy["spent_yen"] <= 30000.0


# {
#   "責務": {"test_value_row_matches_sell_now_accounting": "売った場合の円が、費用込みの買付と売りの式と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_value_row_matches_sell_now_accounting():
    buy = buy_plan("2026-12-28", 430.0, 30000.0, COST, 10.0)
    row = value_row(buy, "2026-12-29", 440.0, None)
    expected = buy["units"] * (440.0 - 430.0) - COST * buy["units"] * (430.0 + 440.0)
    assert row["cumulative_sell_now_yen"] == pytest.approx(expected)
    assert row["daily_yen"] == pytest.approx(expected)


# {
#   "責務": {"test_start_and_today_bounds_are_respected": "開始日より前と今日以後の足を使わず、最初の買付は開始日以後の寄りになる"},
#   "引数": {},
#   "戻り値": []
# }
def test_start_and_today_bounds_are_respected():
    bars = [
        ("2026-12-25", 400.0, 401.0),
        ("2026-12-28", 410.0, 412.0),
        ("2026-12-29", 415.0, 418.0),
        ("2026-12-30", 420.0, 421.0),
    ]
    rows = extend([], bars, "2026-12-28", "2026-12-30", _make_buy)
    assert [r["date"] for r in rows] == ["2026-12-28", "2026-12-29"]
    assert rows[0]["buy"]["open"] == 410.0
    assert "buy" not in rows[1]


# {
#   "責務": {"test_past_rows_do_not_change_when_later_rows_change": "後の日の足を変えても、保存済みの行の値は変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_past_rows_do_not_change_when_later_rows_change():
    bars = [("2026-12-28", 410.0, 412.0), ("2026-12-29", 415.0, 418.0)]
    first = extend([], bars, "2026-12-28", "2026-12-30", _make_buy)
    changed = [*bars[:1], ("2026-12-29", 415.0, 300.0), ("2026-12-30", 415.0, 500.0)]
    again = extend(first[:1], changed, "2026-12-28", "2026-12-31", _make_buy)
    assert again[0]["date"] == "2026-12-29"
    assert first[0] == extend([], changed[:1], "2026-12-28", "2026-12-29", _make_buy)[0]
    assert first[0]["cumulative_sell_now_yen"] == pytest.approx(
        value_row(first[0]["buy"], "2026-12-28", 412.0, None)["cumulative_sell_now_yen"]
    )


# {
#   "責務": {"test_no_duplicate_days_are_written": "保存済みの最後の日以前の日は、もう一度書かない"},
#   "引数": {},
#   "戻り値": []
# }
def test_no_duplicate_days_are_written():
    bars = [("2026-12-28", 410.0, 412.0), ("2026-12-29", 415.0, 418.0)]
    rows = extend([], bars, "2026-12-28", "2026-12-30", _make_buy)
    assert extend(rows, bars, "2026-12-28", "2026-12-30", _make_buy) == []
    more = extend(
        rows, [*bars, ("2026-12-30", 419.0, 420.0)], "2026-12-28", "2026-12-31", _make_buy
    )
    assert [r["date"] for r in more] == ["2026-12-30"]


# {
#   "責務": {"test_check_frozen_stops_on_changed_values": "買付の寄値や保存済みの終値が変わったら停止する"},
#   "引数": {},
#   "戻り値": []
# }
def test_check_frozen_stops_on_changed_values():
    bars = [("2026-12-28", 410.0, 412.0), ("2026-12-29", 415.0, 418.0)]
    rows = extend([], bars, "2026-12-28", "2026-12-30", _make_buy)
    check_frozen(rows, bars)
    with pytest.raises(ValueError):
        check_frozen(rows, [("2026-12-28", 411.0, 412.0), bars[1]])
    with pytest.raises(ValueError):
        check_frozen(rows, [bars[0], ("2026-12-29", 415.0, 419.0)])
    with pytest.raises(ValueError):
        check_frozen(rows, bars[1:])


# {
#   "責務": {"test_read_bars_uses_utc_day_and_bounds": "取引の行だけを、開始日から今日の前日まで暦日で読む"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_read_bars_uses_utc_day_and_bounds(tmp_path):
    db = tmp_path / "yahoo_aux.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE bars (source TEXT, symbol TEXT, timeframe TEXT, price_type TEXT, "
        "start_ms INTEGER, open REAL, close REAL)"
    )
    day_ms = 86_400_000

    def ms_of(text):
        return (dt.date.fromisoformat(text) - dt.date(1970, 1, 1)).days * day_ms

    data = [
        (ms_of("2026-12-28"), 1.0, 2.0),
        (ms_of("2026-12-29"), 3.0, 4.0),
        (ms_of("2026-12-30"), 5.0, 6.0),  # 今日は含まない
        (ms_of("2026-12-27"), 7.0, 8.0),  # 開始日より前
    ]
    for ms, o, c in data:
        con.execute(
            "INSERT INTO bars VALUES ('yahoo_1d', '1306.T', '1m', 'trade', ?, ?, ?)", (ms, o, c)
        )
    con.commit()
    con.close()
    bars = _script().read_bars(db, "1306.T", "2026-12-28", "2026-12-30")
    assert bars == [("2026-12-28", 1.0, 2.0), ("2026-12-29", 3.0, 4.0)]


# {
#   "責務": {"test_main_appends_once_and_stops_on_changed_value": "台本の1回分が、追記を1回だけ行い、保存済みの終値が変わると何も書かずに止まる"},
#   "引数": {"tmp_path": "一時の作業フォルダ", "monkeypatch": "作業フォルダと取り込みの差し替え"},
#   "戻り値": []
# }
def test_main_appends_once_and_stops_on_changed_value(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    mod = _script()
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    for name in (
        "holding_fx_forward.toml",
        "holding_fx_account.toml",
        "scoreboard.toml",
        "equity_splits.json",
    ):
        shutil.copy(ROOT / "config" / name, cfg_dir / name)
    (tmp_path / "data").mkdir()
    db = tmp_path / "data" / "yahoo_aux.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE bars (source TEXT, symbol TEXT, timeframe TEXT, price_type TEXT, "
        "start_ms INTEGER, open REAL, close REAL)"
    )
    day_ms = 86_400_000
    bars = [
        ("2026-12-25", 400.0, 401.0),
        ("2026-12-28", 430.0, 431.0),
        ("2026-12-29", 431.0, 433.0),
        ("2026-12-30", 434.0, 435.0),
    ]
    for day, o, c in bars:
        ms = (dt.date.fromisoformat(day) - dt.date(1970, 1, 1)).days * day_ms
        con.execute(
            "INSERT INTO bars VALUES ('yahoo_1d', '1306.T', '1m', 'trade', ?, ?, ?)", (ms, o, c)
        )
    con.commit()
    con.close()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        mod.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr="")
    )
    out = tmp_path / "results" / "holding_fx_forward" / "v1.jsonl"

    assert mod.main(today="2026-12-31") == 0
    first = out.read_text(encoding="utf-8").splitlines()
    assert len(first) == 3
    assert "buy" in json.loads(first[0])
    assert json.loads(first[0])["date"] == "2026-12-28"

    assert mod.main(today="2026-12-31") == 0
    assert out.read_text(encoding="utf-8").splitlines() == first

    con = sqlite3.connect(db)
    con.execute("UPDATE bars SET close = 999.0 WHERE symbol = '1306.T' AND close = 433.0")
    con.commit()
    con.close()
    assert mod.main(today="2026-12-31") == 1
    assert out.read_text(encoding="utf-8").splitlines() == first
