"""Claudeの予想の記録を、先読みなしで作り、費用の後の値で正しく評価することを確かめます。

建てる日より後の価格を使う記録、建てる日の後に作られた記録は拒否されることを確かめます。
"""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "claude_arm", ROOT / "scripts" / "ops" / "claude_arm.py"
)
claude_arm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(claude_arm)


def _rec(**over):
    base = {
        "made_at": "2026-12-07T15:00:00Z",
        "symbol": "SPY",
        "day": "2026-12-08",
        "direction": "up",
        "data_through": "2026-12-04",
        "basis": "テスト",
    }
    base.update(over)
    return base


# {
#   "責務": {"test_valid_record_passes": "先読みのない記録は通る"},
#   "引数": {},
#   "戻り値": []
# }
def test_valid_record_passes():
    assert claude_arm.validate_record(_rec())["direction"] == "up"


# {
#   "責務": {"test_record_made_after_the_day_is_rejected": "建てる日の後に作られた記録は拒否する"},
#   "引数": {},
#   "戻り値": []
# }
def test_record_made_after_the_day_is_rejected():
    with pytest.raises(ValueError):
        claude_arm.validate_record(_rec(made_at="2026-12-08T15:00:00Z"))


# {
#   "責務": {"test_price_from_the_day_is_rejected": "使った価格が建てる日以降なら拒否する"},
#   "引数": {},
#   "戻り値": []
# }
def test_price_from_the_day_is_rejected():
    with pytest.raises(ValueError):
        claude_arm.validate_record(_rec(data_through="2026-12-08"))


# {
#   "責務": {"test_score_sign_follows_direction": "向きどおりの符号で、費用を引く"},
#   "引数": {},
#   "戻り値": []
# }
def test_score_sign_follows_direction():
    bar = {"open": 100.0, "close": 101.0}  # +100bp
    up = claude_arm.score(_rec(direction="up"), bar, cost_bp=10.0)
    down = claude_arm.score(_rec(direction="down"), bar, cost_bp=10.0)
    assert up == pytest.approx(90.0)
    assert down == pytest.approx(-110.0)


# {
#   "責務": {"test_judgment_waits_until_enough_trades": "120件に届くまで判定を出さない"},
#   "引数": {},
#   "戻り値": []
# }
def test_judgment_waits_until_enough_trades():
    s = claude_arm.summarize([50.0] * 119)
    assert s["judgment"] == "判定待ち"
    # 平均が正で t が2以上(値は 40 と 60 を交互に並べる)なら合格
    alt = [40.0, 60.0] * 60
    assert claude_arm.summarize(alt)["judgment"] == "合格"
    # 平均が負なら不合格
    assert claude_arm.summarize([-40.0, -60.0] * 60)["judgment"] == "不合格"


def test_duplicate_daily_bar_is_rejected(tmp_path):
    # 同じ日の日足が2行あると、評価が黙って変わるため読み込みで止める
    import sqlite3
    from datetime import UTC, datetime

    db = tmp_path / "bars.sqlite3"
    con = sqlite3.connect(db)
    con.execute("create table bars (source text, symbol text, start_ms int, open real, close real)")
    ms = int(datetime(2026, 12, 8, tzinfo=UTC).timestamp() * 1000)
    con.executemany("insert into bars values ('yahoo_1d', 'SPY', ?, 1, 1)", [(ms,), (ms,)])
    con.commit()
    con.close()
    with pytest.raises(ValueError):
        claude_arm.load_daily_bars("SPY", db)


def test_last_trading_day_before_skips_weekend_and_holiday():
    import datetime as dt

    _daily = importlib.util.spec_from_file_location(
        "claude_arm_daily", ROOT / "scripts" / "ops" / "claude_arm_daily.py"
    )
    claude_arm_daily = importlib.util.module_from_spec(_daily)
    _daily.loader.exec_module(claude_arm_daily)

    # 2026-12-28(月)の前の取引日は、12-25(休場)と12-26・27(週末)を飛ばした 12-24
    assert claude_arm_daily.last_trading_day_before(dt.date(2026, 12, 28)) == "2026-12-24"
    # 2026-12-09(水)の前は 12-08(火)
    assert claude_arm_daily.last_trading_day_before(dt.date(2026, 12, 9)) == "2026-12-08"


def test_day_with_time_is_rejected():
    # 建てる日は日付だけを受け付け、時刻つきの値は拒む
    with pytest.raises(ValueError):
        claude_arm.validate_record(_rec(day="2030-01-02T00:00"))


def test_data_through_with_time_or_invalid_date_is_rejected():
    # 入力の終わりも日付だけを受け付け、実在しない日付は拒む
    with pytest.raises(ValueError):
        claude_arm.validate_record(_rec(data_through="2030-01-01T00:00"))
    with pytest.raises(ValueError):
        claude_arm.validate_record(_rec(data_through="2030-02-30"))


def test_evaluate_splits_symbols_and_reads_each_symbol_once(tmp_path, monkeypatch):
    # 銘柄ごとに別々に判定し、日足は銘柄につき1回だけ読むことを確かめる
    pred = tmp_path / "p.jsonl"
    out = tmp_path / "o.json"
    monkeypatch.setattr(claude_arm, "PREDICTIONS", pred)
    monkeypatch.setattr(claude_arm, "OUT", out)
    rows = [
        {
            "made_at": "2026-12-01T00:00:00Z",
            "symbol": "SPY",
            "day": "2026-12-02",
            "direction": "up",
            "data_through": "2026-12-01",
            "basis": "x",
        },
        {
            "made_at": "2026-12-01T00:00:00Z",
            "symbol": "QQQ",
            "day": "2026-12-02",
            "direction": "down",
            "data_through": "2026-12-01",
            "basis": "x",
        },
    ]
    pred.write_text("\n".join(__import__("json").dumps(r) for r in rows) + "\n", encoding="utf-8")
    calls = []

    def fake_load(symbol, db_path=None):
        calls.append(symbol)
        return {"2026-12-02": {"open": 100.0, "close": 101.0}}

    monkeypatch.setattr(claude_arm, "load_daily_bars", fake_load)
    result = claude_arm.evaluate()
    assert sorted(calls) == ["QQQ", "SPY"]
    assert set(result["by_symbol"]) == {"QQQ", "SPY"}
    assert result["by_symbol"]["SPY"]["n"] == 1


def _ledger(tmp_path, monkeypatch):
    # 記録先を一時フォルダに替える
    path = tmp_path / "p.jsonl"
    monkeypatch.setattr(claude_arm, "PREDICTIONS", path)
    return path


def test_partial_last_line_is_ignored_and_repaired_on_add(tmp_path, monkeypatch):
    # 追記が途中で切れた最後の行は無視し、次の記録の前に取り除くことを確かめる
    path = _ledger(tmp_path, monkeypatch)
    good = _rec(day="2026-12-08", symbol="SPY")
    path.write_bytes(
        (__import__("json").dumps(good) + "\n").encode("utf-8") + b'{"made_at": "2026-12'
    )
    records, partial = claude_arm.read_ledger()
    assert [r["symbol"] for r in records] == ["SPY"]
    assert partial is True
    claude_arm.add_record(_rec(day="2026-12-09", symbol="SPY"))
    records, partial = claude_arm.read_ledger()
    assert [r["day"] for r in records] == ["2026-12-08", "2026-12-09"]
    assert partial is False


def test_corrupt_middle_line_is_refused(tmp_path, monkeypatch):
    # 途中の行が壊れている場合は黙って飛ばさず止める
    path = _ledger(tmp_path, monkeypatch)
    path.write_text("not json\n" + __import__("json").dumps(_rec()) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        claude_arm.read_ledger()


def test_duplicate_is_refused_inside_lock(tmp_path, monkeypatch):
    _ledger(tmp_path, monkeypatch)
    claude_arm.add_record(_rec(day="2026-12-08", symbol="SPY"))
    with pytest.raises(ValueError):
        claude_arm.add_record(_rec(day="2026-12-08", symbol="SPY"))
    assert len(claude_arm.read_ledger()[0]) == 1


def test_lock_times_out_when_held(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    lock = path.with_name(path.name + ".lock")
    lock.write_text("held", encoding="utf-8")
    with pytest.raises(TimeoutError):
        with claude_arm.ledger_lock(timeout_s=0.3):
            pass
    lock.unlink()


# {
#   "責務": {
#     "test_judgment_uses_dependence_aware_t": "同じ符号が続く損益を独立の t で合格にしない"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_judgment_uses_dependence_aware_t():
    # 5 と -3 が60日ずつ続く列は、独立の t が2.7 でも Newey-West の t は1.25 で、不合格になる
    nets = [5.0] * 60 + [-3.0] * 60
    s = claude_arm.summarize(nets)
    assert s["t"] >= 2
    assert s["t_hac"] < 2
    assert s["judgment"] == "不合格"


# {
#   "責務": {"test_ledger_incomplete_tail_is_ignored": "欠けた末尾を記録に入れないか"},
#   "処理": ["文字の途中で切れた末尾と、改行だけ欠けた末尾を無視することを確かめる"],
#   "引数": {"tmp_path": "一時ディレクトリ", "monkeypatch": "記録先の差し替え"},
#   "戻り値": []
# }
def test_ledger_incomplete_tail_is_ignored(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    good = (__import__("json").dumps(_rec(day="2026-12-08")) + "\n").encode("utf-8")
    cut_inside_char = '{"basis": "予'.encode()[:-1]
    path.write_bytes(good + cut_inside_char)
    records, partial = claude_arm.read_ledger()
    assert [r["day"] for r in records] == ["2026-12-08"] and partial is True
    # 改行だけ欠けた有効なJSONも、記録として数えず末尾の残骸にする
    path.write_bytes(good + good.rstrip(b"\n").replace(b"2026-12-08", b"2026-12-09"))
    records, partial = claude_arm.read_ledger()
    assert [r["day"] for r in records] == ["2026-12-08"] and partial is True


# {
#   "責務": {"test_stale_lock_is_removed": "強制終了で残った古いロックから回復できるか"},
#   "処理": ["古いロックを置き、待たずに取得でき、終了後に消えることを確かめる"],
#   "引数": {"tmp_path": "一時ディレクトリ", "monkeypatch": "記録先の差し替え"},
#   "戻り値": []
# }
def test_stale_lock_is_removed(tmp_path, monkeypatch):
    path = _ledger(tmp_path, monkeypatch)
    lock = path.with_name(path.name + ".lock")
    lock.write_text("1", encoding="utf-8")
    old = lock.stat().st_mtime - claude_arm.STALE_LOCK_S - 5
    os.utime(lock, (old, old))
    with claude_arm.ledger_lock(timeout_s=0.3):
        pass
    assert not lock.exists()
