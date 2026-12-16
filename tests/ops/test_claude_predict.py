"""Claudeの予想を、先読みなしの入力で作り、答えが不正なら記録しないことを確かめます。

モデルの呼び出しは偽物にし、記録先は一時フォルダに向けます。
"""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


claude_arm = _load("claude_arm", "scripts/ops/claude_arm.py")
claude_predict = _load("claude_predict", "scripts/ops/claude_predict.py")

BARS = {
    "2026-12-01": {"open": 1.0, "close": 1.1},
    "2026-12-02": {"open": 1.1, "close": 1.2},
    "2026-12-03": {"open": 1.2, "close": 1.3},
    "2026-12-04": {"open": 1.3, "close": 1.4},
    "2026-12-08": {"open": 1.5, "close": 1.6},  # 建てる日の値(入力に入れてはいけない)
}


# {
#   "責務": {"_no_tool": "検索ツールを使わなかった答えの偽物を作る"},
#   "引数": {"text": "答えの本文"},
#   "戻り値": {"reply": "ツール無しの Reply"}
# }
def _no_tool(text: str):
    return claude_predict.Reply(text, ())


# {
#   "責務": {"test_history_stops_at_data_through": "使ってよい最後の日より後の日を入れない"},
#   "引数": {},
#   "戻り値": []
# }
def test_history_stops_at_data_through():
    rows = claude_predict.history_before(BARS, "2026-12-04")
    assert [r[0] for r in rows] == ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]


# {
#   "責務": {"test_prompt_has_no_day_of_entry": "依頼文に建てる日の値が入らない"},
#   "引数": {},
#   "戻り値": []
# }
def test_prompt_has_no_day_of_entry():
    rows = claude_predict.history_before(BARS, "2026-12-04")
    prompt = claude_predict.build_prompt("SPY", "2026-12-08", rows, "2026-12-07T22:00:00Z")
    assert "2026-12-08" in prompt  # 建てる日の名前だけは入る
    assert "1.6000" not in prompt  # 建てる日の終値は入らない


# {
#   "責務": {"test_parse_accepts_only_up_or_down": "上下以外の答えは拒否する"},
#   "引数": {},
#   "戻り値": []
# }
def test_parse_accepts_only_up_or_down():
    ok = claude_predict.parse_answer('前置き {"direction": "down", "reason": "理由"} 後')
    assert ok["direction"] == "down"
    with pytest.raises(ValueError):
        claude_predict.parse_answer('{"direction": "flat", "reason": "x"}')
    with pytest.raises(ValueError):
        claude_predict.parse_answer("答えなし")


# {
#   "責務": {"test_invalid_answer_is_not_recorded": "答えが不正なら記録ファイルに何も書かない"},
#   "引数": {},
#   "戻り値": []
# }
def test_invalid_answer_is_not_recorded(tmp_path, monkeypatch):
    out = tmp_path / "pred.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    with pytest.raises(ValueError):
        claude_predict.predict_and_record("SPY", "2026-12-08", BARS, lambda p: "おかしな答え")
    assert not out.exists()


# {
#   "責務": {"test_valid_answer_is_recorded_with_cutoff": "正しい答えは使った最後の日付つきで記録"},
#   "引数": {},
#   "戻り値": []
# }
def test_valid_answer_is_recorded_with_cutoff(tmp_path, monkeypatch):
    out = tmp_path / "pred.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    rec = claude_predict.predict_and_record(
        "SPY", "2030-01-02", BARS, lambda p: _no_tool('{"direction": "up", "reason": "テスト"}')
    )
    assert rec["direction"] == "up"
    assert rec["data_through"] == "2026-12-08"
    assert out.exists() and "2026-12-08" in out.read_text(encoding="utf-8")


# {
#   "責務": {"test_search_is_allowed_and_recorded": "検索の許可を付け、記録に有無を残す"},
#   "引数": {},
#   "戻り値": []
# }
def test_search_is_allowed_and_recorded(tmp_path, monkeypatch):
    captured = {}

    class Done:
        returncode = 0
        stdout = (
            '{"type":"result","subtype":"success","is_error":false,'
            '"result":"{\\"direction\\": \\"up\\", \\"reason\\": \\"テスト\\"}"}'
        )

    def fake_run(argv, **kw):
        captured["argv"] = argv
        return Done()

    monkeypatch.setattr(claude_predict.subprocess, "run", fake_run)
    out = tmp_path / "pred.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    rec = claude_predict.predict_and_record("SPY", "2030-01-02", BARS)
    assert "--allowedTools" in captured["argv"]
    assert "WebSearch,WebFetch" in captured["argv"]
    assert "stream-json" in captured["argv"]
    # 使ったツールの行が無いので、許可したが使わなかったと記録する
    assert rec["search"] == "allowed_unused"


def test_claude_command_wraps_cmd_shim(monkeypatch):
    # Windows の claude は .CMD のため、cmd /c 経由で起動する(直接起動すると FileNotFoundError)
    monkeypatch.setattr(claude_predict.shutil, "which", lambda name: r"E:\bin\claude.CMD")
    assert claude_predict.claude_command() == ["cmd", "/c", r"E:\bin\claude.CMD"]


def test_claude_command_plain_executable(monkeypatch):
    monkeypatch.setattr(claude_predict.shutil, "which", lambda name: "/usr/bin/claude")
    assert claude_predict.claude_command() == ["/usr/bin/claude"]


def test_claude_command_missing_raises(monkeypatch):
    monkeypatch.setattr(claude_predict.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError):
        claude_predict.claude_command()


def _load_daily():
    # 定期の入口を読み込む(テストから AI は呼ばない)
    return _load("claude_arm_daily", "scripts/ops/claude_arm_daily.py")


def test_next_entry_day_skips_weekend():
    import datetime as dt

    daily = _load_daily()
    assert daily.next_entry_day(dt.date(2026, 12, 4)) == "2026-12-07"  # 金 -> 月
    assert daily.next_entry_day(dt.date(2026, 12, 6)) == "2026-12-07"  # 日 -> 月
    assert daily.next_entry_day(dt.date(2026, 12, 7)) == "2026-12-08"  # 月 -> 火


def test_already_recorded_detects_same_symbol_and_day(tmp_path):
    daily = _load_daily()
    path = tmp_path / "p.jsonl"
    path.write_text('{"symbol": "SPY", "day": "2026-12-09"}\n', encoding="utf-8")
    assert daily.already_recorded(path, "SPY", "2026-12-09")
    assert not daily.already_recorded(path, "SPY", "2026-12-10")
    assert not daily.already_recorded(path, "QQQ", "2026-12-09")
    assert not daily.already_recorded(tmp_path / "none.jsonl", "SPY", "2026-12-09")


def test_duplicate_symbol_day_is_rejected(tmp_path, monkeypatch):
    # 同じ銘柄・同じ日を二重に数えないため、2回目の記録は拒む
    out = tmp_path / "p.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    claude_predict.predict_and_record(
        "SPY", "2030-01-02", BARS, lambda p: _no_tool('{"direction": "up", "reason": "a"}')
    )
    with pytest.raises(ValueError):
        claude_predict.predict_and_record(
            "SPY", "2030-01-02", BARS, lambda p: _no_tool('{"direction": "down", "reason": "b"}')
        )
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1


def test_no_history_before_day_does_not_call_model(tmp_path, monkeypatch):
    # 建てる日より前の日足がなければ、モデルを呼ばずに止める
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", tmp_path / "p.jsonl")

    def boom(prompt):
        raise AssertionError("モデルを呼んではいけない")

    with pytest.raises(ValueError):
        claude_predict.predict_and_record("SPY", "2000-01-01", BARS, boom)


def test_next_entry_day_skips_nyse_holiday():
    import datetime as dt

    daily = _load_daily()
    # 2026-12-24(木)の次は、2026-12-25(クリスマス休場)を飛ばして 12-28(月)
    assert daily.next_entry_day(dt.date(2026, 12, 24)) == "2026-12-28"


def test_refresh_failure_returns_reason(monkeypatch):
    # 取り込みが失敗した時は理由を返し、予想を止められることを確かめる
    daily = _load_daily()

    def boom(*args, **kwargs):
        raise daily.subprocess.TimeoutExpired(cmd="x", timeout=600)

    monkeypatch.setattr(daily.subprocess, "run", boom)
    ok, reason = daily.refresh_bars()
    assert ok is False
    assert "600秒" in reason


def test_already_recorded_ignores_partial_last_line(tmp_path):
    # 途中で切れた最後の行があっても、既存の記録の確認が止まらないことを確かめる
    daily = _load_daily()
    path = tmp_path / "p.jsonl"
    path.write_bytes(b'{"symbol": "SPY", "day": "2026-12-09"}\n{"symbol": "QQ')
    assert daily.already_recorded(path, "SPY", "2026-12-09")
    assert not daily.already_recorded(path, "SPY", "2026-12-10")


def test_record_keeps_prompt_hash_and_raw_answer(tmp_path, monkeypatch):
    # 後で予想を検算できるよう、依頼文の指紋と答えの原文が記録に残ることを確かめる
    import hashlib
    import json

    out = tmp_path / "p.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    # 建てる日は未来の日にして、記録時刻の検査を通す(今日の日付に依存させない)
    bars = {
        "2029-12-29": {"open": 100.0, "close": 101.0},
        "2029-12-31": {"open": 101.0, "close": 102.0},
    }
    prompts = []

    def fake(prompt, model=None):
        prompts.append(prompt)
        return _no_tool('{"direction": "up", "reason": "テスト"}')

    rec = claude_predict.predict_and_record("SPY", "2030-01-02", bars, call_model=fake)
    assert rec["prompt_sha256"] == hashlib.sha256(prompts[0].encode("utf-8")).hexdigest()
    assert rec["raw_answer"] == '{"direction": "up", "reason": "テスト"}'
    assert rec["model_alias"] == "haiku"
    saved = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert saved["prompt_sha256"] == rec["prompt_sha256"]


# {
#   "責務": {
#     "test_parse_stream_and_search_label": "stream-json の答えと使ったツールを読み、記録表示を作る"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_parse_stream_and_search_label():
    events = [
        '{"type":"system","subtype":"init"}',
        '{"type":"assistant","message":{"content":[{"type":"tool_use","name":"WebSearch","input":{}}]}}',
        '{"type":"assistant","message":{"content":[{"type":"text","text":"途中"}]}}',
        '{"type":"result","subtype":"success","is_error":false,"result":"最後の答え"}',
    ]
    reply = claude_predict.parse_stream(chr(10).join(events))
    assert reply.text == "最後の答え"
    assert reply.tools == ("WebSearch",)
    assert claude_predict.search_label(reply.tools) == "used:WebSearch"
    assert claude_predict.search_label(()) == "allowed_unused"
    # 依頼関数が文字列だけを返した場合は、使用0ではなく観測できないと記録する
    assert claude_predict.search_label(None) == "unobserved"


# {
#   "責務": {"test_parse_stream_refuses_error": "失敗の結果や結果の無い出力を記録せず止める"},
#   "引数": {},
#   "戻り値": []
# }
def test_parse_stream_refuses_error_and_missing_result():
    with pytest.raises(RuntimeError):
        claude_predict.parse_stream('{"type":"result","is_error":true,"result":"認証が切れた"}')
    with pytest.raises(RuntimeError):
        claude_predict.parse_stream('{"type":"system","subtype":"init"}')


NOW = datetime(2026, 12, 7, 22, 0, 0, tzinfo=UTC)


# {
#   "責務": {"_searched": "検索ツールを使った答えの偽物を作る"},
#   "引数": {"body": "答えのJSON本文"},
#   "戻り値": {"reply": "WebSearch を使った Reply"}
# }
def _searched(body: str):
    return claude_predict.Reply(body, ("WebSearch",))


# {
#   "責務": {"test_source_after_cutoff_is_not_recorded": "cutoffより後の公開時刻は記録しない"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_source_after_cutoff_is_not_recorded(tmp_path, monkeypatch):
    out = tmp_path / "pred.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    body = (
        '{"direction": "up", "reason": "x", '
        '"source_time": ["2026-12-07T10:00:00Z", "2026-12-07T22:00:01Z"]}'
    )
    with pytest.raises(ValueError):
        claude_predict.predict_and_record(
            "SPY", "2030-01-02", BARS, lambda p: _searched(body), now=NOW
        )
    assert not out.exists()


# {
#   "責務": {"test_sources_before_cutoff_are_recorded": "cutoff以前なら記録し、sourcesを残す"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_sources_before_cutoff_are_recorded(tmp_path, monkeypatch):
    out = tmp_path / "pred.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    body = (
        '{"direction": "down", "reason": "x", '
        '"source_time": ["2026-12-07T10:00:00Z", "2026-12-07T22:00:00+00:00"]}'
    )
    rec = claude_predict.predict_and_record(
        "SPY", "2030-01-02", BARS, lambda p: _searched(body), now=NOW
    )
    assert rec["cutoff"] == rec["made_at"] == "2026-12-07T22:00:00Z"
    assert rec["sources"] == ["2026-12-07T10:00:00Z", "2026-12-07T22:00:00Z"]
    assert rec["search"] == "used:WebSearch"
    assert out.exists()


# {
#   "責務": {"test_missing_source_time_not_recorded": "検索ありで公開時刻が無ければ記録しない"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_missing_source_time_not_recorded(tmp_path, monkeypatch):
    out = tmp_path / "pred.jsonl"
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", out)
    body = '{"direction": "up", "reason": "x"}'
    # 検索を使った、使用を観測できない、使用したのに空の一覧、の3通りとも拒否する
    for reply in (
        _searched(body),
        body,
        _searched('{"direction": "up", "reason": "x", "source_time": []}'),
    ):
        with pytest.raises(ValueError):
            claude_predict.predict_and_record(
                "SPY", "2030-01-02", BARS, lambda p, r=reply: r, now=NOW
            )
    assert not out.exists()


# {
#   "責務": {"test_unparseable_source_time_is_not_recorded": "読めない公開時刻は記録しない"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_unparseable_source_time_is_not_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", tmp_path / "pred.jsonl")
    for bad in ('"昨日"', '"2026-12-07"', '"2026-12-07T10:00:00"', "5"):
        body = '{"direction": "up", "reason": "x", "source_time": [' + bad + "]}"
        with pytest.raises(ValueError):
            claude_predict.predict_and_record(
                "SPY", "2030-01-02", BARS, lambda p, b=body: _searched(b), now=NOW
            )


# {
#   "責務": {"test_prompt_contains_cutoff": "依頼文にcutoffと先読み禁止が入る"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_prompt_contains_cutoff(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", tmp_path / "pred.jsonl")
    prompts = []

    def fake(prompt):
        prompts.append(prompt)
        return _no_tool('{"direction": "up", "reason": "x", "source_time": []}')

    rec = claude_predict.predict_and_record("SPY", "2030-01-02", BARS, fake, now=NOW)
    assert "2026-12-07T22:00:00Z" in prompts[0]
    assert "より後に公開された情報" in prompts[0]
    assert "source_time" in prompts[0]
    assert rec["cutoff"] == "2026-12-07T22:00:00Z"


# {
#   "責務": {"test_search_disabled_still_works": "検索なし設定は従来どおり記録する"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_search_disabled_still_works(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_predict, "SEARCH_ALLOWED", False)
    monkeypatch.setattr(claude_predict.claude_arm, "PREDICTIONS", tmp_path / "pred.jsonl")
    prompts = []

    def fake(prompt):
        prompts.append(prompt)
        return '{"direction": "up", "reason": "x"}'

    rec = claude_predict.predict_and_record("SPY", "2030-01-02", BARS, fake, now=NOW)
    assert rec["search"] == "none"
    assert rec["sources"] == []
    assert "ほかの情報は使わないでください" in prompts[0]
