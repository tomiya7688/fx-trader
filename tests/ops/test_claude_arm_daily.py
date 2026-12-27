"""定期の入口 claude_arm_daily が、予想の記録のあとに採点(evaluate)も必ず行うことを確かめます。

採点を手動の evaluate だけに頼ると、定期実行の結果ファイル(claude_arm.json)が古いまま止まるため、
記録済みの日でも、記録した日でも、採点が毎回走ることを確かめます。
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    # 既存のテストと同じく、ファイルパスから直接モジュールを読む
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


claude_arm = _load("claude_arm", "scripts/ops/claude_arm.py")
claude_arm_daily = _load("claude_arm_daily", "scripts/ops/claude_arm_daily.py")


def _prepare(tmp_path, monkeypatch, *, already: bool):
    # 記録先・ログ・日足・予想器・取り込みを、一時フォルダと偽物に替える
    pred = tmp_path / "p.jsonl"
    if already:
        pred.write_text(
            json.dumps({"symbol": "SPY", "day": "2026-12-28", "direction": "up"}) + "\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(claude_arm, "PREDICTIONS", pred)
    monkeypatch.setattr(claude_arm_daily, "LOG", tmp_path / "daily.log")
    monkeypatch.setattr(claude_arm_daily, "refresh_bars", lambda: (True, ""))
    monkeypatch.setattr(claude_arm_daily, "next_entry_day", lambda today: "2026-12-28")
    monkeypatch.setattr(
        claude_arm, "load_daily_bars", lambda symbol, db_path=None: {"2099-01-01": {}}
    )
    fake_predict = types.ModuleType("claude_predict")
    fake_predict.predict_and_record = lambda symbol, day, bars: {
        "direction": "up",
        "symbol": symbol,
        "day": day,
    }
    monkeypatch.setitem(sys.modules, "claude_predict", fake_predict)
    monkeypatch.setitem(sys.modules, "claude_arm", claude_arm)
    calls = []

    def fake_evaluate():
        calls.append("evaluate")
        return {"by_symbol": {"SPY": {"n": 1}}}

    monkeypatch.setattr(claude_arm, "evaluate", fake_evaluate)
    return calls


def test_daily_records_then_evaluates(tmp_path, monkeypatch):
    # 記録済みでない日は、予想を記録した後に採点も行い、終了コード0で戻る
    calls = _prepare(tmp_path, monkeypatch, already=False)
    assert claude_arm_daily.main() == 0
    assert calls == ["evaluate"]


def test_daily_evaluates_even_when_already_recorded(tmp_path, monkeypatch):
    # 記録済みで予想を飛ばした日も、採点は毎回行う(結果ファイルを古いまま残さない)
    calls = _prepare(tmp_path, monkeypatch, already=True)
    assert claude_arm_daily.main() == 0
    assert calls == ["evaluate"]
