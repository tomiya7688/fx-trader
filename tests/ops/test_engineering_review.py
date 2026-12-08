"""エンジニアリング分析のまとめ測定が、失敗を落とさず、前回との違いを出すことを確かめます。"""

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOW = dt.datetime(2026, 12, 8, 9, 0, tzinfo=dt.UTC)


def _tool():
    spec = importlib.util.spec_from_file_location(
        "engineering_review", ROOT / "scripts" / "ops" / "engineering_review.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _status(tmp_path: Path, ran_at: str, alerts: list) -> None:
    path = tmp_path / "results" / "ops" / "daily_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"ran_at": ran_at, "alerts": alerts}), encoding="utf-8")


def test_run_check_reports_exit_code_and_last_lines(tmp_path):
    mod = _tool()
    code = "print('一'); print('二'); print('三'); print('四'); raise SystemExit(3)"
    got = mod.run_check(tmp_path, (sys.executable, "-c", code))
    assert got == {"ok": False, "exit": 3, "detail": ["二", "三", "四"]}


def test_run_check_missing_command_is_a_failure(tmp_path):
    got = _tool().run_check(tmp_path, ("fx_trader_no_such_command",))
    assert got["ok"] is False
    assert got["exit"] is None


def test_daily_status_without_file_is_a_failure(tmp_path):
    assert _tool().daily_status(tmp_path, NOW)["ok"] is False


def test_daily_status_fresh_and_quiet_is_ok(tmp_path):
    _status(tmp_path, "2026-12-08T00:00:00+00:00", [])
    assert _tool().daily_status(tmp_path, NOW)["ok"] is True


def test_daily_status_old_or_alerting_is_a_failure(tmp_path):
    mod = _tool()
    _status(tmp_path, "2026-12-06T00:00:00+00:00", [])
    assert mod.daily_status(tmp_path, NOW)["ok"] is False
    _status(tmp_path, "2026-12-08T00:00:00+00:00", ["記録の控えの確認: failed"])
    got = mod.daily_status(tmp_path, NOW)
    assert got["ok"] is False
    assert "記録の控えの確認: failed" in got["detail"]


def test_changes_lists_only_flipped_and_new_failures():
    mod = _tool()
    before = {"a": {"ok": True}, "b": {"ok": False}, "c": {"ok": False}}
    after = {"a": {"ok": False}, "b": {"ok": True}, "c": {"ok": False}, "d": {"ok": False}}
    assert mod.changes(before, after) == {"悪化": ["a", "d"], "改善": ["b"]}


def test_daily_status_from_the_future_is_a_failure(tmp_path):
    _status(tmp_path, "2026-12-09T00:00:00+00:00", [])
    assert _tool().daily_status(tmp_path, NOW)["ok"] is False


def test_broken_previous_report_is_treated_as_first_run(tmp_path, monkeypatch):
    mod = _tool()
    monkeypatch.setattr(mod, "CHECKS", {})
    _status(tmp_path, dt.datetime.now(dt.UTC).isoformat(), [])
    out = tmp_path / "results" / "ops" / "engineering_review.json"
    for broken in ('{"items": null}', '{"items": {"a": 1}}', "[]", "{"):
        out.write_text(broken, encoding="utf-8")
        assert mod.main(["--root", str(tmp_path)]) == 0


def test_main_writes_report_and_exits_nonzero_on_failure(tmp_path, monkeypatch, capsys):
    mod = _tool()
    monkeypatch.setattr(mod, "CHECKS", {"通る": ("-c", "pass"), "落ちる": ("-c", "exit(1)")})
    _status(tmp_path, dt.datetime.now(dt.UTC).isoformat(), [])
    assert mod.main(["--root", str(tmp_path)]) == 1
    out = tmp_path / "results" / "ops" / "engineering_review.json"
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["items"]["通る"]["ok"] is True
    assert body["items"]["落ちる"]["ok"] is False
    # 2回目は前回との違いが空になります。
    mod.main(["--root", str(tmp_path)])
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["changes"] == {"悪化": [], "改善": []}
    assert "落ちる" in capsys.readouterr().out
