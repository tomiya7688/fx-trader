# 常駐の仮想運用(引数なしの run-virtual)の、版の固定と二重処理の防止の検査。データはすべて合成です。
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

import fx_trader.runtime.app as app
import fx_trader.runtime.resident as resident
from fx_trader.cli import build_parser, main
from fx_trader.services.registry import load_registry
from fx_trader.status.store import StatusStore

ROOT = Path(__file__).parent.parent.parent
NOW = 1_700_000_000_000


def planned(version, source="gmo_fx"):
    return SimpleNamespace(version=version, source=source)


def fake_plan(monkeypatch, items):
    seen = []

    def plan(store, root, config, symbols, day, history):
        seen.append(day)
        return SimpleNamespace(accounts={"judge": tuple(items)})

    monkeypatch.setattr(resident, "day_plan", plan)
    monkeypatch.setattr(resident, "open_market_readonly", lambda path: nullcontext(object()))
    monkeypatch.setattr(resident, "_history", lambda path: [])
    return seen


def pinned(tmp_path, now_ms=NOW):
    return resident.pinned_versions(
        tmp_path / "virtual_versions.json",
        db_path=tmp_path / "fx.sqlite3",
        paper_db_path=tmp_path / "paper.sqlite",
        models_root=tmp_path / "models",
        predict_config=None,
        symbols=(),
        now_ms=now_ms,
    )


def test_the_judge_versions_are_pinned_once_and_never_reselected(tmp_path, monkeypatch):
    fake_plan(monkeypatch, [planned("a"), planned("b")])
    assert pinned(tmp_path) == ["a", "b"]
    fake_plan(monkeypatch, [planned("c")])
    # 版が変わると昇格の期間が始めからになるので、次の日も同じ版を使います
    assert pinned(tmp_path, NOW + 86_400_000 * 3) == ["a", "b"]


def test_only_the_source_with_the_most_versions_is_used(tmp_path, monkeypatch):
    fake_plan(monkeypatch, [planned("x", "gmo_crypto"), planned("a"), planned("b")])
    assert pinned(tmp_path) == ["a", "b"]


def test_nothing_is_pinned_while_the_judge_account_has_no_version(tmp_path, monkeypatch):
    fake_plan(monkeypatch, [])
    assert pinned(tmp_path) == []
    assert not (tmp_path / "virtual_versions.json").exists()


def test_a_broken_pin_file_is_an_error_not_a_new_selection(tmp_path, monkeypatch):
    fake_plan(monkeypatch, [planned("a")])
    (tmp_path / "virtual_versions.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        pinned(tmp_path)


def test_the_resident_list_runs_the_virtual_operation_exactly_once():
    services = load_registry(ROOT / "config" / "services.toml")
    found = [item for item in services if item.args[0] == "run-virtual"]
    assert len(found) == 1
    assert found[0].freshness == ()
    assert build_parser().parse_args(list(found[0].args)).versions == []


def test_run_virtual_without_a_version_waits_then_runs_the_pinned_ones(tmp_path, monkeypatch):
    text = (ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    config = tmp_path / "config.toml"
    config.write_text(text.replace('"data/fx_trader.sqlite3"', json.dumps(db)), encoding="utf-8")
    answers = [[], ["a"]]
    waits, seen = [], {}
    monkeypatch.setattr(resident, "pinned_versions", lambda path, **kwargs: answers.pop(0))
    monkeypatch.setattr("fx_trader.paper.runner.limit_resources", lambda: None)
    monkeypatch.setattr(app, "run_virtual", lambda **kwargs: seen.update(kwargs) or 0)
    code = main(["--config", str(config), "run-virtual"], now_ms=NOW, sleep=waits.append)
    assert code == 0
    assert waits and seen["versions"] == ["a"]


def test_a_request_is_claimed_by_only_one_connection(tmp_path):
    path = tmp_path / "status.sqlite3"
    with StatusStore(path) as first, StatusStore(path) as second:
        first.add_request("approve", {"scope": "USD_JPY"}, NOW)
        claimed = first.claim(NOW) + second.claim(NOW)
    assert len(claimed) == 1
