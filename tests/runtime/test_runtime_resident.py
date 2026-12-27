# 常駐の仮想運用(引数なしの run-virtual)の、版の固定と二重処理の防止の検査。データはすべて合成です。
import json
import sqlite3
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from runtime_data import SOURCE, START, SYMBOL, config, target

import fx_trader.runtime.app as app
import fx_trader.runtime.resident as resident
from fx_trader.cli import build_parser, main
from fx_trader.ledger.journal import load
from fx_trader.ledger.records import Fill, ModeChange, Trade
from fx_trader.runtime.runtime import Providers, Runtime
from fx_trader.services.registry import load_registry
from fx_trader.status.operations import submit_operation, trader_alive
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store
from fx_trader.trading.virtual import jpy_only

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


def cli_config(tmp_path):
    text = (ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    config = tmp_path / "config.toml"
    config.write_text(text.replace('"data/fx_trader.sqlite3"', json.dumps(db)), encoding="utf-8")
    return config


# {
#   "責務": {"test_run_virtual_without_a_version_starts_at_once": "版が無くても待たずに運転へ進む"},
#   "処理": ["版の探索を偽にして、引数なしの run-virtual が渡す値を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_run_virtual_without_a_version_starts_at_once(tmp_path, monkeypatch):
    answers = [[], ["a"]]
    waits, seen = [], {}
    monkeypatch.setattr(resident, "pinned_versions", lambda path, **kwargs: answers.pop(0))
    monkeypatch.setattr("fx_trader.paper.runner.limit_resources", lambda: None)
    monkeypatch.setattr(app, "run_virtual", lambda **kwargs: seen.update(kwargs) or 0)
    argv = ["--config", str(cli_config(tmp_path)), "run-virtual"]
    assert main(argv, now_ms=NOW, sleep=waits.append) == 0
    assert not waits and seen["versions"] == []
    assert seen["idle_symbols"]
    assert seen["find_versions"]() == ["a"]


# {
#   "責務": {"run_idle": "版の無い運転を偽の時計で動かし、版が決まったら作り直すところまで進める"},
#   "処理": [
#     "最初の待ちで画面の依頼を作り、版の探索は指定の答えを順に返す",
#     "版のある運転は、対象と運転を偽にして記録する"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え", "answers": "探索の答え"},
#   "戻り値": {"seen": "依頼の結果、状態、作り直した運転"}
# }
def run_idle(tmp_path, monkeypatch, answers):
    status_path = tmp_path / "status.sqlite3"
    db_path = tmp_path / "fx.sqlite3"
    now = [START]
    seen = {"results": [], "requests": []}
    real_loop = app.run_loop

    def submit():
        with Store(db_path) as ledger, StatusStore(status_path) as status:
            seen["alive"] = trader_alive(status, now[0])
            for kind, scope in (("approve", "all"), ("approve", SYMBOL), ("emergency_stop", None)):
                result = submit_operation(ledger, status, kind, now[0], scope=scope)
                seen["results"].append(result)
                seen["requests"].append(result.request_id)
            status.add_request("evaluation_stop", {}, now[0])

    def sleep(seconds):
        if not seen["results"]:
            submit()
        now[0] += 5_000
        time.sleep(0.001)
        assert now[0] < START + 3_600_000, "版が取り込まれません"

    def loop(runtime, *args, **kwargs):
        if not runtime.targets:
            return real_loop(runtime, *args, **kwargs)
        seen["runtime"] = runtime
        return 0

    def find():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(app, "targets_from_versions", lambda root, versions: [target()])
    monkeypatch.setattr(app, "ledger_ids_from_versions", lambda root, versions: {})
    monkeypatch.setattr(app, "run_loop", loop)
    cfg = config()
    code = app.run_virtual(
        db_path=db_path,
        status_path=status_path,
        models_root=tmp_path / "models",
        versions=[],
        clock=lambda: now[0],
        sleep=sleep,
        predict_config=cfg.predict,
        modes_config=cfg.modes,
        fx_holidays=cfg.fx_holidays,
        idle_symbols=((SOURCE, SYMBOL),),
        find_versions=find,
    )
    assert code == 0
    with Store(db_path) as ledger, StatusStore(status_path) as status:
        found = {item.id: item for item in status.requests()}
        seen["states"] = [found[item] for item in seen["requests"]]
        seen["trades"] = load(ledger, Trade) + load(ledger, Fill)
        seen["modes"] = load(ledger, ModeChange)
        seen["snapshot"] = status.snapshot()[1]
    return seen


# {
#   "責務": {"test_without_versions": "版が無くても依頼を処理し、版が決まったら取り込む"},
#   "処理": ["探索の失敗と空の答えの後に版を返し、依頼の結果と作り直した運転を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_without_versions_requests_are_served_and_adopted_ones_are_picked_up(tmp_path, monkeypatch):
    seen = run_idle(tmp_path, monkeypatch, [sqlite3.OperationalError("locked"), [], ["a"]])
    assert seen["alive"]
    assert [result.code for result in seen["results"]] == ["accepted"] * 3
    all_scope, symbol, stop = seen["states"]
    # 全体は版が無い間は緊急停止なので、承認の記録も拒否する(緊急停止は先に解除する)
    assert all_scope.status == "failed" and "緊急停止は先に解除" in all_scope.result
    # 銘柄は基準を見ずに承認を記録する。採用の有無では止めない
    assert symbol.status == "done" and "承認を記録" in symbol.result
    assert stop.status == "done"
    assert seen["trades"] == []
    assert not [item for item in seen["modes"] if item.mode == "practice"]
    assert [item.symbol for item in seen["snapshot"].symbols] == [SYMBOL]
    runtime = seen["runtime"]
    assert [item.version for item in runtime.targets] == [target().version]
    # 版が無い間の緊急停止と評価の停止は、作り直した運転へ引き継ぎます
    assert runtime.trader.emergency
    assert runtime.slots["main"].evaluating is False


# {
#   "責務": {"test_the_reason_is_published": "版が無い理由を異常の一覧に出し、停止の操作で終わる"},
#   "処理": ["最初の待ちで停止の操作を起こし、公開した状態を調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_the_missing_versions_reason_is_published_and_ctrl_c_ends(tmp_path):
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        raise KeyboardInterrupt

    cfg = config()
    code = app.run_virtual(
        db_path=tmp_path / "fx.sqlite3",
        status_path=tmp_path / "status.sqlite3",
        models_root=tmp_path / "models",
        versions=[],
        clock=lambda: START,
        sleep=sleep,
        predict_config=cfg.predict,
        modes_config=cfg.modes,
        fx_holidays=cfg.fx_holidays,
        idle_symbols=((SOURCE, SYMBOL),),
    )
    assert code == 0 and len(waits) == 1
    with StatusStore(tmp_path / "status.sqlite3") as status:
        codes = [alert.code for alert in status.snapshot()[1].alerts]
    assert "no_adopted_versions" in codes


def test_a_request_is_claimed_by_only_one_connection(tmp_path):
    path = tmp_path / "status.sqlite3"
    with StatusStore(path) as first, StatusStore(path) as second:
        first.add_request("approve", {"scope": "USD_JPY"}, NOW)
        claimed = first.claim(NOW) + second.claim(NOW)
    assert len(claimed) == 1


# {
#   "責務": {"test_the_switch_is_clean": "版の取り込みの作り直しが、緊急停止や不一致を作らない"},
#   "処理": ["版が無い間は何も操作せず、版を返して、作り直した運転と記録を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え", "caplog": "ログ"},
#   "戻り値": []
# }
def test_the_switch_to_adopted_versions_is_clean(tmp_path, monkeypatch, caplog):
    seen = {}
    now = [START]
    answers = [["a"]]
    real_loop = app.run_loop

    def loop(runtime, *args, **kwargs):
        if not runtime.targets:
            return real_loop(runtime, *args, **kwargs)
        seen["runtime"] = runtime
        return 0

    def sleep(seconds):
        now[0] += 5_000
        time.sleep(0.001)
        assert now[0] < START + 3_600_000, "版が取り込まれません"

    monkeypatch.setattr(app, "targets_from_versions", lambda root, versions: [target()])
    monkeypatch.setattr(app, "ledger_ids_from_versions", lambda root, versions: {})
    monkeypatch.setattr(app, "run_loop", loop)
    cfg = config()
    app.run_virtual(
        db_path=tmp_path / "fx.sqlite3",
        status_path=tmp_path / "status.sqlite3",
        models_root=tmp_path / "models",
        versions=[],
        clock=lambda: now[0],
        sleep=sleep,
        predict_config=cfg.predict,
        modes_config=cfg.modes,
        fx_holidays=cfg.fx_holidays,
        idle_symbols=((SOURCE, SYMBOL),),
        find_versions=lambda: answers.pop(0),
    )
    assert not seen["runtime"].trader.emergency
    assert "起動時の照合で不一致" not in caplog.text
    with Store(tmp_path / "fx.sqlite3") as ledger:
        assert not [item for item in load(ledger, ModeChange) if item.mode == "emergency"]


# {
#   "責務": {"test_an_idle_runtime_writes_no_judgments": "版が無い間は判定を書かない"},
#   "処理": ["暗号資産の銘柄も対象にして、日の境目を越える2回の tick の前後の記録を比べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_an_idle_runtime_writes_no_mode_judgments(tmp_path):
    cfg = config()
    with Store(tmp_path / "fx.sqlite3") as ledger, StatusStore(tmp_path / "s.sqlite3") as status:
        providers = Providers(None, None, None, None, jpy_only)
        runtime = Runtime(
            ledger, status, cfg, [], providers, source=SOURCE, listed_symbols=[SYMBOL, "BTC_JPY"]
        )
        runtime.start(START)
        before = load(ledger, ModeChange)
        for days in (0, 1, 2, 8, 40):
            runtime.tick(START + days * 86_400_000 + 1)
        assert load(ledger, ModeChange) == before
