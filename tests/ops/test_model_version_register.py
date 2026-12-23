"""登録の道具が、実行中の模型から台帳の版IDを作り、判定と同じIDで登録することを確かめます。

合成データと一時フォルダだけを使い、価格データは読みません。
"""

import importlib.util
import json
from pathlib import Path

from fx_trader.ledger.records import ModeChange
from fx_trader.modes.promotion_ledger import ledger_version_of
from fx_trader.modes.state import make_reason

ROOT = Path(__file__).resolve().parents[2]
NOW_MS = 1_800_000_000_000
SYMBOL = "USDJPY"
NAME = "ma_h60_20261201"


def _register():
    spec = importlib.util.spec_from_file_location(
        "promotion_register", ROOT / "scripts" / "ops" / "promotion_register.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"_write_model": "保存先に、版の情報(meta.json)だけを持つ模型のフォルダを作る"},
#   "引数": {"root": "模型の保存先", "name": "版の名前", "symbol": "銘柄"},
#   "戻り値": {"meta": "書いた情報の辞書"}
# }
def _write_model(root: Path, name: str, symbol: str = SYMBOL) -> dict:
    meta = {
        "symbol": symbol,
        "source": "gmo",
        "horizon_min": 60,
        "step_min": 5,
        "method": "ma",
        "decision": "threshold",
        "feature_groups": ["price"],
        "features": ["ret1"],
        "macro": [],
        "config": {"threshold": 0.55},
        "others": [],
        "trading_venue": "gmo",
        "train_period": {"start_ms": 1, "end_ms": 2},
        "scores": {"acc": 0.5},
        "input": {"source": "gmo", "symbol": symbol, "others": {}, "spread_tables": {}},
    }
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


# {
#   "責務": {"_cli": "登録の道具を一時フォルダの台帳で実行する"},
#   "引数": {"tmp_path": "一時フォルダ", "argv": "コマンドの引数"},
#   "戻り値": {"code": "終了コード"}
# }
def _cli(tmp_path, argv):
    ledger = tmp_path / "promotion" / "ledger.jsonl"
    return _register().run(["--ledger", str(ledger), *argv], now_ms=NOW_MS)


def test_version_from_a_model_registers_the_id_the_judge_uses(tmp_path, capsys):
    root = tmp_path / "models"
    meta = _write_model(root, NAME)
    code = _cli(
        tmp_path,
        ["version", "--symbol", SYMBOL, "--model", NAME, "--models-root", str(root)],
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == ledger_version_of(meta)


def test_version_from_a_model_for_another_symbol_is_an_input_error(tmp_path, capsys):
    root = tmp_path / "models"
    _write_model(root, NAME, symbol="EURUSD")
    code = _cli(
        tmp_path,
        ["version", "--symbol", SYMBOL, "--model", NAME, "--models-root", str(root)],
    )
    assert code == 2
    assert "銘柄" in capsys.readouterr().err


def test_model_prints_the_id_of_the_running_model(tmp_path, capsys, monkeypatch):
    mod = _register()
    root = tmp_path / "models"
    meta = _write_model(root, NAME)
    change = ModeChange(NOW_MS, "all", "evaluation", make_reason("model", [f"{NAME}|same"]))
    monkeypatch.setattr(mod, "load_mode_changes", lambda db: [change])
    code = mod.run(
        [
            "--ledger",
            str(tmp_path / "ledger.jsonl"),
            "model",
            "--db",
            str(tmp_path / "db.sqlite"),
            "--account",
            "main",
            "--symbol",
            SYMBOL,
            "--models-root",
            str(root),
        ],
        now_ms=NOW_MS,
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == ledger_version_of(meta)


def test_model_without_a_fixed_version_is_an_input_error(tmp_path, capsys, monkeypatch):
    mod = _register()
    monkeypatch.setattr(mod, "load_mode_changes", lambda db: [])
    code = mod.run(
        [
            "--ledger",
            str(tmp_path / "ledger.jsonl"),
            "model",
            "--db",
            str(tmp_path / "db.sqlite"),
            "--symbol",
            SYMBOL,
            "--models-root",
            str(tmp_path / "models"),
        ],
        now_ms=NOW_MS,
    )
    assert code == 2
    assert capsys.readouterr().out == ""
