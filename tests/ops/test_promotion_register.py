"""昇格の登録の道具が、台帳へ正しく登録し、確認期間の規則を守ることを確かめます。

合成データと一時フォルダだけを使い、価格データは読みません。
"""

import importlib.util
import json
from pathlib import Path

import pytest

from fx_trader.modes.promotion_ledger import HoldoutSpent, PromotionLedger
from fx_trader.modes.rules import day_of

ROOT = Path(__file__).resolve().parents[2]
NOW_MS = 1_800_000_000_000  # 合成の現在時刻(エポックミリ秒)
TODAY = day_of(NOW_MS)
CONTENT = {"symbol": "USDJPY", "method": "ma", "params": {"n": 5}, "cost": "canonical"}


def _register():
    spec = importlib.util.spec_from_file_location(
        "promotion_register", ROOT / "scripts" / "ops" / "promotion_register.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"_cli": "道具を、台帳の場所とコマンドを付けて実行する"},
#   "引数": {"tmp_path": "一時の置き場", "argv": "コマンドの引数", "now": "現在時刻(ミリ秒)"},
#   "戻り値": {"code": "終了コード"}
# }
def _cli(tmp_path, argv, now=NOW_MS):
    ledger = tmp_path / "promotion" / "ledger.jsonl"
    return _register().run(["--ledger", str(ledger), *argv], now_ms=now)


# {
#   "責務": {"_content_file": "合成の設計の内容をJSONファイルに書く"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": {"path": "書いたファイル"}
# }
def _content_file(tmp_path):
    path = tmp_path / "design.json"
    path.write_text(json.dumps(CONTENT), encoding="utf-8")
    return path


# {
#   "責務": {"_version": "版を登録し、版IDを返す(表示を取り出す)"},
#   "引数": {"tmp_path": "一時の置き場", "capsys": "標準出力の取得"},
#   "戻り値": {"version": "版ID"}
# }
def _version(tmp_path, capsys):
    assert (
        _cli(
            tmp_path,
            ["version", "--symbol", "USDJPY", "--content-file", str(_content_file(tmp_path))],
        )
        == 0
    )
    return capsys.readouterr().out.strip()


def test_default_ledger_follows_db_path_parent():
    register = _register()
    assert register.default_ledger_path(register.CONFIG) == ROOT / "data" / "promotion_ledger.jsonl"


def test_version_and_trial_are_registered(tmp_path, capsys):
    version = _version(tmp_path, capsys)
    assert len(version) == 16
    assert (
        _cli(tmp_path, ["trial", "--key", "USDJPY/H1/ma", "--version", version, "--sharpe", "0.4"])
        == 0
    )
    assert (
        _cli(tmp_path, ["trial", "--key", "USDJPY/H1/ma2", "--version", version, "--sharpe", "0.1"])
        == 0
    )
    records = PromotionLedger(tmp_path / "promotion" / "ledger.jsonl").read()
    assert [r["kind"] for r in records] == ["version", "trial", "trial"]


def test_trial_without_version_is_rejected(tmp_path):
    code = _cli(tmp_path, ["trial", "--key", "k", "--version", "0" * 16, "--sharpe", "0.4"])
    assert code == 1


def test_non_finite_sharpe_is_an_input_error(tmp_path, capsys):
    version = _version(tmp_path, capsys)
    code = _cli(tmp_path, ["trial", "--key", "k", "--version", version, "--sharpe", "nan"])
    assert code == 2


def test_holdout_starting_today_or_earlier_is_refused(tmp_path, capsys):
    version = _version(tmp_path, capsys)
    base = ["holdout", "--symbol", "USDJPY", "--version", version, "--period", "h1"]
    assert _cli(tmp_path, [*base, "--first-day", str(TODAY), "--last-day", str(TODAY + 5)]) == 2
    assert _cli(tmp_path, [*base, "--first-day", str(TODAY - 3), "--last-day", str(TODAY + 5)]) == 2
    records = PromotionLedger(tmp_path / "promotion" / "ledger.jsonl").read()
    assert all(r["kind"] != "holdout" for r in records)


def test_holdout_from_tomorrow_is_registered(tmp_path, capsys):
    version = _version(tmp_path, capsys)
    code = _cli(
        tmp_path,
        [
            "holdout",
            "--symbol",
            "USDJPY",
            "--version",
            version,
            "--period",
            "h1",
            "--first-day",
            str(TODAY + 1),
            "--last-day",
            str(TODAY + 2),
        ],
    )
    assert code == 0
    records = PromotionLedger(tmp_path / "promotion" / "ledger.jsonl").read()
    assert records[-1]["kind"] == "holdout" and records[-1]["first_day"] == TODAY + 1


def test_used_holdout_cannot_be_claimed_again_after_reregistration(tmp_path, capsys):
    version = _version(tmp_path, capsys)
    holdout = [
        "holdout",
        "--symbol",
        "USDJPY",
        "--version",
        version,
        "--period",
        "h1",
        "--first-day",
        str(TODAY + 1),
        "--last-day",
        str(TODAY + 2),
    ]
    assert _cli(tmp_path, holdout) == 0
    ledger = PromotionLedger(tmp_path / "promotion" / "ledger.jsonl")
    ledger.claim_holdout("USDJPY", version, "h1", today=TODAY + 3)
    # 台帳の既存の動き: 同じ内容の再登録は追記せず成功し、使用済みの期間は再び使えない
    assert _cli(tmp_path, holdout) == 0
    records = ledger.read()
    assert sum(1 for r in records if r["kind"] == "holdout") == 1
    with pytest.raises(HoldoutSpent):
        ledger.claim_holdout("USDJPY", version, "h1", today=TODAY + 4)


def test_list_prints_today_and_records(tmp_path, capsys):
    version = _version(tmp_path, capsys)
    capsys.readouterr()
    assert _cli(tmp_path, ["list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"今日の取引日の番号: {TODAY}"
    assert out[1].startswith(f"版 {version}")
