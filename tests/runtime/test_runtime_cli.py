import json
from pathlib import Path

import pytest

import fx_trader.runtime.app as app
from fx_trader.cli import main
from fx_trader.locks import single_instance

DEFAULT = Path(__file__).parent.parent.parent / "config" / "default.toml"
NOW = 1_700_000_000_000


@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    path = tmp_path / "config.toml"
    path.write_text(text.replace('"data/fx_trader.sqlite3"', json.dumps(db)), encoding="utf-8")
    return path


def test_a_second_run_virtual_exits_with_2(config_path):
    with single_instance(config_path.parent / "data" / "runtime.lock"):
        code = main(["--config", str(config_path), "run-virtual", "--version", "v1"], now_ms=NOW)
    assert code == 2


def test_run_virtual_passes_the_settings_to_the_runner(config_path, monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(app, "run_virtual", fake)
    code = main(
        ["--config", str(config_path), "run-virtual", "--version", "a", "--version", "b"],
        now_ms=NOW,
        sleep=lambda seconds: None,
    )
    assert code == 0
    assert seen["versions"] == ["a", "b"]
    assert seen["db_path"] == config_path.parent / "data" / "fx.sqlite3"
    assert seen["status_path"] == config_path.parent / "data" / "status.sqlite3"
    assert seen["models_root"] == config_path.parent / "data" / "models"
    assert seen["paper_db_path"] == Path("data/paper.sqlite")
    assert seen["clock"]() == NOW
    # 実際の業者へ注文を送る設定は、このコマンドにはない
    assert not any("live" in name or "real" in name for name in seen)


def test_run_virtual_requires_a_version(config_path):
    with pytest.raises(SystemExit):
        main(["--config", str(config_path), "run-virtual"], now_ms=NOW)


def test_run_virtual_reads_the_accounts_file_and_passes_the_specs(
    config_path, monkeypatch, tmp_path
):
    seen = {}
    monkeypatch.setattr(app, "run_virtual", lambda **kwargs: seen.update(kwargs) or 0)
    accounts = tmp_path / "accounts.toml"
    accounts.write_text(
        "[[account]]\nid = 'main'\n[[account]]\nid = 'trend-01'\npolicy = 'external'\n"
        "initial_cash = 50000\n",
        encoding="utf-8",
    )
    code = main(
        [
            "--config",
            str(config_path),
            "run-virtual",
            "--version",
            "a",
            "--accounts",
            str(accounts),
        ],
        now_ms=NOW,
        sleep=lambda seconds: None,
    )
    assert code == 0
    assert [(item.account_id, item.policy) for item in seen["accounts"]] == [
        ("main", "model"),
        ("trend-01", "external"),
    ]
    assert not any("live" in name or "real" in name for name in seen)


def test_run_virtual_without_the_flag_uses_the_default_file_only_if_it_exists(
    config_path, monkeypatch, tmp_path
):
    seen = {}
    monkeypatch.setattr(app, "run_virtual", lambda **kwargs: seen.update(kwargs) or 0)
    predict = str(DEFAULT.parent / "predict.toml")
    modes = str(DEFAULT.parent / "modes.toml")
    argv = ["--config", str(config_path), "--predict-config", predict]
    argv += ["run-virtual", "--version", "a", "--modes-config", modes]
    # 既定のファイルがなければ、口座の指定なし(mainの1口座)
    monkeypatch.chdir(tmp_path)
    assert main(argv, now_ms=NOW, sleep=lambda seconds: None) == 0
    assert seen["accounts"] is None
    # 出荷した既定のファイルは、mainの1口座
    monkeypatch.chdir(DEFAULT.parent.parent)
    assert main(argv, now_ms=NOW, sleep=lambda seconds: None) == 0
    assert [item.account_id for item in seen["accounts"]] == ["main"]


def test_run_virtual_with_a_missing_or_broken_accounts_file_fails(config_path, tmp_path, capsys):
    argv = ["--config", str(config_path), "run-virtual", "--version", "a", "--accounts"]
    assert main([*argv, str(tmp_path / "missing.toml")], now_ms=NOW) == 1
    broken = tmp_path / "broken.toml"
    broken.write_text("[[account]]\nid = 'Bad Id'\n", encoding="utf-8")
    assert main([*argv, str(broken)], now_ms=NOW) == 1
    assert "識別子" in capsys.readouterr().err
