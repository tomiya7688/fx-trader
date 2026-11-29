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
    assert seen["clock"]() == NOW
    # 実際の業者へ注文を送る設定は、このコマンドにはない
    assert not any("live" in name or "real" in name for name in seen)


def test_run_virtual_requires_a_version(config_path):
    with pytest.raises(SystemExit):
        main(["--config", str(config_path), "run-virtual"], now_ms=NOW)
