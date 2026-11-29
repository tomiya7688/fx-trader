import json
from pathlib import Path

from fx_trader.cli import build_parser, main

ROOT = Path(__file__).parents[2]


def test_parser_has_strategies_command():
    args = build_parser().parse_args(
        ["strategies", "--source", "fxcm", "--symbol", "USD_JPY", "--names", "ma_cross,momentum"]
    )
    assert args.names == ["ma_cross", "momentum"]
    assert args.runs == 1000 and args.record is False and args.horizon == 60
    assert args.from_ledger is False


def test_parser_has_from_ledger_flag():
    args = build_parser().parse_args(
        ["strategies", "--source", "fxcm", "--symbol", "USD_JPY", "--from-ledger"]
    )
    assert args.from_ledger is True


def test_cli_without_prices_fails_without_writing(tmp_path, capsys):
    db = tmp_path / "fx.sqlite3"
    config = tmp_path / "config.toml"
    text = (ROOT / "config" / "default.toml").read_text(encoding="utf-8")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    code = main(
        [
            "--config",
            str(config),
            "--predict-config",
            str(ROOT / "config" / "predict.toml"),
            "strategies",
            "--source",
            "gmo_fx",
            "--symbol",
            "USD_JPY",
            "--horizon",
            "15",
            "--runs",
            "3",
            "--record",
        ]
    )
    assert code == 1
    assert "回せません" in capsys.readouterr().err
