# {
#   "責務": {"test_diagnose_cli": "コマンドdiagnoseの引数と、JSONの書き出しを検査する"}
# }
import json

import numpy as np

from fx_trader.cli import build_parser
from fx_trader.predict.diagnose import to_json


# {"責務": {"test_parser": "引数の既定と指定"}}
def test_parser_has_diagnose_command():
    args = build_parser().parse_args(
        ["diagnose", "--source", "fxcm", "--symbol", "USD_JPY", "--horizon", "240"]
    )
    assert args.stage == "all" and args.horizon == 240
    assert args.record is False and args.from_year is None and args.max_rows is None
    assert args.hl_days == 60.0 and args.methods == [] and callable(args.run)
    args = build_parser().parse_args(
        [
            "diagnose", "--source", "gmo_crypto", "--symbol", "BTC_JPY", "--horizon", "60",
            "--stage", "ic", "--from-year", "2020", "--hl-days", "30", "--record",
            "--max-rows", "5000", "--methods", "tsmom,supertrend", "--json", "-",
        ]
    )  # fmt: skip
    assert args.stage == "ic" and args.from_year == 2020 and args.hl_days == 30.0
    assert args.record and args.max_rows == 5000 and args.methods == ["tsmom", "supertrend"]
    assert args.json == "-"


# {"責務": {"test_stage": "知らない段階は断る"}}
def test_parser_rejects_unknown_stage(capsys):
    try:
        build_parser().parse_args(
            ["diagnose", "--source", "fxcm", "--symbol", "X", "--stage", "nope"]
        )
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("断られませんでした")
    assert "nope" in capsys.readouterr().err


# {"責務": {"test_json": "JSONの書き出しが、numpyの値を扱える"}}
def test_to_json_handles_numpy_values():
    text = to_json(
        {"a": np.float64(1.5), "b": np.int64(2), "c": np.array([1, 2]), "d": np.bool_(True)}
    )
    assert json.loads(text) == {"a": 1.5, "b": 2, "c": [1, 2], "d": True}
