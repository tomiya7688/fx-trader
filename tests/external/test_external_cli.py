from fx_trader.cli import build_parser


def test_parser_has_external_experts_command():
    args = build_parser().parse_args(
        [
            "external-experts",
            "--source",
            "fxcm",
            "--symbol",
            "USD_JPY",
            "--names",
            "tsmom,supertrend",
            "--runs",
            "50",
        ]
    )
    assert args.names == ["tsmom", "supertrend"]
    assert args.runs == 50
    assert args.horizon == 60 and args.record is False
    assert callable(args.run)
