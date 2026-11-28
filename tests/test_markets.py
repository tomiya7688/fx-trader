import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fx_trader.cli import main
from fx_trader.http import FetchError
from fx_trader.models import Market, to_ms
from fx_trader.sources import SourceError, bitflyer, gmo

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
NOW = to_ms(datetime(2026, 11, 30, 3, 0, tzinfo=UTC))

FX = {
    "status": 0,
    "data": [
        {"symbol": "USD_JPY", "minOpenOrderSize": "100", "tickSize": "0.001", "新しい項目": 1},
        {"symbol": "EUR_USD", "minOpenOrderSize": "100", "tickSize": "0.00001"},
    ],
    "responsetime": "2026-11-30T03:00:00.000Z",
}
CRYPTO = {
    "status": 0,
    "data": [
        {"symbol": "BTC", "minOrderSize": "0.00001", "takerFee": "0.0005"},
        {"symbol": "BTC_JPY", "minOrderSize": "0.001", "新しい項目": None},
    ],
}
BITFLYER = [
    {"product_code": "BTC_JPY", "market_type": "Spot", "新しい項目": 1},
    {"product_code": "FX_BTC_JPY", "market_type": "FX"},
    {"product_code": "BTCJPY25DEC2026", "alias": "BTCJPY_MAT1WK", "market_type": "Futures"},
    {"product_code": "NEW_JPY", "market_type": "Other"},
]


def fake_get(failing=(), seen=None):
    def get(url, params):
        if seen is not None:
            seen.append((url, params))
        if any(part in url for part in failing):
            raise FetchError("切断")
        if "bitflyer" in url:
            return BITFLYER
        return FX if "forex" in url else CRYPTO

    return get


@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    path = tmp_path / "config.toml"
    path.write_text(text.replace('"data/fx_trader.sqlite3"', json.dumps(db)), encoding="utf-8")
    return path


def test_parse_fx_symbols():
    assert gmo.parse_fx_symbols(FX) == [
        Market("gmo_fx", "USD_JPY", "fx"),
        Market("gmo_fx", "EUR_USD", "fx"),
    ]


def test_parse_crypto_symbols():
    assert gmo.parse_crypto_symbols(CRYPTO) == [
        Market("gmo_crypto", "BTC", "spot"),
        Market("gmo_crypto", "BTC_JPY", "margin"),
    ]


def test_parse_bitflyer_markets():
    assert bitflyer.parse_markets(BITFLYER) == [
        Market("bitflyer", "BTC_JPY", "spot"),
        Market("bitflyer", "FX_BTC_JPY", "margin"),
        Market("bitflyer", "BTCJPY25DEC2026", "futures"),
        # 知らない種類は、応答の値を小文字にして残す
        Market("bitflyer", "NEW_JPY", "other"),
    ]


@pytest.mark.parametrize("parse", [gmo.parse_fx_symbols, gmo.parse_crypto_symbols])
@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"data": [{"symbol": "BTC"}]},
        {"status": 5, "messages": []},
        {"status": 0, "data": {}},
        {"status": 0, "data": []},
        {"status": 0, "data": ["BTC"]},
        {"status": 0, "data": [{"name": "BTC"}]},
        {"status": 0, "data": [{"symbol": ""}]},
        {"status": 0, "data": [{"symbol": 1}]},
    ],
)
def test_gmo_symbols_reject_wrong_shape(parse, payload):
    with pytest.raises(SourceError):
        parse(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"status": -1},
        [],
        ["BTC_JPY"],
        [{"market_type": "Spot"}],
        [{"product_code": "BTC_JPY"}],
        [{"product_code": "", "market_type": "Spot"}],
        [{"product_code": "BTC_JPY", "market_type": 1}],
    ],
)
def test_bitflyer_markets_reject_wrong_shape(payload):
    with pytest.raises(SourceError):
        bitflyer.parse_markets(payload)


def test_markets_command(config_path, capsys):
    seen = []
    output = config_path.parent / "out" / "markets.json"
    code = main(
        ["--config", str(config_path), "markets", "--json", str(output)],
        get=fake_get(seen=seen),
        now_ms=NOW,
    )
    assert code == 0
    assert seen == [
        ("https://forex-api.coin.z.com/public/v1/symbols", {}),
        ("https://api.coin.z.com/public/v1/symbols", {}),
        ("https://api.bitflyer.com/v1/getmarkets", {}),
    ]
    text = capsys.readouterr().out
    for part in ("gmo_fx: 2銘柄", "gmo_crypto: 2銘柄", "bitflyer: 4銘柄", "FX_BTC_JPY", "証拠金"):
        assert part in text
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["fetched_ms"] == NOW
    assert saved["errors"] == {}
    assert list(saved["markets"]) == ["gmo_fx", "gmo_crypto", "bitflyer"]
    assert saved["markets"]["gmo_crypto"] == [
        {"symbol": "BTC", "kind": "spot"},
        {"symbol": "BTC_JPY", "kind": "margin"},
    ]
    # 一覧の取得はデータベースを作らない
    assert not (config_path.parent / "data").exists()


def test_markets_command_continues_after_failure(config_path, capsys):
    output = config_path.parent / "markets.json"
    code = main(
        ["--config", str(config_path), "markets", "--json", str(output)],
        get=fake_get(failing=("forex",)),
        now_ms=NOW,
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "gmo_fx: 取得できません" in captured.err
    assert "bitflyer: 4銘柄" in captured.out
    saved = json.loads(output.read_text(encoding="utf-8"))
    # 失敗した取得元は一覧に入れない。空の一覧と取り違えないため
    assert list(saved["markets"]) == ["gmo_crypto", "bitflyer"]
    assert list(saved["errors"]) == ["gmo_fx"]


def test_markets_command_reports_unwritable_json(config_path, capsys):
    code = main(
        ["--config", str(config_path), "markets", "--json", str(config_path.parent)],
        get=fake_get(),
        now_ms=NOW,
    )
    assert code == 1
    assert "保存できません" in capsys.readouterr().err
