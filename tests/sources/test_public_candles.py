# ruff: noqa: E501
# {
#   "責務": {"test_public_candles": "公開ローソク足の解釈とCSVの往復を確かめる(通信はしない)"}
# }
from fx_trader.sources.public_candles import (
    load_candles,
    parse_binance_klines,
    parse_hyperliquid_candles,
    save_candles,
)


# {
#   "責務": {"test_parse_binance": "Binanceの配列を数値のタプルに直すこと"},
#   "引数": {}, "戻り値": []
# }
def test_parse_binance():
    rows = [[1000, "1.5", "2", "1", "1.8", "10.0", 1999, "0", 1, "0", "0", "0"]]
    assert parse_binance_klines(rows) == [(1000, 1.5, 2.0, 1.0, 1.8, 10.0)]


# {
#   "責務": {"test_parse_hyperliquid": "Hyperliquidの辞書を数値のタプルに直すこと"},
#   "引数": {}, "戻り値": []
# }
def test_parse_hyperliquid():
    rows = [{"t": 5, "o": "1", "h": "3", "l": "0.5", "c": "2", "v": "7", "n": 1}]
    assert parse_hyperliquid_candles(rows) == [(5, 1.0, 3.0, 0.5, 2.0, 7.0)]


# {
#   "責務": {"test_csv_roundtrip": "保存して読み直すと同じになり、無いファイルは空になること"},
#   "引数": {"tmp_path": "作業フォルダ"}, "戻り値": []
# }
def test_csv_roundtrip(tmp_path):
    c = [(1, 1.0, 2.0, 0.5, 1.5, 3.0), (2, 1.5, 2.5, 1.0, 2.0, 4.0)]
    p = tmp_path / "a" / "x.csv"
    save_candles(c, p)
    assert load_candles(p) == c
    assert load_candles(tmp_path / "none.csv") == []
