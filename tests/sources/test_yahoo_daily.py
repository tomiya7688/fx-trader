# yahoo_daily の応答の解析と保存のテスト(通信しない)
import json

from fx_trader.sources.yahoo_daily import have_symbols, parse_chart, save_daily


def _body():
    return json.dumps(
        {
            "chart": {
                "result": [
                    {
                        "meta": {"gmtoffset": -18000},
                        "timestamp": [1767623400, 1767709800, 1767796200],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [1, 2, None],
                                    "high": [2, 3, None],
                                    "low": [1, 1, None],
                                    "close": [1.5, None, 2.5],
                                    "volume": [10, 20, None],
                                }
                            ]
                        },
                    }
                ],
                "error": None,
            }
        }
    )


def test_parse_skips_missing_close():
    rows = parse_chart(_body())
    assert len(rows) == 2 and rows[0][4] == 1.5 and rows[1][4] == 2.5 and rows[0][0] < rows[1][0]


def test_parse_error_raises():
    import pytest

    with pytest.raises(ValueError):
        parse_chart(json.dumps({"chart": {"result": None, "error": {"code": "Not Found"}}}))


def test_save_and_have(tmp_path):
    db = tmp_path / "a.sqlite3"
    save_daily(db, "X", parse_chart(_body()))
    save_daily(db, "X", parse_chart(_body()))  # 置き換えで増えない
    assert have_symbols(db) == {"X": 2}
