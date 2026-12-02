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


def test_parse_adjusts_unadjusted_split():
    # 10分割の前の日が未調整で返っても、分割の日に-90%の見かけの動きが出ない
    stamps = [1774828800, 1774915200, 1775001600, 1775088000]
    split = {"date": stamps[2], "numerator": 10, "denominator": 1}
    body = {
        "chart": {
            "result": [
                {
                    "meta": {"gmtoffset": 32400},
                    "timestamp": stamps,
                    "events": {"splits": {str(stamps[2]): split}},
                    "indicators": {
                        "quote": [
                            {
                                "open": [3000, 3030, 306, 309],
                                "high": [3010, 3040, 307, 310],
                                "low": [2990, 3020, 305, 308],
                                "close": [3000, 3030, 306, 309],
                                "volume": [100, 100, 1000, 1000],
                            }
                        ]
                    },
                }
            ],
            "error": None,
        }
    }
    rows = parse_chart(json.dumps(body))
    closes = [row[4] for row in rows]
    assert closes[0] == 300 and closes[2] == 306
    assert max(abs(b / a - 1) for a, b in zip(closes, closes[1:], strict=False)) < 0.02
    assert rows[0][5] == 1000
