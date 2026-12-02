import datetime as dt
import json

import pytest

from fx_trader.sources.gmo_swaps import (
    annual_rates,
    calendar_url,
    fetch_history,
    load_rows,
    parse_calendar,
    save_rows,
)


def _body(rows, status=0):
    return json.dumps({"status": status, "messages": [], "data": rows}).encode()


def test_url_and_parse():
    assert calendar_url("MXN_JPY", 2024, 1).endswith("productId=100011&year_month=202401")
    rows = parse_calendar(
        _body(
            [
                {
                    "productId": 100011,
                    "swapDate": 20240103,
                    "swapSell": "-93",
                    "swapBuy": "72",
                    "swapDays": 3,
                }
            ]
        ),
        "MXN_JPY",
    )
    assert rows[0].day == dt.date(2024, 1, 3) and rows[0].buy == 72 and rows[0].days == 3
    with pytest.raises(ValueError):
        parse_calendar(_body([], status=5), "MXN_JPY")


def test_fetch_save_load_and_annual(tmp_path):
    def get(url):
        return _body([{"swapDate": 20240104, "swapSell": "-62", "swapBuy": "48", "swapDays": 2}])

    rows = fetch_history(["MXN_JPY"], [(2024, 1)], get)
    save_rows(tmp_path / "s.csv", rows)
    again = load_rows(tmp_path / "s.csv")
    assert again == rows
    rates = annual_rates(again, {dt.date(2024, 1, 4): 8.0})
    # 48円÷2日×365÷(1万×8円)
    assert rates[0][1] == pytest.approx(24 * 365 / 80_000)
    assert annual_rates(again, {}) == []
