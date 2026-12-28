import datetime as dt
import json

import pytest

from fx_trader.sources import SourceError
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


# {
#   "責務": {"test_non_finite_swap_is_rejected": "NaNと無限大のスワップをSourceErrorで拒否する"},
#   "処理": ["買い・売りを非有限にした表を読み、SourceErrorになることを確かめる"],
#   "引数": {"field": "swapBuyかswapSell", "raw": "JSONの値の書き方"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("swapBuy", "NaN"),
        ("swapBuy", '"nan"'),
        ("swapSell", "Infinity"),
        ("swapSell", '"-Infinity"'),
    ],
)
def test_non_finite_swap_is_rejected(field, raw):
    item = {"swapDate": 20240104, "swapSell": "-62", "swapBuy": "48", "swapDays": 2}
    body = (
        _body([item]).decode().replace(f'"{field}": {json.dumps(item[field])}', f'"{field}": {raw}')
    )
    assert raw in body
    with pytest.raises(SourceError):
        parse_calendar(body.encode(), "MXN_JPY")


# {
#   "責務": {
#     "test_non_finite_outside_wanted_days_is_skipped": "使わない日の非有限な値は、その行だけ飛ばす"
#   },
#   "処理": [
#     "必要な日の行は正常、使わない日の行をNaNにした表を読む",
#     "必要な日の行だけが残り、必要な日のNaNは従来どおり拒否されることを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_non_finite_outside_wanted_days_is_skipped():
    good = {"swapDate": 20240104, "swapSell": "-62", "swapBuy": "48", "swapDays": 2}
    later = {"swapDate": 20240110, "swapSell": "-62", "swapBuy": "nan", "swapDays": 2}

    def get(url):
        return _body([good, later])

    wanted = lambda day: day < dt.date(2024, 1, 5)  # noqa: E731
    rows = fetch_history(["MXN_JPY"], [(2024, 1)], get, wanted=wanted)
    assert [r.day for r in rows] == [dt.date(2024, 1, 4)]
    with pytest.raises(SourceError):
        fetch_history(["MXN_JPY"], [(2024, 1)], get, wanted=lambda day: True)
    with pytest.raises(SourceError):
        fetch_history(["MXN_JPY"], [(2024, 1)], get)
