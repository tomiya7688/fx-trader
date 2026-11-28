from datetime import UTC, datetime
from decimal import Decimal

import pytest

from fx_trader.models import MINUTE_MS, Bar, to_ms
from fx_trader.predict.series import load_series
from fx_trader.storage import Store

START_MS = to_ms(datetime(2026, 3, 2, tzinfo=UTC))
END_MS = START_MS + 10 * MINUTE_MS


# {
#   "責務": {"bar": "4つの価格が同じ合成の足を作る"},
#   "処理": ["指定の分のBarを作る"],
#   "引数": {"price_type": "価格の種類", "minute": "分の位置", "price": "価格の文字列"},
#   "戻り値": {"bar": "足"}
# }
def bar(price_type, minute, price):
    value = Decimal(price)
    start = START_MS + minute * MINUTE_MS
    return Bar("bitflyer", "BTC_JPY", start, price_type, value, value, value, value, "broker")


# {
#   "責務": {"spread": "一定の仮定スプレッドを返す"},
#   "処理": ["固定の値を返す"],
#   "引数": {"ts_ms": "時刻"},
#   "戻り値": {"value": "仮定のスプレッド"}
# }
def spread(ts_ms):
    return 8.0


# {
#   "責務": {"store": "一時フォルダの保存先を開く"},
#   "処理": ["開いて、テストの後に閉じる"],
#   "引数": {"tmp_path": "テストで受け取る値"},
#   "戻り値": {"result": "保存先"}
# }
@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


def test_default_prefers_trades_and_prefer_quotes_uses_bid_ask(store):
    store.upsert_bars(
        [bar("trade", 0, "100"), bar("trade", 1, "101"), bar("bid", 1, "98"), bar("ask", 1, "102")]
    )
    default = load_series(store, "bitflyer", "BTC_JPY", START_MS, END_MS, spread)
    assert default.close.tolist() == [100.0, 101.0]
    assert default.spread.tolist() == [8.0, 8.0]
    quotes = load_series(store, "bitflyer", "BTC_JPY", START_MS, END_MS, spread, prefer_quotes=True)
    assert quotes.ts_ms.tolist() == [START_MS + MINUTE_MS]
    assert quotes.close.tolist() == [100.0]
    assert quotes.spread.tolist() == [4.0]


@pytest.mark.parametrize("side", ["bid", "ask", None])
def test_prefer_quotes_without_both_sides_keeps_default(store, side):
    bars = [bar("trade", 0, "100")]
    if side:
        bars.append(bar(side, 0, "99"))
    store.upsert_bars(bars)
    series = load_series(store, "bitflyer", "BTC_JPY", START_MS, END_MS, spread, prefer_quotes=True)
    assert series.close.tolist() == [100.0]
    assert series.spread.tolist() == [8.0]
