from datetime import UTC, datetime
from decimal import Decimal

import pytest

from fx_trader.models import Bar, Execution, Quote, to_ms
from fx_trader.predict.series import load_series
from fx_trader.storage import Store

D = Decimal


def bar(start_ms=60_000, origin="broker", close="141.362", price_type="bid"):
    return Bar(
        "gmo_fx",
        "USD_JPY",
        start_ms,
        price_type,
        D("141.365"),
        D("141.368"),
        D("141.360"),
        D(close),
        origin,
    )


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "db" / "t.sqlite3") as opened:
        yield opened


def all_bars(store):
    return store.bars("gmo_fx", "USD_JPY", "bid", 0, 10**15)


def test_same_bar_is_stored_once(store):
    store.upsert_bars([bar()])
    store.upsert_bars([bar()])
    assert len(all_bars(store)) == 1


def test_origin_priority(store):
    store.upsert_bars([bar(origin="broker", close="141.362")])
    assert store.upsert_bars([bar(origin="quote", close="141.361")]) == 0
    assert all_bars(store)[0].close == D("141.362")
    store.upsert_bars([bar(start_ms=120_000, origin="quote", close="141.361")])
    assert store.upsert_bars([bar(start_ms=120_000, origin="broker", close="141.367")]) == 1
    assert all_bars(store)[1].close == D("141.367")
    # 同じ優先の足は取り直した値で上書きする
    store.upsert_bars([bar(start_ms=120_000, origin="broker", close="141.366")])
    assert all_bars(store)[1].close == D("141.366")


def test_range_and_order(store):
    store.upsert_bars([bar(180_000), bar(60_000), bar(120_000)])
    found = store.bars("gmo_fx", "USD_JPY", "bid", 60_000, 180_000)
    assert [b.start_ms for b in found] == [60_000, 120_000]
    assert list(store.iter_bars("gmo_fx", "USD_JPY", "bid", 60_000, 180_000)) == found


def test_decimal_round_trip(store):
    quote = Quote("gmo_fx", "USD_JPY", 1000, D("137.632"), D("137.644"))
    assert store.insert_quotes([quote]) == 1
    assert store.insert_quotes([quote]) == 0
    assert store.quotes("gmo_fx", "USD_JPY", 0, 2000) == [quote]
    volume = Bar(
        "bitflyer",
        "BTC_JPY",
        60_000,
        "trade",
        D("31690"),
        D("31690"),
        D("31690"),
        D("31690"),
        "execution",
        D("27.04"),
    )
    store.upsert_bars([volume])
    assert store.bars("bitflyer", "BTC_JPY", "trade", 0, 10**15) == [volume]


@pytest.mark.parametrize(
    "build",
    [
        lambda: Quote("s", "x", 1, D("2"), D("1")),
        lambda: Quote("s", "x", 1, D("0"), D("1")),
        lambda: Quote("s", "x", 1, D("NaN"), D("1")),
        lambda: Quote("s", "x", 1, 1.0, D("1")),
        lambda: Bar("s", "x", 0, "bid", D("2"), D("3"), D("1"), D("1.5") + 2, "broker"),
        lambda: Bar("s", "x", 0, "bid", D("2"), D("3"), D("2.5"), D("2.7"), "broker"),
        lambda: Bar("s", "x", 0, "mid", D("2"), D("2"), D("2"), D("2"), "broker"),
        lambda: Bar("s", "x", 0, "bid", D("2"), D("2"), D("2"), D("2"), "guess"),
        lambda: Bar("s", "x", 1, "bid", D("2"), D("2"), D("2"), D("2"), "broker"),
        lambda: Execution("s", "x", 1, 1, D("1"), D("0")),
        lambda: to_ms(datetime(2026, 1, 1)),
    ],
)
def test_invalid_values(build):
    with pytest.raises(ValueError):
        build()


def test_to_ms():
    assert to_ms(datetime(2021, 4, 16, 16, 0, tzinfo=UTC)) == 1_618_588_800_000
    assert to_ms(datetime(2015, 7, 8, 2, 50, 59, 970_000, tzinfo=UTC)) % 1000 == 970


def test_executions_and_checkpoint_are_atomic(store):
    rows = [Execution("bitflyer", "BTC_JPY", 1, 1000, D("31690"), D("0.1"))]
    with pytest.raises(TypeError):
        # 状態をJSONにできないため、約定の挿入の後で失敗する
        store.save_executions(rows, "k", {"bad": object()})
    assert store.executions("bitflyer", "BTC_JPY", 0, 10**15) == []
    assert store.load_checkpoint("k") is None
    assert store.save_executions(rows, "k", {"top": 1}) == 1
    assert store.executions("bitflyer", "BTC_JPY", 0, 10**15) == rows
    assert store.load_checkpoint("k") == {"top": 1}
    assert store.execution_time_range("bitflyer", "BTC_JPY") == (1000, 1000)
    assert store.execution_time_range("bitflyer", "ETH_JPY") is None


def test_checkpoint_and_import_log(store):
    store.save_checkpoint("a", {"done": ["20260101"]})
    store.save_checkpoint("a", {"done": []})
    assert store.load_checkpoint("a") == {"done": []}
    store.log_import("gmo_fx", "USD_JPY", "20260101", 3, "ok")
    assert store.import_log()[-1][:5] == ("gmo_fx", "USD_JPY", "20260101", 3, "ok")


# {
#   "責務": {
#     "test_closing_bar_iterators_closes_their_cursors":
#       "片方が先に終わる気配の読み出しが、読みかけの読み出しを閉じることを確かめる"
#   },
#   "処理": ["読み出しを覚える保存先で、買値が長い気配を読み、全部の反復子が閉じたか調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "quotes_only": "気配だけの読み方か"},
#   "戻り値": []
# }
@pytest.mark.parametrize("quotes_only", [True, False])
def test_closing_bar_iterators_closes_their_cursors(tmp_path, quotes_only):
    made = []

    # {
    #   "責務": {"Tracking": "作った読み出しを覚える保存先"},
    #   "フィールド": {}
    # }
    class Tracking(Store):
        # {
        #   "責務": {"iter_bars": "読み出しを一覧に残して返す"},
        #   "処理": ["元の読み出しを覚える"],
        #   "引数": {"args": "元の引数"},
        #   "戻り値": {"bars": "足の反復子"}
        # }
        def iter_bars(self, *args):
            made.append(super().iter_bars(*args))
            return made[-1]

    key = ("gmo_fx", "USD_JPY")
    with Tracking(tmp_path / "bars.sqlite3") as store:
        price = Decimal("150")
        store.upsert_bars(
            [
                Bar(*key, minute * 60_000, side, price, price, price, price, "quote")
                for minute, side in ((0, "bid"), (0, "ask"), (1, "bid"), (2, "bid"))
            ]
        )
        series = load_series(store, *key, 0, 10 * 60_000, quotes_only=quotes_only)
        assert series.ts_ms.tolist() == [0]
        assert made and all(item.gi_frame is None for item in made)
