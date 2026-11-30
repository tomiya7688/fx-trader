from datetime import datetime
from decimal import Decimal

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, Bar, Quote, to_ms
from fx_trader.predict.series import (
    Series,
    contiguous,
    floor_spread,
    load_series,
    resample,
    spread_profile,
    training_spread_table,
    venue_spread_table,
)
from fx_trader.storage import Store

D = Decimal
END_MS = 10**15


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


def bar(minute, price_type, open_, high=None, low=None, close=None, source="gmo_fx"):
    return Bar(
        source,
        "USD_JPY",
        minute * MINUTE_MS,
        price_type,
        D(open_),
        D(high if high is not None else open_),
        D(low if low is not None else open_),
        D(close if close is not None else open_),
        "broker",
    )


def load(store, source="gmo_fx", assumed_spread=None, start_ms=0, end_ms=END_MS):
    return load_series(store, source, "USD_JPY", start_ms, end_ms, assumed_spread)


def make_series(minutes):
    ts = np.array(minutes, dtype=np.int64) * MINUTE_MS
    base = np.array(minutes, dtype=np.float64) + 100.0
    return Series(ts, base, base + 2.0, base - 3.0, base + 1.0, base / 1000.0)


def test_mid_and_spread(store):
    store.upsert_bars(
        [
            bar(0, "bid", "100", "101", "99", "100"),
            bar(0, "ask", "102", "105", "101", "102"),
            bar(1, "bid", "100"),
            bar(1, "ask", "102"),
            # 片方しかない分
            bar(2, "bid", "100"),
            bar(3, "ask", "102"),
            bar(4, "bid", "100"),
            bar(4, "ask", "102"),
            bar(5, "bid", "100"),
        ]
    )
    series = load(store)
    assert series.ts_ms.tolist() == [0, MINUTE_MS, 4 * MINUTE_MS]
    assert series.ts_ms.dtype == np.int64
    assert series.open.tolist() == [101.0, 101.0, 101.0]
    assert series.high.tolist() == [103.0, 101.0, 101.0]
    assert series.low.tolist() == [100.0, 101.0, 101.0]
    assert series.close.tolist() == [101.0, 101.0, 101.0]
    assert series.spread.tolist() == [2.0, 2.0, 2.0]


def test_trade_history_is_kept_beside_recorded_quotes(store):
    # 約定の足の期間の後半だけ、記録した気配からの買値と売値の足がある
    trades = [bar(m, "trade", str(200 + m), source="gmo_crypto") for m in range(5)]
    recorded = [
        bar(m, side, price, source="gmo_crypto")
        for m in (3, 4)
        for side, price in (("bid", "100"), ("ask", "102"))
    ]
    store.upsert_bars(trades + recorded)
    with pytest.raises(ValueError):
        load(store, source="gmo_crypto")
    series = load(store, source="gmo_crypto", assumed_spread=lambda ts_ms: 9.0)
    assert series.ts_ms.tolist() == [m * MINUTE_MS for m in range(5)]
    assert series.close.tolist() == [200.0, 201.0, 202.0, 203.0, 204.0]
    assert series.spread.tolist() == [9.0] * 5


def test_crossed_quotes_use_absolute_spread(store):
    # 2分目は終値だけ売値が買値より低い
    store.upsert_bars(
        [
            bar(0, "bid", "102"),
            bar(0, "ask", "100"),
            bar(1, "bid", "100", "103", "100", "103"),
            bar(1, "ask", "101", "101", "100", "100"),
        ]
    )
    series = load(store)
    assert series.ts_ms.tolist() == [0, MINUTE_MS]
    assert series.open.tolist() == [101.0, 100.5]
    assert series.close.tolist() == [101.0, 101.5]
    assert series.spread.tolist() == [2.0, 3.0]


def test_range_is_half_open(store):
    store.upsert_bars([bar(m, side, "100") for m in range(4) for side in ("bid", "ask")])
    series = load(store, start_ms=MINUTE_MS, end_ms=3 * MINUTE_MS)
    assert series.ts_ms.tolist() == [MINUTE_MS, 2 * MINUTE_MS]


def test_empty_range(store):
    series = load(store)
    assert len(series.ts_ms) == 0
    assert len(series.close) == len(series.spread) == 0


def test_trade_only_needs_spread(store):
    store.upsert_bars([bar(0, "trade", "100", "104", "96", "102", source="gmo_crypto")])
    with pytest.raises(ValueError):
        load(store, source="gmo_crypto")
    series = load(store, source="gmo_crypto", assumed_spread=lambda ts_ms: 2.0)
    # 約定価格は中値とみなす
    assert series.open.tolist() == [100.0]
    assert series.high.tolist() == [104.0]
    assert series.low.tolist() == [96.0]
    assert series.close.tolist() == [102.0]
    assert series.spread.tolist() == [2.0]


def test_bid_only(store):
    store.upsert_bars(
        [
            bar(0, "bid", "100", "104", "96", "102", source="histdata"),
            bar(1, "bid", "100", source="histdata"),
        ]
    )
    with pytest.raises(ValueError):
        load(store, source="histdata")
    series = load(store, source="histdata", assumed_spread=lambda ts_ms: 2.0 if ts_ms == 0 else 4.0)
    assert series.open.tolist() == [101.0, 102.0]
    assert series.high.tolist() == [105.0, 102.0]
    assert series.low.tolist() == [97.0, 102.0]
    assert series.close.tolist() == [103.0, 102.0]
    assert series.spread.tolist() == [2.0, 4.0]


def quote(text, spread):
    ts_ms = to_ms(datetime.fromisoformat(text))
    return Quote("gmo_fx", "USD_JPY", ts_ms, D("100"), D("100") + D(spread))


def test_spread_profile(store):
    # 日本時間の9時台は1から10、10時台は20だけ
    nine = [quote(f"2026-01-05T09:00:{i:02d}+09:00", str(i)) for i in range(1, 11)]
    ten = [quote("2026-01-05T10:59:59+09:00", "20")]
    store.insert_quotes(nine + ten)
    profile = spread_profile(store, "gmo_fx", "USD_JPY")
    # 別の日でも、UTCで表しても、同じ日本時間の時の値になる
    assert profile(to_ms(datetime.fromisoformat("2025-03-01T00:30:00+00:00"))) == 9.0
    assert profile(to_ms(datetime.fromisoformat("2025-03-01T10:00:00+09:00"))) == 20.0
    with pytest.raises(ValueError):
        profile(to_ms(datetime.fromisoformat("2025-03-01T11:00:00+09:00")))


def test_spread_profile_without_quotes(store):
    with pytest.raises(ValueError):
        spread_profile(store, "gmo_fx", "USD_JPY")


def test_resample(store):
    # 0から14分と30から44分はそろう。15から29分は1分抜ける。45分台は途中
    minutes = [*range(15), *range(15, 22), *range(23, 30), *range(30, 45), 45, 46]
    out = resample(make_series(minutes), 15)
    assert out.ts_ms.tolist() == [0, 30 * MINUTE_MS]
    assert out.open.tolist() == [100.0, 130.0]
    assert out.high.tolist() == [116.0, 146.0]
    assert out.low.tolist() == [97.0, 127.0]
    assert out.close.tolist() == [115.0, 145.0]
    assert out.spread.tolist() == [0.114, 0.144]


def test_resample_uses_clock_boundaries():
    # 区間は時刻の境目で区切る。分の数がそろっても境目をまたぐものは使わない
    assert len(resample(make_series(range(1, 16)), 15).ts_ms) == 0
    assert len(resample(make_series([]), 15).ts_ms) == 0


def test_contiguous():
    series = make_series([0, 1, 2, 4, 5, 6])
    assert contiguous(series, 2, 3)
    assert contiguous(series, 5, 3)
    assert not contiguous(series, 3, 2)
    assert not contiguous(series, 4, 3)
    # 足りない先頭
    assert not contiguous(series, 1, 3)
    # 範囲の外の位置
    assert not contiguous(series, 6, 1)
    assert not contiguous(series, -1, 1)


# {
#   "責務": {"test_training_spread_table": "学習の仮定の表が使う気配の範囲を確かめる"},
#   "処理": ["24時間がそろう場合と足りない場合を調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_training_spread_table(store):
    hours = [quote(f"2026-01-05T{hour:02d}:00:00+09:00", "1") for hour in range(24)]
    later = [quote(f"2026-01-06T{hour:02d}:00:00+09:00", "5") for hour in range(24)]
    store.insert_quotes(hours + later)
    boundary = later[0].ts_ms
    table, included = training_spread_table(store, "gmo_fx", "USD_JPY", boundary)
    assert (table, included) == (dict.fromkeys(range(24), 1.0), False)
    # 境目より前が23時間分なら、全部の気配を使う
    table, included = training_spread_table(store, "gmo_fx", "USD_JPY", hours[-1].ts_ms)
    assert (table, included) == (dict.fromkeys(range(24), 5.0), True)
    with pytest.raises(ValueError):
        training_spread_table(store, "gmo_fx", "EUR_JPY", boundary)


# {
#   "責務": {"test_venue_spread_table": "取引先の表が境目より前の足と気配だけを使うことを確かめる"},
#   "処理": ["足と気配を保存して、表を調べる"],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_venue_spread_table(store):
    nine = to_ms(datetime.fromisoformat("2026-01-05T09:00:00+09:00"))
    # 9時台の足の差は1から10。10番目より後は、境目をまたぐ足と後の足
    bars = []
    for i in range(12):
        spread = i + 1 if i < 10 else 99
        for price_type, price in (("bid", D(100)), ("ask", D(100 + spread))):
            start = nine + i * MINUTE_MS
            bars.append(
                Bar("gmo_fx", "USD_JPY", start, price_type, price, price, price, price, "broker")
            )
    store.upsert_bars(bars)
    store.insert_quotes(
        [
            quote("2026-01-05T09:00:00+09:00", "50"),
            quote("2026-01-05T08:00:00+09:00", "3"),
            quote("2026-01-05T11:00:00+09:00", "70"),
        ]
    )
    end_ms = nine + 10 * MINUTE_MS + 30_000
    # 足がある時は足の差、足がない時は気配の差。境目より後は使わない
    assert venue_spread_table(store, "gmo_fx", "USD_JPY", end_ms) == {8: 3.0, 9: 9.0}
    assert venue_spread_table(store, "gmo_fx", "EUR_JPY", end_ms) == {}


# {
#   "責務": {"test_floor_spread": "スプレッドが表の値以上になることを確かめる"},
#   "処理": ["表の値が小さい時、大きい時、ない時を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_floor_spread():
    series = make_series([0, 60, 120])
    # UTCの0時台は日本時間の9時
    floored = floor_spread(series, {9: 0.0005, 10: 7.0})
    assert floored.spread.tolist() == [series.spread[0], 7.0, series.spread[2]]
    assert floored.close is series.close


def test_fill_flat_minutes_fills_short_gaps_only():
    from fx_trader.models import MINUTE_MS
    from fx_trader.predict.series import Series, fill_flat_minutes

    ts = np.array([0, 1, 4, 5, 50, 51], dtype=np.int64) * MINUTE_MS
    close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    series = Series(ts, close - 0.5, close + 0.5, close - 1, close, np.full(6, 0.1))
    filled = fill_flat_minutes(series, max_gap_min=10)
    # 1→4の抜け(2分)は埋め、5→50の抜け(44分)は埋めない
    minutes = (filled.ts_ms // MINUTE_MS).tolist()
    assert minutes == [0, 1, 2, 3, 4, 5, 50, 51]
    # 差し込んだ足は、直前の終値の平らな足で、元の足は変わらない
    assert filled.close.tolist() == [10.0, 11.0, 11.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    assert filled.open[2] == filled.high[2] == filled.low[2] == 11.0
    assert filled.open[0] == 9.5 and filled.high[4] == 12.5
    assert np.all(np.diff(filled.ts_ms[:6]) == MINUTE_MS)
    # 抜けがなければ同じ系列を返す
    assert fill_flat_minutes(series, max_gap_min=0) is series
