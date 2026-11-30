import json
from decimal import Decimal

import pytest
from runtime_data import HOUR_MS, SOURCE, START, SYMBOL, target

from fx_trader.models import MINUTE_MS, Bar, Quote
from fx_trader.runtime import sources
from fx_trader.runtime.sources import (
    atr_from_store,
    spread_limit_from_quotes,
    store_quote_feed,
    targets_from_versions,
)
from fx_trader.storage import Store


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


def quote(ts, spread="0.003"):
    half = Decimal(spread) / 2
    return Quote(SOURCE, SYMBOL, ts, Decimal("150") - half, Decimal("150") + half)


def test_the_store_feed_returns_recorded_quotes_in_the_period(store):
    store.insert_quotes([quote(START + i * 10_000) for i in range(6)])
    fetch = store_quote_feed(store)
    found = fetch(SOURCE, SYMBOL, START + 10_000, START + 40_000)
    assert [item.ts_ms for item in found] == [START + 10_000, START + 20_000, START + 30_000]
    assert fetch(SOURCE, "EUR_JPY", START, START + HOUR_MS) == []


def hour_spreads(start_ms, end_ms):
    """スプレッドが0.001から0.010まで6分おきに並ぶ、1分ごとの気配を返す"""
    return [
        quote(ts, f"{0.001 * (1 + (ts // (6 * MINUTE_MS)) % 10):.3f}")
        for ts in range(start_ms, end_ms, MINUTE_MS)
    ]


def test_the_spread_limit_is_the_top_decile_of_the_same_hour_in_past_days():
    calls = []

    def fetch(source, symbol, start_ms, end_ms):
        calls.append((start_ms, end_ms))
        return hour_spreads(start_ms, end_ms)

    limit = spread_limit_from_quotes(fetch, lookback_days=3, min_samples=30)
    value = limit(target(), START + 30 * MINUTE_MS)
    # 3日の、同じ1時間(日本時間7時台)の窓だけを読む
    assert len(calls) == 3
    assert all(end - start == HOUR_MS for start, end in calls)
    assert all(start % HOUR_MS == START % HOUR_MS for start, _ in calls)
    assert all(end <= START + 30 * MINUTE_MS for _, end in calls)
    assert 0.0085 <= value <= 0.0100
    # 同じ時間帯と日は、読み直さない
    limit(target(), START + 40 * MINUTE_MS)
    assert len(calls) == 3


def test_the_spread_limit_is_unknown_without_enough_samples():
    limit = spread_limit_from_quotes(lambda *args: [], lookback_days=3, min_samples=30)
    assert limit(target(), START) is None


def put_bars(store, count):
    rows = []
    for number in range(count):
        for kind in ("bid", "ask"):
            rows.append(
                Bar(
                    SOURCE,
                    SYMBOL,
                    START - (count - number) * MINUTE_MS,
                    kind,
                    Decimal("100"),
                    Decimal("100.05"),
                    Decimal("99.95"),
                    Decimal("100"),
                    "quote",
                )
            )
    store.upsert_bars(rows)


def test_the_atr_comes_from_the_stored_bars(store):
    put_bars(store, 15 * 20)
    value = atr_from_store(store)(target(horizon=15), START)
    assert value == pytest.approx(0.1, rel=0.05)


def test_the_atr_is_unknown_without_bars(store):
    assert atr_from_store(store)(target(), START) is None


def test_targets_come_from_the_saved_versions(tmp_path):
    for name, horizon in (("a", 15), ("b", 60)):
        folder = tmp_path / name
        folder.mkdir()
        meta = {
            "symbol": SYMBOL,
            "horizon_min": horizon,
            "step_min": 5,
            "input": {"source": SOURCE, "symbol": SYMBOL, "others": {}, "spread_tables": {}},
        }
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    found = targets_from_versions(tmp_path, ["a", "b"])
    assert [(t.symbol, t.source, t.version, t.horizon_min, t.step_min) for t in found] == [
        (SYMBOL, SOURCE, "a", 15, 5),
        (SYMBOL, SOURCE, "b", 60, 5),
    ]
    with pytest.raises(FileNotFoundError):
        targets_from_versions(tmp_path, ["missing"])


def test_the_registry_predictor_passes_the_version_and_time(store, tmp_path, monkeypatch):
    seen = []

    def fake(store_arg, root, version, now_ms, macro_store=None):
        seen.append((store_arg, root, version, now_ms))
        assert macro_store is None
        return "prediction"

    monkeypatch.setattr(sources, "predict_latest", fake)
    predict = sources.predict_from_registry(store, tmp_path)
    assert predict(target(), START) == "prediction"
    assert seen == [(store, tmp_path, target().version, START)]


def test_the_registry_predictor_passes_the_macro_store(store, tmp_path, monkeypatch):
    seen = []

    def fake(store_arg, root, version, now_ms, macro_store=None):
        seen.append(macro_store)
        return "prediction"

    monkeypatch.setattr(sources, "predict_latest", fake)
    marker = object()
    predict = sources.predict_from_registry(store, tmp_path, marker)
    assert predict(target(), START) == "prediction"
    assert seen == [marker]
