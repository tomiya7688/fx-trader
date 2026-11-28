from datetime import UTC, datetime
from decimal import Decimal

import pytest

from fx_trader.backfill import TimeBasisError, backfill_executions, rebuild_execution_bars
from fx_trader.http import HttpStatusError
from fx_trader.models import Execution, to_ms
from fx_trader.sources import SourceError
from fx_trader.sources.bitflyer import (
    executions_to_bars,
    fetch_executions,
    fetch_ticker,
    parse_executions,
    parse_ticker,
    parse_utc,
)
from fx_trader.storage import Store

D = Decimal
NOW = to_ms(datetime(2026, 11, 27, 12, 0, 30, tzinfo=UTC))
DAY = 86_400_000

TICKER = {
    "product_code": "BTC_JPY",
    "state": "RUNNING",
    "timestamp": "2015-07-08T02:50:59.97",
    "best_bid": 30000,
    "best_ask": 36640,
}
EXECUTION = {
    "id": 39287,
    "side": "BUY",
    "price": 31690,
    "size": D("27.04"),
    "exec_date": "2015-07-08T02:43:34.823",
}


def row(exec_id, ts_ms, price="100", size="1"):
    return Execution("bitflyer", "BTC_JPY", exec_id, ts_ms, D(price), D(size))


class FakeApi:
    """新しい順にページを返す偽の約定履歴。"""

    def __init__(self, rows, page_size=3):
        self.rows = rows
        self.page_size = page_size
        self.calls = 0
        self.fail_on = None
        self.reject_old = False

    def __call__(self, symbol, before):
        self.calls += 1
        if self.calls == self.fail_on:
            raise OSError("切断")
        found = [r for r in self.rows if before is None or r.exec_id < before]
        if self.reject_old and found and max(r.ts_ms for r in found) < NOW - 31 * DAY:
            raise HttpStatusError(400, "u")
        return sorted(found, key=lambda r: -r.exec_id)[: self.page_size]


def history(count, first_id=1):
    # 番号が大きいほど新しい。最新は現在の1秒前
    return [
        row(i, NOW - 1000 - (count - n - 1) * 30_000)
        for n, i in enumerate(range(first_id, first_id + count))
    ]


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


def stored_ids(store):
    return sorted(r.exec_id for r in store.executions("bitflyer", "BTC_JPY", 0, 10**15))


def test_parse_utc():
    expected = to_ms(datetime(2015, 7, 8, 2, 50, 59, 970_000, tzinfo=UTC))
    assert parse_utc("2015-07-08T02:50:59.97") == expected
    assert parse_utc("2015-07-08T02:50:59.97Z") == expected
    with pytest.raises(SourceError):
        parse_utc("yesterday")


def test_parse_ticker():
    quote = parse_ticker(TICKER)
    assert (quote.source, quote.symbol) == ("bitflyer", "BTC_JPY")
    assert (quote.bid, quote.ask) == (D("30000"), D("36640"))
    assert quote.ts_ms == parse_utc("2015-07-08T02:50:59.97")
    assert parse_ticker({**TICKER, "state": "CLOSED"}) is None
    for broken in ({"state": "RUNNING"}, [], {**TICKER, "best_bid": 0}):
        with pytest.raises(SourceError):
            parse_ticker(broken)


def test_reconcile_executions_use_elapsed_time(monkeypatch):
    # 銘柄が多い照合では、始めた時刻のままだと新しい約定が「未来」に見える
    from types import SimpleNamespace

    from fx_trader import reconcile

    clock = iter([100.0, 100.0, 1000.0])
    monkeypatch.setattr(reconcile.time, "monotonic", lambda: next(clock))
    seen = []
    monkeypatch.setattr(
        reconcile, "backfill_executions", lambda fetch, store, product, now_ms: seen.append(now_ms)
    )
    monkeypatch.setattr(reconcile, "rebuild_execution_bars", lambda *args: None)
    config = SimpleNamespace(bitflyer_products=["BTC_JPY", "ETH_JPY"])

    reconcile._executions(config, None, None, 1_000)

    assert seen == [1_000, 901_000]


def test_parse_executions():
    [parsed] = parse_executions([EXECUTION], "BTC_JPY")
    assert (parsed.exec_id, parsed.price, parsed.size) == (39287, D("31690"), D("27.04"))
    assert parsed.ts_ms == parse_utc("2015-07-08T02:43:34.823")
    for broken in ([EXECUTION, {"id": 1}], {"error": "x"}, [{**EXECUTION, "price": 31690.5}]):
        with pytest.raises(SourceError):
            parse_executions(broken, "BTC_JPY")


def test_zero_price_execution_is_skipped():
    # 板寄せなどで価格0の約定が含まれても、他の約定は取り込む
    rows = parse_executions([{**EXECUTION, "id": 2, "price": 0}, EXECUTION], "BTC_JPY")
    assert [r.exec_id for r in rows] == [39287]


def test_fetch_functions_use_get():
    seen = []

    def get(url, params):
        seen.append((url, params))
        return TICKER if url.endswith("ticker") else [EXECUTION]

    fetch_ticker("BTC_JPY", get)
    fetch_executions("BTC_JPY", None, get)
    fetch_executions("BTC_JPY", 10, get)
    base = "https://api.bitflyer.com/v1/"
    assert seen == [
        (base + "ticker", {"product_code": "BTC_JPY"}),
        (base + "executions", {"product_code": "BTC_JPY", "count": "500"}),
        (base + "executions", {"product_code": "BTC_JPY", "count": "500", "before": "10"}),
    ]


def test_time_basis(store):
    api = FakeApi([row(1, NOW + 9 * 3_600_000)])
    with pytest.raises(TimeBasisError):
        backfill_executions(api, store, "BTC_JPY", NOW)
    assert stored_ids(store) == []
    assert store.load_checkpoint("bitflyer_exec:BTC_JPY") is None


@pytest.mark.parametrize("age_ms", [3_600_000, 40 * DAY])
def test_quiet_symbol_is_imported_with_a_reason(store, age_ms):
    # 新しい約定がないだけの銘柄は、理由を知らせて、古い約定も保存する
    rows = [row(i, NOW - age_ms - (3 - i) * 1000) for i in range(1, 4)]
    notes = []
    assert backfill_executions(FakeApi(rows), store, "BTC_JPY", NOW, notify=notes.append) == 3
    assert stored_ids(store) == [1, 2, 3]
    assert store.load_checkpoint("bitflyer_exec:BTC_JPY")["segments"] == []
    [note] = notes
    assert "BTC_JPY" in note and f"{age_ms // 60_000}分前" in note


def test_quiet_symbol_is_logged_by_default(store, caplog):
    backfill_executions(FakeApi([row(1, NOW - 3_600_000)]), store, "BTC_JPY", NOW)
    [record] = caplog.records
    assert record.levelname == "WARNING" and "BTC_JPY" in record.getMessage()


def test_time_basis_limits(store):
    # 境目の10分ちょうどは、未来側も古い側も、そのまま取り込む
    notes = []
    for exec_id, offset in ((1, -600_000), (2, 600_000)):
        api = FakeApi([row(exec_id, NOW + offset)])
        backfill_executions(api, store, "BTC_JPY", NOW, notify=notes.append)
    assert (stored_ids(store), notes) == ([1, 2], [])
    with pytest.raises(TimeBasisError):
        backfill_executions(FakeApi([row(3, NOW + 600_001)]), store, "BTC_JPY", NOW)
    assert stored_ids(store) == [1, 2]


def test_backfills_all_pages(store):
    assert backfill_executions(FakeApi(history(10)), store, "BTC_JPY", NOW) == 10
    assert stored_ids(store) == list(range(1, 11))


def test_resume_after_failure(store):
    api = FakeApi(history(10))
    api.fail_on = 3
    with pytest.raises(OSError):
        backfill_executions(api, store, "BTC_JPY", NOW)
    assert 0 < len(stored_ids(store)) < 10
    backfill_executions(FakeApi(history(10)), store, "BTC_JPY", NOW)
    assert stored_ids(store) == list(range(1, 11))


def test_page_without_progress_is_an_error(store):
    rows = history(3)
    # beforeを無視して同じページを返す応答では、無限に繰り返さない
    with pytest.raises(SourceError):
        backfill_executions(lambda symbol, before: rows[::-1], store, "BTC_JPY", NOW)


def test_catch_up_new_rows(store):
    old = history(5)
    backfill_executions(FakeApi(old), store, "BTC_JPY", NOW)
    later = NOW + 3_600_000
    new = [row(i, later - 1000 - (14 - i) * 1000) for i in range(6, 15)]
    api = FakeApi(old + new)
    assert backfill_executions(api, store, "BTC_JPY", later) == 9
    assert stored_ids(store) == list(range(1, 15))


def test_catch_up_after_interrupted_first_run(store):
    first = history(10)
    api = FakeApi(first)
    api.fail_on = 3
    with pytest.raises(OSError):
        backfill_executions(api, store, "BTC_JPY", NOW)
    later = NOW + 3_600_000
    new = [row(i, later - 1000 - (18 - i) * 1000) for i in range(11, 19)]
    backfill_executions(FakeApi(first + new), store, "BTC_JPY", later)
    assert stored_ids(store) == list(range(1, 19))


def test_stops_at_31_days(store):
    old = [row(i, NOW - 40 * DAY + i) for i in range(1, 8)]
    recent = [row(i, NOW - 1000 + i) for i in range(8, 11)]
    api = FakeApi(old + recent)
    backfill_executions(api, store, "BTC_JPY", NOW)
    assert stored_ids(store) == [8, 9, 10]
    assert store.load_checkpoint("bitflyer_exec:BTC_JPY")["segments"] == []
    assert api.calls == 2


def rejecting(rows, rejected_before):
    """指定の番号以下をbeforeにすると400を返す偽の約定履歴。"""
    api = FakeApi(rows)

    def fetch(symbol, before):
        if before is not None and before <= rejected_before:
            raise HttpStatusError(400, "u")
        return api(symbol, before)

    return fetch


def test_400_near_the_limit_ends_the_segment(store):
    edge = [row(i, NOW - 31 * DAY + 3_600_000 + i) for i in range(1, 4)]
    recent = [row(i, NOW - 1000 + i) for i in range(4, 7)]
    backfill_executions(rejecting(edge + recent, 1), store, "BTC_JPY", NOW)
    assert stored_ids(store) == [1, 2, 3, 4, 5, 6]
    assert store.load_checkpoint("bitflyer_exec:BTC_JPY")["segments"] == []


def test_400_far_from_the_limit_is_an_error(store):
    # 31日の端から遠いところの400では、残りを飛ばさずに失敗にする
    with pytest.raises(HttpStatusError):
        backfill_executions(rejecting(history(10), 5), store, "BTC_JPY", NOW)
    assert store.load_checkpoint("bitflyer_exec:BTC_JPY")["segments"]
    backfill_executions(FakeApi(history(10)), store, "BTC_JPY", NOW)
    assert stored_ids(store) == list(range(1, 11))


def test_bars():
    minute = to_ms(datetime(2026, 11, 27, 11, 0, tzinfo=UTC))
    rows = [
        row(3, minute + 50_000, "105", "0.3"),
        row(1, minute + 1000, "100", "0.1"),
        row(2, minute + 1000, "110", "0.2"),
        row(4, minute + 60_000, "90", "1"),
    ]
    first, second = executions_to_bars(rows)
    assert (first.start_ms, first.price_type, first.origin) == (minute, "trade", "execution")
    assert (first.open, first.high, first.low, first.close) == (D(100), D(110), D(100), D(105))
    assert first.volume == D("0.6")
    assert second.open == D(90)


def test_rebuild_excludes_oldest_and_current_minute(store):
    base = NOW - 30_000  # 現在の分の開始
    # 2日前から現在まで。日の区切りをまたぐ
    times = [base - 2 * DAY + 5000, base - DAY, base - 120_000, base - 60_000, base + 1000]
    rows = [row(i + 1, ts) for i, ts in enumerate(times)]
    store.save_executions(rows, "bitflyer_exec:BTC_JPY", {"top": 5, "segments": [1]})
    assert rebuild_execution_bars(store, "BTC_JPY", NOW) == 0
    store.save_checkpoint("bitflyer_exec:BTC_JPY", {"top": 5, "segments": []})
    assert rebuild_execution_bars(store, "BTC_JPY", NOW) == 3
    starts = [b.start_ms for b in store.bars("bitflyer", "BTC_JPY", "trade", 0, 10**15)]
    assert starts == [base - DAY, base - 120_000, base - 60_000]
    # 後で作り直しても、取得途中かもしれない最新の分は足にしない。
    # 新しい約定がなければ、作り直す分もない
    assert rebuild_execution_bars(store, "BTC_JPY", NOW + 600_000) == 0
    assert len(store.bars("bitflyer", "BTC_JPY", "trade", 0, 10**15)) == 3


def test_rebuild_reads_only_new_minutes(store, monkeypatch):
    minute = NOW - 30_000
    first = [row(i, minute - (10 - i) * 60_000) for i in range(1, 10)]
    backfill_executions(FakeApi(first), store, "BTC_JPY", minute - 30_000)
    assert rebuild_execution_bars(store, "BTC_JPY", NOW) == 7
    later = NOW + 180_000
    new = [row(i, minute + (i - 10) * 60_000) for i in range(10, 14)]
    backfill_executions(FakeApi(first + new, page_size=500), store, "BTC_JPY", later)
    asked = []
    original = store.executions

    def spy(source, symbol, start_ms, end_ms):
        asked.append(start_ms)
        return original(source, symbol, start_ms, end_ms)

    monkeypatch.setattr(store, "executions", spy)
    # 前回除いた分と、新しい分だけを作る
    assert rebuild_execution_bars(store, "BTC_JPY", later) >= 4
    starts = [b.start_ms for b in store.bars("bitflyer", "BTC_JPY", "trade", 0, 10**15)]
    assert starts == [minute - k * 60_000 for k in range(8, 0, -1)] + [
        minute,
        minute + 60_000,
        minute + 120_000,
    ]
    assert min(asked) >= minute - 60_000


def test_rebuild_includes_filled_older_gap(store):
    api = FakeApi(history(10))
    api.fail_on = 3
    with pytest.raises(OSError):
        backfill_executions(api, store, "BTC_JPY", NOW)
    backfill_executions(FakeApi(history(10)), store, "BTC_JPY", NOW)
    assert rebuild_execution_bars(store, "BTC_JPY", NOW) > 0
    oldest = min(r.ts_ms for r in history(10))
    first_bar = store.bars("bitflyer", "BTC_JPY", "trade", 0, 10**15)[0]
    assert first_bar.start_ms == oldest - oldest % 60_000 + 60_000


def test_rebuild_without_data(store):
    assert rebuild_execution_bars(store, "BTC_JPY", NOW) == 0
