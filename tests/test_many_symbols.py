import asyncio
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosedError

from fx_trader import cli
from fx_trader.backfill import backfill_klines
from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.http import FetchError, HttpStatusError
from fx_trader.models import Bar, to_ms
from fx_trader.recorder import record_stream
from fx_trader.sources import SourceError, SourceRejected, gmo
from fx_trader.storage import Store

D = Decimal
DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
NOW = to_ms(datetime(2026, 11, 27, 12, 0, 30, tzinfo=UTC))  # 営業日は11月27日
STAMP = "2026-11-27T12:00:00.000Z"
SYMBOLS = ("USD_JPY", "EUR_JPY", "GBP_JPY")
MESSAGE = json.dumps(
    {"symbol": "USD_JPY", "bid": "100", "ask": "101", "timestamp": STAMP, "status": "OPEN"}
)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


# 購読の送信


class Socket:
    """受信のたびに他の処理へ順番を渡す、偽の接続。"""

    def __init__(self, events, messages, fail_send=None):
        self.events = events
        self.messages = list(messages)
        self.fail_send = fail_send

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, text):
        symbol = json.loads(text)["symbol"]
        if symbol == self.fail_send:
            raise OSError("送信できません")
        self.events.append(("send", symbol))

    async def recv(self):
        await asyncio.sleep(0)
        item = self.messages.pop(0)
        if isinstance(item, BaseException):
            raise item
        self.events.append(("recv",))
        return item


class Sink:
    def accept(self, quote):
        pass


def run_stream(sockets, before_sleep):
    """接続を順に使い、使い切った後の再接続の待ちで停止する。"""
    events = sockets[0].events
    connected = []

    async def main_task():
        stop = asyncio.Event()

        def connect():
            connected.append(sockets[len(connected)])
            events.append(("connect",))
            return connected[-1]

        async def sleep(seconds):
            if seconds == 1.1:
                await before_sleep(events)
                events.append(("sleep", seconds))
            elif len(connected) == len(sockets):
                stop.set()

        await record_stream(connect, SYMBOLS, Sink(), stop, recv_timeout_s=1.0, sleep=sleep)
        # 購読を送る処理が残っていないこと
        assert len(asyncio.all_tasks()) == 1

    asyncio.run(asyncio.wait_for(main_task(), 5))
    return connected


def closed():
    return ConnectionClosedError(None, None)


async def at_once(events):
    pass


def test_waits_before_every_subscription():
    events = []
    run_stream([Socket(events, [MESSAGE, closed()]), Socket(events, [MESSAGE, closed()])], at_once)
    sent = [event for event in events if event[0] != "recv"]
    one = [("connect",)]
    for symbol in SYMBOLS:
        one += [("sleep", 1.1), ("send", symbol)]
    # 接続し直した直後の送信も、間隔を空ける
    assert sent == one * 2


def test_receives_while_subscribing():
    events = []

    async def stall_after_first(events):
        # 2件目の購読の待ちが終わらない
        if any(event[0] == "send" for event in events):
            await asyncio.Event().wait()

    run_stream([Socket(events, [MESSAGE, MESSAGE, MESSAGE, closed()])], stall_after_first)
    assert [event for event in events if event[0] == "send"] == [("send", "USD_JPY")]
    assert events.count(("recv",)) == 3


def test_reconnects_when_subscription_fails():
    events = []
    broken = Socket(events, [MESSAGE] * 100, fail_send="EUR_JPY")
    connected = run_stream([broken, Socket(events, [MESSAGE, closed()])], at_once)
    assert len(connected) == 2
    assert broken.messages  # 受信を使い切る前に接続し直す


# RESTの回数と保存の間隔


def test_bitflyer_calls_stay_under_the_limit():
    # 公開APIは同じIPから5分間で500回まで。現在価格と約定履歴の合計に余裕を残す
    calls = 300 / cli._BITFLYER_TICKER_INTERVAL_S + 300 / cli._BITFLYER_HISTORY_INTERVAL_S
    assert calls <= 460


def test_default_quote_interval():
    assert load_config(DEFAULT).quote_min_interval_ms == 10_000


def test_broken_crypto_ticker_does_not_stop_others():
    good = {"ask": "101", "bid": "100", "timestamp": STAMP}
    payload = {
        "status": 0,
        "data": [{**good, "symbol": "BTC"}, {**good, "symbol": "NEW", "bid": "0"}],
    }
    assert [q.symbol for q in gmo.parse_crypto_tickers(payload, ["BTC", "NEW"])] == ["BTC"]
    with pytest.raises(SourceError):
        gmo.parse_crypto_tickers(payload, ["NEW"])


# 足の取り込みの飛ばし


def test_failed_status_is_a_rejection():
    with pytest.raises(SourceRejected):
        gmo.parse_klines({"status": 1}, source="gmo_fx", symbol="X", price_type="bid")
    for payload in ({"status": 0, "data": {}}, {}, []):
        with pytest.raises(SourceError) as shape:
            gmo.parse_klines(payload, source="gmo_fx", symbol="X", price_type="bid")
        assert not isinstance(shape.value, SourceRejected)


def day_bar(day):
    start = to_ms(datetime(day.year, day.month, day.day, tzinfo=UTC))
    return Bar("gmo_crypto", "NEW", start, "trade", D(1), D(1), D(1), D(1), "broker")


def listed_from(first, asked, error=None):
    def fetch(day):
        asked.append(day)
        if day < first:
            raise error or SourceRejected("失敗の応答です")
        return [day_bar(day)]

    return fetch


def run(store, fetch, start=date(2026, 10, 1), end=date(2026, 10, 31), **options):
    return backfill_klines(
        fetch, store, key="gmo_crypto:NEW:trade", start=start, end=end, now_ms=NOW, **options
    )


@pytest.mark.parametrize(
    "error",
    [None, HttpStatusError(404, "u"), HttpStatusError(400, "u")],
    ids=["status", "404", "400"],
)
def test_skips_days_before_listing(store, error):
    asked = []
    result = run(store, listed_from(date(2026, 10, 20), asked, error))
    assert (result.errors, result.days, result.bars) == ([], 12, 12)
    [note] = result.notes
    assert "20261001" in note and "20261019" in note and "19日" in note
    # 確かめの呼び出しは1回(終了日に足がある)
    assert len(asked) == 31 + 1


def test_rerun_skips_days_before_listing(store):
    run(store, listed_from(date(2026, 10, 20), []))
    asked = []
    result = run(store, listed_from(date(2026, 10, 20), asked), end=date(2026, 11, 2))
    assert (result.errors, result.days) == ([], 2)
    # 後の日が完了しているので、確かめの呼び出しはしない。飛ばした日は次も確かめる
    assert asked == [date(2026, 10, d) for d in range(1, 20)] + [
        date(2026, 11, 1),
        date(2026, 11, 2),
    ]


def test_scattered_failures_do_not_add_up_while_skipping(store):
    def fetch(day):
        if day >= date(2026, 10, 30):
            return [day_bar(day)]
        # 上場の前の期間に、離れた日の接続の失敗が混じる
        if day.day > 10 and day.day % 2:
            raise FetchError("切断")
        raise SourceRejected("失敗の応答です")

    result = run(store, fetch)
    assert (len(result.errors), result.days) == (10, 2)


def test_series_without_bars_stops_early_with_reason(store):
    asked = []
    result = run(store, listed_from(date(2027, 1, 1), asked))
    # 10日の失敗と、終了日からさかのぼる8日の確かめ
    assert len(asked) == 18
    assert len(result.errors) == 10
    [note] = result.notes
    assert "飛ばします" in note and "最近の日にも足がありません" in note


def test_rejections_after_data_still_stop(store):
    asked = []

    def fetch(day):
        asked.append(day)
        if day > date(2026, 10, 3):
            raise SourceRejected("メンテナンス")
        return [day_bar(day)]

    result = run(store, fetch)
    assert (len(asked), len(result.errors)) == (13, 10)
    assert "10日続けて失敗" in result.notes[0]


@pytest.mark.parametrize(
    "error",
    [FetchError("切断"), SourceError("形が違う"), HttpStatusError(403, "u")],
    ids=["network", "shape", "403"],
)
def test_other_failures_before_data_still_stop(store, error):
    asked = []
    result = run(store, listed_from(date(2026, 10, 20), asked, error))
    assert (len(asked), len(result.errors)) == (10, 10)


def test_empty_series_reports_reason(store):
    result = run(store, lambda day: [], date(2026, 10, 1), date(2026, 10, 12))
    assert (result.days, result.bars, result.errors) == (12, 0, [])
    assert "足がありません" in result.notes[0]


# コマンド


@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    text = text.replace('"data/fx_trader.sqlite3"', json.dumps(db))
    text = text.replace("history_days = 2100", "history_days = 12")
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_backfill_command_skips_symbol_without_bars(config_path, capsys):
    seen = []

    def get(url, params):
        seen.append(params["symbol"])
        if params["symbol"] == "USD_JPY":
            return {"status": 1, "messages": [{"message_code": "ERR-TEST"}]}
        return {"status": 0, "data": []}

    code = main(["--config", str(config_path), "backfill"], get=get, now_ms=NOW)
    captured = capsys.readouterr()
    assert code == 1
    assert "gmo_fx:USD_JPY:bid: 最近の日にも足がありません" in captured.out
    assert "gmo_crypto:ETH_JPY:trade: 取得した13日に足がありません" in captured.out
    assert "ETH_JPY" in seen


def test_backfill_bitflyer_skips_products_without_history(config_path, capsys):
    def get(url, params):
        product = params["product_code"]
        if product == "BTC_JPY":
            return []
        if product == "ETH_JPY":
            raise HttpStatusError(400, url)
        if "before" in params:
            return []
        return [{"id": 5, "price": 100, "size": 1, "exec_date": STAMP}]

    code = main(["--config", str(config_path), "backfill-bitflyer"], get=get, now_ms=NOW)
    captured = capsys.readouterr()
    assert code == 1
    assert "BTC_JPY: 約定がないため飛ばしました" in captured.out
    assert "ETH_JPY: 失敗: HTTP 400" in captured.err
    assert "FX_BTC_JPY: 約定 1件を追加" in captured.out
