import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader.backfill import backfill_yahoo
from fx_trader.config import load_config
from fx_trader.equities import build_exchanges
from fx_trader.http import FetchError, HttpStatusError, RateLimitedError
from fx_trader.models import to_ms
from fx_trader.recorder import poll_yahoo
from fx_trader.sources import SourceError, SourceRejected
from fx_trader.sources.yahoo import (
    BASE_URL,
    THROTTLE_WAITS_S,
    USER_AGENT,
    YahooThrottled,
    fetch_chart,
    fetch_with_backoff,
    parse_chart,
    source_for,
)
from fx_trader.storage import Store

D = Decimal
FIXTURES = Path(__file__).parent / "fixtures" / "yahoo"
EXCHANGES = build_exchanges(load_config(Path(__file__).parent.parent / "config" / "default.toml"))
US, JP = EXCHANGES["us"], EXCHANGES["jpx"]


def payload(name):
    # 実際の取得と同じく、小数をDecimalで読む
    text = (FIXTURES / name).read_text(encoding="utf-8")
    return json.loads(text, parse_float=D)


def utc(month, day, hour, minute=0, second=0):
    return to_ms(datetime(2026, month, day, hour, minute, second, tzinfo=UTC))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.sqlite3") as opened:
        yield opened


def test_user_agent_is_honest():
    assert USER_AGENT == "fx-trader/0.1 (personal research)"
    assert BASE_URL == "https://query1.finance.yahoo.com/v8/finance/chart/"
    assert (source_for("1m"), source_for("5m"), source_for("1d")) == (
        "yahoo",
        "yahoo_5m",
        "yahoo_1d",
    )
    with pytest.raises(ValueError):
        source_for("1h")


def test_parse_us_chart():
    chart = parse_chart(payload("spy_1m.json"), "SPY", "1m", exchange=US)
    assert chart.skipped == 0
    # 値のない分は取引がなかった分として飛ばす
    assert [bar.start_ms for bar in chart.bars] == [
        utc(11, 24, 14, 30),
        utc(11, 24, 14, 31),
        utc(11, 24, 14, 33),
        utc(11, 24, 14, 34),
    ]
    first = chart.bars[0]
    assert (first.source, first.symbol, first.price_type, first.origin) == (
        "yahoo",
        "SPY",
        "trade",
        "file",
    )
    # float32由来の長い小数は4桁に丸める
    assert first.open == D("680.1100")
    assert (first.high, first.low, first.close) == (D("680.3"), D("680.05"), D("680.25"))
    assert first.volume == D(120000)
    assert chart.bars[-1].volume == D(0)


def test_parse_japan_chart_and_summer_time():
    chart = parse_chart(payload("7203t_1m.json"), "7203.T", "1m", exchange=JP)
    assert len(chart.bars) == 4 and chart.bars[0].start_ms == utc(11, 24, 0, 0)
    summer = parse_chart(payload("spy_1m_summer.json"), "SPY", "1m", exchange=US)
    assert summer.bars[0].start_ms == utc(7, 1, 13, 30)


def test_empty_rows_do_not_count_in_the_time_basis_check():
    # 日本の昼休みなど、値のない行が多くても、値のある足が取引時間に入っていれば取り込む
    data = payload("7203t_1m.json")
    result = data["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    for minute in range(31, 51):
        result["timestamp"].append(utc(11, 24, 2, minute) // 1000)
        for name in quote:
            quote[name].append(None)
    chart = parse_chart(data, "7203.T", "1m", exchange=JP)
    assert len(chart.bars) == 4


def test_bad_row_is_skipped_and_counted():
    chart = parse_chart(payload("spy_1m_bad_row.json"), "SPY", "1m", exchange=US)
    assert chart.skipped == 1 and len(chart.bars) == 3


# {
#   "責務": {"test_non_finite_row_is_skipped_not_whole_chart": "非有限の値は1行だけを除く"},
#   "処理": [
#     "正常な応答の足の数と飛ばした数を取る",
#     "1行の1項目だけを有限でない値にして解析する",
#     "その行だけが増えて、他の足は残ることを確かめる"
#   ],
#   "引数": {"field": "壊す項目", "value": "有限でない値"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("volume", D("NaN")),
        ("volume", "NaN"),
        ("volume", D("Infinity")),
        ("close", D("NaN")),
        ("open", D("Infinity")),
    ],
)
def test_non_finite_row_is_skipped_not_whole_chart(field, value):
    good = parse_chart(payload("spy_1m.json"), "SPY", "1m", exchange=US)
    broken = payload("spy_1m.json")
    broken["chart"]["result"][0]["indicators"]["quote"][0][field][1] = value
    chart = parse_chart(broken, "SPY", "1m", exchange=US)
    assert len(chart.bars) == len(good.bars) - 1
    assert chart.skipped == good.skipped + 1


def test_non_numeric_value_still_fails_whole_chart():
    # 数値として読めない値は行の欠けではなく形の違いなので、応答全体を失敗にする
    broken = payload("spy_1m.json")
    broken["chart"]["result"][0]["indicators"]["quote"][0]["volume"][1] = "abc"
    with pytest.raises(SourceError):
        parse_chart(broken, "SPY", "1m", exchange=US)


def test_time_basis_is_checked():
    # 時刻が9時間ずれた応答は、取引時間の外に出るため取り込まない
    shifted = payload("spy_1m.json")
    result = shifted["chart"]["result"][0]
    result["timestamp"] = [stamp + 9 * 3600 for stamp in result["timestamp"]]
    with pytest.raises(SourceError, match="時刻の基準"):
        parse_chart(shifted, "SPY", "1m", exchange=US)

    zone = payload("spy_1m.json")
    zone["chart"]["result"][0]["meta"]["exchangeTimezoneName"] = "Asia/Tokyo"
    with pytest.raises(SourceError, match="タイムゾーン"):
        parse_chart(zone, "SPY", "1m", exchange=US)

    # 夏時間なのに標準時の差を名乗る応答
    offset = payload("spy_1m_summer.json")
    offset["chart"]["result"][0]["meta"]["gmtoffset"] = -18000
    with pytest.raises(SourceError, match="gmtoffset"):
        parse_chart(offset, "SPY", "1m", exchange=US)

    # 分の境界でない時刻
    odd = payload("spy_1m.json")
    odd["chart"]["result"][0]["timestamp"][0] += 1
    with pytest.raises(SourceError, match="分の境界"):
        parse_chart(odd, "SPY", "1m", exchange=US)


def test_shape_errors():
    with pytest.raises(SourceError, match="Not Found"):
        parse_chart(payload("not_found.json"), "SPY", "1m", exchange=US)
    with pytest.raises(SourceError, match="シンボル"):
        parse_chart(payload("spy_1m.json"), "QQQ", "1m", exchange=US)
    with pytest.raises(SourceError, match="粒度"):
        parse_chart(payload("spy_1d.json"), "SPY", "1m", exchange=US)
    broken = payload("spy_1m.json")
    del broken["chart"]["result"][0]["indicators"]
    for bad in (broken, [], {"chart": {}}, {"chart": {"result": [], "error": None}}):
        with pytest.raises(SourceError):
            parse_chart(bad, "SPY", "1m", exchange=US)
    empty = payload("spy_1m.json")
    empty["chart"]["result"][0]["timestamp"] = []
    for name in ("open", "high", "low", "close", "volume"):
        empty["chart"]["result"][0]["indicators"]["quote"][0][name] = []
    with pytest.raises(SourceError, match="足がありません"):
        parse_chart(empty, "SPY", "1m", exchange=US)
    short = payload("spy_1m.json")
    short["chart"]["result"][0]["indicators"]["quote"][0]["open"] = [D(1)]
    with pytest.raises(SourceError, match="長さ"):
        parse_chart(short, "SPY", "1m", exchange=US)


def test_daily_chart_is_auxiliary():
    chart = parse_chart(payload("spy_1d.json"), "SPY", "1d")
    assert [bar.source for bar in chart.bars] == ["yahoo_1d", "yahoo_1d"]
    assert chart.bars[1].start_ms == utc(11, 24, 14, 30)


def test_fetch_chart_url_and_errors():
    seen = []

    def get(url, params):
        seen.append((url, params))
        return payload("spy_1m.json")

    chart = fetch_chart("SPY", "1m", get=get, exchange=US)
    assert len(chart.bars) == 4
    assert seen == [(BASE_URL + "SPY", {"interval": "1m", "range": "5d", "events": "split"})]
    five = payload("spy_1m.json")
    five["chart"]["result"][0]["meta"]["dataGranularity"] = "5m"
    fetch_chart("SPY", "5m", get=lambda url, params: (seen.append((url, params)), five)[1])
    assert seen[-1][1] == {"interval": "5m", "range": "60d", "events": "split"}

    def limited(url, params):
        raise RateLimitedError("429")

    with pytest.raises(YahooThrottled):
        fetch_chart("SPY", "1m", get=limited, exchange=US)

    def missing(url, params):
        raise HttpStatusError(404, url)

    with pytest.raises(SourceRejected):
        fetch_chart("ZZZZ", "1m", get=missing, exchange=US)

    def down(url, params):
        raise FetchError("down")

    with pytest.raises(FetchError):
        fetch_chart("SPY", "1m", get=down, exchange=US)


def test_backoff_waits_then_recovers_or_stops():
    assert THROTTLE_WAITS_S == (60.0, 120.0, 240.0)
    slept = []
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise YahooThrottled("429")
        return "ok"

    assert fetch_with_backoff(flaky, sleep=slept.append) == "ok"
    assert slept == [60.0, 120.0]

    slept.clear()

    def always():
        raise YahooThrottled("429")

    with pytest.raises(YahooThrottled):
        fetch_with_backoff(always, sleep=slept.append)
    assert slept == [60.0, 120.0, 240.0]


NOW = utc(11, 24, 14, 33, 30)


def fixture_fetch(name, symbol="SPY", exchange=US):
    def fetch(sym, interval):
        return parse_chart(payload(name), symbol, interval, exchange=exchange)

    return fetch


def test_backfill_saves_only_finished_bars_and_is_idempotent(store):
    fetch = fixture_fetch("spy_1m.json")
    result = backfill_yahoo(fetch, store, "SPY", NOW)
    assert (result.bars, result.skipped) == (2, 0)
    backfill_yahoo(fetch, store, "SPY", NOW)
    assert len(store.bars("yahoo", "SPY", "trade", 0, 10**15)) == 2
    backfill_yahoo(fetch, store, "SPY", NOW + 3_600_000)
    assert len(store.bars("yahoo", "SPY", "trade", 0, 10**15)) == 4
    assert store.import_log()[0][:2] == ("yahoo", "SPY")


def test_backfill_keeps_auxiliary_bars_apart(store):
    fetch = fixture_fetch("spy_1d.json")
    result = backfill_yahoo(fetch, store, "SPY", utc(11, 30, 0), interval="1d")
    assert result.bars == 2
    assert store.bars("yahoo", "SPY", "trade", 0, 10**15) == []
    assert len(store.bars("yahoo_1d", "SPY", "trade", 0, 10**15)) == 2


class Loop:
    """待ちの呼び出しを記録し、指定の回数で停止を指示する"""

    def __init__(self, stop, stop_after):
        self.stop, self.stop_after, self.sleeps = stop, stop_after, []

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        if len(self.sleeps) >= self.stop_after:
            self.stop.set()


def run_poll(store, fetch, now, stop_after, symbols=("SPY",)):
    async def go():
        stop = asyncio.Event()
        loop = Loop(stop, stop_after)
        await poll_yahoo(
            symbols,
            fetch,
            store,
            stop,
            exchange_of=lambda symbol: US if not symbol.endswith(".T") else JP,
            now_ms=lambda: now,
            interval_s=600.0,
            sleep=loop.sleep,
        )
        return loop.sleeps

    return asyncio.run(go())


def test_poll_saves_while_open(store):
    calls = []

    def fetch(symbol):
        calls.append(symbol)
        return parse_chart(payload("spy_1m.json"), "SPY", "1m", exchange=US)

    sleeps = run_poll(store, fetch, utc(11, 24, 15, 0), 2)
    # 立会中は周期ごとに取る
    assert calls == ["SPY", "SPY"] and sleeps == [600.0, 600.0]
    assert len(store.bars("yahoo", "SPY", "trade", 0, 10**15)) == 4


def test_poll_skips_closed_market_after_one_fetch(store):
    calls = []

    def fetch(symbol):
        calls.append(symbol)
        return parse_chart(payload("spy_1m.json"), "SPY", "1m", exchange=US)

    # 土曜。最初に1回だけ取り、閉じている間は取らない
    run_poll(store, fetch, utc(11, 28, 15, 0), 3)
    assert calls == ["SPY"]


def test_poll_backs_off_then_stops_on_persistent_429(store):
    def fetch(symbol):
        raise YahooThrottled("429")

    async def go():
        stop = asyncio.Event()
        loop = Loop(stop, 99)
        await poll_yahoo(
            ["SPY"],
            fetch,
            store,
            stop,
            exchange_of=lambda symbol: US,
            now_ms=lambda: utc(11, 24, 15, 0),
            interval_s=600.0,
            sleep=loop.sleep,
        )
        return loop.sleeps

    # 例外を出さずに、取得だけを止める。待ちは60、120、240秒
    assert asyncio.run(go()) == [60.0, 120.0, 240.0]


def test_poll_continues_after_one_symbol_fails(store):
    def fetch(symbol):
        if symbol == "QQQ":
            raise FetchError("down")
        return parse_chart(payload("spy_1m.json"), "SPY", "1m", exchange=US)

    run_poll(store, fetch, utc(11, 24, 15, 0), 1, symbols=("QQQ", "SPY"))
    assert len(store.bars("yahoo", "SPY", "trade", 0, 10**15)) == 4


# 分割の試験用の、日足の合成の応答(東京の9時=UTC0時の日足)
def split_payload(closes, split=None):
    day = 86_400
    stamps = [1_774_828_800 + day * index for index in range(len(closes))]
    result = {
        "meta": {"symbol": "1306.T", "dataGranularity": "1d"},
        "timestamp": stamps,
        "indicators": {
            "quote": [
                {
                    "open": list(closes),
                    "high": [c * D("1.01") for c in closes],
                    "low": [c * D("0.99") for c in closes],
                    "close": list(closes),
                    "volume": [1000] * len(closes),
                }
            ]
        },
    }
    if split is not None:
        index, numerator, denominator = split
        date = stamps[index]
        result["events"] = {
            "splits": {
                str(date): {
                    "date": date,
                    "numerator": numerator,
                    "denominator": denominator,
                    "splitRatio": f"{numerator}:{denominator}",
                }
            }
        }
    return {"chart": {"result": [result], "error": None}}


def day_moves(chart):
    closes = [float(bar.close) for bar in chart.bars]
    return [b / a - 1 for a, b in zip(closes, closes[1:], strict=False)]


def test_parse_chart_adjusts_unadjusted_split():
    # 10分割: 分割の前の足が未調整(3000円台)で、分割の日から300円台になる
    closes = [D("3000"), D("3030"), D("3060"), D("306"), D("309"), D("312")]
    chart = parse_chart(split_payload(closes, (3, 10, 1)), "1306.T", "1d")
    # 分割の日に-90%の見かけの動きが出ない
    assert max(abs(move) for move in day_moves(chart)) < 0.02
    assert chart.bars[0].close == D("300.0000")
    assert chart.bars[0].volume == D("10000")
    assert chart.bars[3].close == D("306.0000")


def test_parse_chart_adjusts_unadjusted_reverse_split():
    # 10株を1株に併合: 併合の前が未調整(100円台)で、併合の日から1000円台になる
    closes = [D("100"), D("101"), D("102"), D("1030"), D("1040")]
    chart = parse_chart(split_payload(closes, (3, 1, 10)), "1306.T", "1d")
    # 併合の日に+900%の見かけの動きが出ない
    assert max(abs(move) for move in day_moves(chart)) < 0.02
    assert chart.bars[0].close == D("1000.0000")


def test_parse_chart_repairs_double_adjusted_block_around_split():
    # 2026-04-01の1306.Tで実際に返った形: 前は調整済みで、分割の日と翌日だけ比でもう一度割られる
    closes = [D("382.7"), D("383.0"), D("37.64"), D("37.14"), D("389.2"), D("383.0")]
    chart = parse_chart(split_payload(closes, (2, 10, 1)), "1306.T", "1d")
    # 分割の前の全部の日を割ってしまわず、余分に割られた区間だけを戻す
    assert max(abs(move) for move in day_moves(chart)) < 0.05
    assert chart.bars[0].close == D("382.7000")
    assert chart.bars[2].close == D("376.4000")
    assert chart.bars[2].volume == D("100")
    assert chart.bars[4].close == D("389.2000")


def test_parse_chart_keeps_large_swing_unrelated_to_split_ratio():
    # 分割の日の近くの往復でも、比と大きさが合わない値動きは変えない
    closes = [D("300"), D("303"), D("200"), D("305"), D("306")]
    chart = parse_chart(split_payload(closes, (2, 10, 1)), "1306.T", "1d")
    assert [bar.close for bar in chart.bars] == [c.quantize(D("0.0001")) for c in closes]


def test_parse_chart_keeps_already_adjusted_split():
    # 取得元が調整済みの値を返した時は、二重に割らない
    closes = [D("300"), D("303"), D("306"), D("309")]
    chart = parse_chart(split_payload(closes, (2, 10, 1)), "1306.T", "1d")
    assert [bar.close for bar in chart.bars] == [c.quantize(D("0.0001")) for c in closes]
    assert max(abs(move) for move in day_moves(chart)) < 0.02


def test_settled_hours_makes_a_closed_daily_bar_usable_before_24_hours(store):
    # 米国株の日足は引け(21:00 UTC)で確定とみなす。
    # 24時間待たずに、引けた日の足が保存されることを確かめる
    fetch = fixture_fetch("spy_1d.json")
    close = utc(11, 24, 21, 0)
    result = backfill_yahoo(
        fetch, store, "SPY", close, interval="1d", settled_ms=int(6.5 * 3_600_000)
    )
    assert result.bars == 2
    assert len(store.bars("yahoo_1d", "SPY", "trade", 0, 10**15)) == 2


def test_default_settlement_still_waits_24_hours(store):
    # 省略時は従来どおり足の長さ(24時間)の後だけ確定とみなす
    fetch = fixture_fetch("spy_1d.json")
    close = utc(11, 24, 21, 0)
    result = backfill_yahoo(fetch, store, "SPY", close, interval="1d")
    assert result.bars == 1
