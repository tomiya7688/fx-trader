import csv
import weakref
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader import reports
from fx_trader.config import load_config
from fx_trader.market_hours import is_open
from fx_trader.models import Bar, to_ms
from fx_trader.quality import assess
from fx_trader.storage import Store

JST = timezone(timedelta(hours=9))
D = Decimal
HOLIDAYS = ("01-01", "12-25")


def jst(month, day, hour=0, minute=0, year=2026):
    return to_ms(datetime(year, month, day, hour, minute, tzinfo=JST))


def test_market_hours():
    assert is_open("gmo_fx", jst(11, 27, 23), HOLIDAYS)  # 金曜
    assert is_open("gmo_fx", jst(11, 28, 4, 59), HOLIDAYS)
    assert not is_open("gmo_fx", jst(11, 28, 5), HOLIDAYS)  # 土曜
    assert not is_open("gmo_fx", jst(11, 29, 12), HOLIDAYS)
    assert not is_open("histdata", jst(11, 30, 6, 59), HOLIDAYS)
    assert is_open("gmo_fx", jst(11, 30, 7), HOLIDAYS)  # 月曜
    assert not is_open("gmo_fx", jst(12, 25, 12), HOLIDAYS)
    assert is_open("gmo_crypto", jst(11, 28, 8, 59), HOLIDAYS)
    assert not is_open("gmo_crypto", jst(11, 28, 9), HOLIDAYS)
    assert not is_open("gmo_crypto", jst(11, 28, 10, 59), HOLIDAYS)
    assert is_open("gmo_crypto", jst(11, 28, 11), HOLIDAYS)
    assert is_open("gmo_crypto", jst(12, 25, 12), HOLIDAYS)
    assert not is_open("bitflyer", jst(11, 27, 4, 5), HOLIDAYS)
    assert is_open("bitflyer", jst(11, 27, 4, 10), HOLIDAYS)


def bar(start_ms, close="100"):
    value = D(close)
    return Bar("gmo_fx", "USD_JPY", start_ms, "bid", value, value, value, value, "broker")


# 木曜7時から24時間。FXはずっと開いている
START = jst(11, 26, 7)
END = START + 86_400_000


def check(bars, **options):
    options = {
        "source": "gmo_fx",
        "end_ms": END,
        "required_days": 1,
        "max_missing_ratio": 0.01,
        "jump_ratio": 0.05,
        "fx_holidays": HOLIDAYS,
        **options,
    }
    return assess(bars, **options)


def day_bars(skip=()):
    return [bar(START + i * 60_000) for i in range(1440) if i not in skip]


def test_missing_ratio():
    full = check(day_bars())
    assert (full.expected, full.present, full.gaps, full.eligible) == (1440, 1440, [], True)
    assert check(day_bars(skip=range(100, 114))).eligible
    report = check(day_bars(skip=range(100, 115)))
    assert not report.eligible
    assert report.gaps == [(START + 100 * 60_000, START + 115 * 60_000)]
    assert "欠け" in report.reasons[0]


def test_gap_at_the_edges_and_closed_minutes():
    report = check(day_bars(skip=[0, 1439]))
    assert report.gaps == [(START, START + 60_000), (END - 60_000, END)]
    # 閉場中の足は数えず、閉場をまたぐ欠けは1つにまとめる
    saturday = jst(11, 28, 4)
    monday = jst(11, 30, 8)
    bars = [bar(saturday), bar(jst(11, 28, 12)), bar(monday - 60_000)]
    report = check(bars, end_ms=monday, required_days=3)
    # 金曜8時から土曜5時までの1260分と、月曜7時から8時までの60分
    assert (report.expected, report.present) == (1320, 2)
    assert report.gaps == [
        (jst(11, 27, 8), saturday),
        (saturday + 60_000, monday - 60_000),
    ]


def test_short_history():
    report = check(day_bars()[-60:], required_days=30)
    assert any("期間" in reason for reason in report.reasons)
    empty = check([])
    assert (empty.present, empty.eligible) == (0, False)
    assert empty.missing_ratio == 1.0


def test_jumps():
    bars = [bar(START, "100"), bar(START + 60_000, "105"), bar(START + 120_000, "110.3")]
    assert check(bars).jumps == [START + 120_000]


DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
# write_qualityが判定する順の系列
SERIES = [
    ("gmo_fx", "USD_JPY", "bid"),
    ("gmo_fx", "USD_JPY", "ask"),
    ("gmo_fx", "EUR_JPY", "bid"),
    ("gmo_fx", "EUR_JPY", "ask"),
    ("gmo_crypto", "BTC", "trade"),
    ("bitflyer", "BTC_JPY", "trade"),
]


@pytest.fixture
def quality_run(tmp_path):
    """USD/JPYだけに足がある保存先と、write_qualityを実行する関数。"""
    config = replace(
        load_config(DEFAULT),
        gmo_fx_symbols=("USD_JPY", "EUR_JPY"),
        gmo_crypto_symbols=("BTC",),
        bitflyer_products=("BTC_JPY",),
        yahoo_jp_symbols=(),
        yahoo_us_symbols=(),
        required_days=1,
    )
    bids = [bar(START + i * 60_000, "110" if i == 300 else "100") for i in range(1440)]
    prices = {300: "111", 400: "99"}
    asks = [
        replace(bar(START + i * 60_000, prices.get(i, "101")), price_type="ask")
        for i in range(1440)
    ]
    directory = tmp_path / "reports"
    with Store(tmp_path / "t.sqlite3") as store:
        store.upsert_bars([b for i, b in enumerate(bids) if i not in range(100, 110)])
        store.upsert_bars([b for i, b in enumerate(asks) if i not in range(200, 205)])
        yield store, directory, lambda: reports.write_quality(store, config, directory, END)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.reader(file))


def test_quality_reports_content(quality_run):
    _, directory, run = quality_run
    lines = run()
    assert len(lines) == 4
    assert sorted(p.name for p in directory.iterdir()) == [
        "anomalies-20261127.csv",
        "gaps-20261127.csv",
        "quality-20261127.csv",
    ]

    def gap(series, start, end):
        minutes = str((end - start) // 60_000)
        return [*series, reports.jst_text(start), reports.jst_text(end), minutes]

    def minute(i):
        return START + i * 60_000

    assert read_csv(directory / "gaps-20261127.csv") == [
        ["source", "symbol", "price_type", "start_jst", "end_jst", "minutes"],
        gap(SERIES[0], minute(100), minute(110)),
        gap(SERIES[1], minute(200), minute(205)),
        gap(SERIES[2], START, END),
        gap(SERIES[3], START, END),
        gap(SERIES[4], START, END),
        gap(SERIES[5], END - 30 * 86_400_000, END),
    ]
    jumps = [
        [*series, reports.jst_text(minute(i)), "大きな値動き"]
        for series in SERIES[:2]
        for i in (300, 301)
    ]
    assert read_csv(directory / "anomalies-20261127.csv") == [
        ["source", "symbol", "price_type", "start_jst", "kind"],
        *jumps,
        [*SERIES[1], reports.jst_text(minute(400)), "売値が買値を下回る"],
    ]
    results = read_csv(directory / "quality-20261127.csv")
    assert [tuple(row[:3]) for row in results[1:]] == SERIES
    assert results[1][3:8] == ["1", "1440", "1430", "0.0069", "yes"]


def test_quality_writes_each_series_before_reading_the_next(quality_run, monkeypatch):
    store, _, run = quality_run
    events = []
    original_bars, original_writer = store.iter_bars, csv.writer

    def spy_bars(source, symbol, price_type, start_ms, end_ms):
        if start_ms == 0:
            events.append(("read", source, symbol, price_type))
        return original_bars(source, symbol, price_type, start_ms, end_ms)

    class SpyWriter:
        def __init__(self, file):
            self.writer = original_writer(file)

        def writerow(self, row):
            # 欠けは6列、異常は5列。見出しは除く
            if len(row) in (5, 6) and row[0] != "source":
                events.append(("row", *row[:3]))
            self.writer.writerow(row)

        def writerows(self, rows):
            for row in rows:
                self.writerow(row)

    class Tracked(list):
        pass

    alive = []
    original_assess = reports.assess

    def spy_assess(*args, **options):
        # 前の系列の欠けの一覧を持ち続けない
        assert [ref for ref in alive if ref() is not None] == []
        report = original_assess(*args, **options)
        gaps = Tracked(report.gaps)
        alive.append(weakref.ref(gaps))
        return replace(report, gaps=gaps)

    monkeypatch.setattr(store, "iter_bars", spy_bars)
    monkeypatch.setattr(reports.csv, "writer", SpyWriter)
    monkeypatch.setattr(reports, "assess", spy_assess)
    run()
    current, rows = None, 0
    for kind, *series in events:
        if kind == "read":
            current = series
        else:
            assert series == current
            rows += 1
    assert rows == 11  # 欠け6件と異常5件


def test_quality_failure_keeps_the_previous_files(quality_run, monkeypatch):
    store, directory, run = quality_run
    run()
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    original = store.iter_bars

    def broken(source, *args):
        if source == "gmo_crypto":
            raise OSError("読めません")
        return original(source, *args)

    monkeypatch.setattr(store, "iter_bars", broken)
    with pytest.raises(OSError):
        run()
    # 途中の失敗で、書きかけのファイルを残さない
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before


def stock_bar(start_ms, symbol="7203.T"):
    value = D("100")
    return Bar("yahoo", symbol, start_ms, "trade", value, value, value, value, "file")


def stock_exchanges():
    from fx_trader.equities import build_exchanges

    return build_exchanges(load_config(Path(__file__).parent.parent / "config" / "default.toml"))


def jp_day_minutes(day=24):
    # 日本取引所の1日の立会の分(昼休みと引けの板寄せを除く)。日本時間9時から15時25分
    for clock in range(9 * 60, 15 * 60 + 25):
        if 11 * 60 + 30 <= clock < 12 * 60 + 30:
            continue
        yield jst(11, day, clock // 60, clock % 60)


def assess_stock(bars, exchange, **options):
    options = {
        "source": "yahoo",
        "end_ms": jst(11, 25, 15, 30),
        "required_days": 1,
        "max_missing_ratio": 0.01,
        "jump_ratio": 0.05,
        "fx_holidays": HOLIDAYS,
        "exchange": exchange,
    } | options
    return assess(bars, **options)


def test_stock_session_is_not_counted_as_missing():
    jp = stock_exchanges()["jpx"]
    bars = [stock_bar(start) for start in jp_day_minutes(25)]
    report = assess_stock(bars, jp)
    # 昼休み、時間外、前日の分は欠けにしない
    assert (report.expected, report.present, report.gaps) == (325, 325, [])
    assert report.eligible


def test_stock_missing_inside_session_is_counted():
    jp = stock_exchanges()["jpx"]
    starts = list(jp_day_minutes(25))
    bars = [stock_bar(start) for start in starts[:10] + starts[13:]]
    report = assess_stock(bars, jp, max_missing_ratio=0.005)
    assert report.expected - report.present == 3
    assert report.gaps == [(starts[10], starts[10] + 3 * 60_000)]
    assert not report.eligible


def test_stock_holiday_is_not_missing():
    jp = stock_exchanges()["jpx"]
    # 11月23日は休場。丸1日の足がなくても欠けにしない
    report = assess_stock([], jp, end_ms=jst(11, 23, 23, 59), required_days=1)
    assert report.expected == 0


def test_stock_bar_outside_session_is_ignored():
    jp = stock_exchanges()["jpx"]
    bars = [stock_bar(start) for start in jp_day_minutes(25)] + [stock_bar(jst(11, 25, 15, 30))]
    report = assess_stock(bars, jp, end_ms=jst(11, 25, 16, 0))
    assert (report.expected, report.present) == (325, 325)


def test_stock_missing_is_measured_from_the_first_bar():
    jp = stock_exchanges()["jpx"]
    bars = [stock_bar(start) for start in jp_day_minutes(25)]
    options = {"required_days": 3, "end_ms": jst(11, 25, 15, 30)}
    whole = assess_stock(bars, jp, **options)
    assert whole.missing_ratio > 0.4
    since = assess_stock(bars, jp, measure_from_first=True, **options)
    assert (since.expected, since.present) == (325, 325) and since.eligible


def test_stock_quality_is_written_in_the_report(tmp_path):
    config = load_config(Path(__file__).parent.parent / "config" / "default.toml")
    config = replace(
        config,
        gmo_fx_symbols=("USD_JPY",),
        gmo_crypto_symbols=("BTC",),
        bitflyer_products=("BTC_JPY",),
        yahoo_jp_symbols=("7203.T",),
        yahoo_us_symbols=("SPY",),
        required_days=1,
    )
    with Store(tmp_path / "t.sqlite3") as store:
        store.upsert_bars([stock_bar(start) for start in jp_day_minutes(25)])
        lines = reports.write_quality(store, config, tmp_path / "r", jst(11, 25, 15, 30))
    text = "\n".join(lines)
    assert "yahoo 7203.T: 対象=" in text and "yahoo SPY: 対象=" in text
    rows = (tmp_path / "r" / "quality-20261125.csv").read_text(encoding="utf-8-sig")
    assert "yahoo,7203.T,trade," in rows


# {
#   "責務": {
#     "test_symbol_quality_matches_the_report":
#       "銘柄の品質の判定がレポートと同じ基準であることを確かめる"
#   },
#   "処理": ["合格、対象外、参考、判定できない取得元を調べる"],
#   "引数": {"quality_run": "保存先と実行の関数"},
#   "戻り値": []
# }
def test_symbol_quality_matches_the_report(quality_run):
    store, directory, run = quality_run
    run()
    config = replace(load_config(DEFAULT), required_days=1)

    found = reports.symbol_quality(store, config, "gmo_fx", "USD_JPY", END)

    assert (found["source"], found["symbol"], found["verdict"]) == ("gmo_fx", "USD_JPY", "yes")
    assert [row["price_type"] for row in found["series"]] == ["bid", "ask"]
    bid = found["series"][0]
    assert (bid["days"], bid["expected"], bid["present"], bid["reasons"]) == (1, 1440, 1430, [])
    assert bid["missing_ratio"] == pytest.approx(10 / 1440)
    missing = reports.symbol_quality(store, config, "gmo_fx", "EUR_JPY", END)
    assert missing["verdict"] == "no"
    assert any("欠け" in reason for reason in missing["series"][0]["reasons"])
    # bitFlyerは期間が短いため、レポートと同じく参考の判定にする
    reference = reports.symbol_quality(store, config, "bitflyer", "BTC_JPY", END)
    assert reference["verdict"] == "reference"
    assert reference["series"][0]["days"] == 30
    with pytest.raises(ValueError, match="品質を判定できない"):
        reports.symbol_quality(store, config, "fxcm", "USD_JPY", END)


# {
#   "責務": {
#     "test_read_quality_returns_the_latest_report": "最新の品質のレポートを読むことを確かめる"
#   },
#   "処理": ["古いファイルと新しいレポートを置いて、読んだ値を比べる"],
#   "引数": {"quality_run": "保存先と実行の関数"},
#   "戻り値": []
# }
def test_read_quality_returns_the_latest_report(quality_run):
    store, directory, run = quality_run
    assert reports.read_quality(directory) == (None, [])
    directory.mkdir()
    (directory / "quality-20200101.csv").write_text("old", encoding="utf-8")
    run()
    config = replace(load_config(DEFAULT), required_days=1)

    name, found = reports.read_quality(directory)

    assert name == "quality-20261127.csv"
    by_key = {(item["source"], item["symbol"]): item for item in found}
    expected = reports.symbol_quality(store, config, "gmo_fx", "EUR_JPY", END)
    shown = by_key[("gmo_fx", "EUR_JPY")]
    assert shown["verdict"] == expected["verdict"]
    for old, new in zip(shown["series"], expected["series"], strict=True):
        assert old["missing_ratio"] == pytest.approx(new["missing_ratio"], abs=1e-4)
        assert {**old, "missing_ratio": 0} == {**new, "missing_ratio": 0}
    assert by_key[("bitflyer", "BTC_JPY")]["verdict"] == "reference"


# {
#   "責務": {
#     "test_read_quality_ignores_a_broken_report":
#       "壊れた品質のレポートは記録なしにすることを確かめる"
#   },
#   "処理": ["壊れた内容のファイルを読む"],
#   "引数": {"tmp_path": "一時フォルダ", "content": "ファイルの内容"},
#   "戻り値": []
# }
@pytest.mark.parametrize("content", [b"", b"a,b\n1,2\n", b"\xff\xfe\x00"])
def test_read_quality_ignores_a_broken_report(tmp_path, content):
    (tmp_path / "quality-20261127.csv").write_bytes(content)
    assert reports.read_quality(tmp_path) == (None, [])


# {
#   "責務": {"test_quality_series_lists_the_configured_symbols": "設定の銘柄の一覧を確かめる"},
#   "処理": ["取得元ごとの順を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_quality_series_lists_the_configured_symbols():
    config = replace(
        load_config(DEFAULT),
        gmo_fx_symbols=("USD_JPY",),
        gmo_crypto_symbols=("BTC",),
        bitflyer_products=("ETH_BTC",),
        yahoo_jp_symbols=(),
        yahoo_us_symbols=(),
    )
    assert reports.quality_series(config) == [
        ("gmo_fx", "USD_JPY"),
        ("gmo_crypto", "BTC"),
        ("bitflyer", "ETH_BTC"),
    ]
