import json
import math
import urllib.parse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from fx_trader import cli
from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.http import FetchError, HttpStatusError
from fx_trader.predict import cot
from fx_trader.predict.cot import (
    CURRENCIES,
    CotRow,
    available_ms,
    fetch_cot,
    load_cot,
    pair_values,
    save_cot,
)

CONFIG = Path(__file__).parents[2] / "config"
DELAYS = (
    ("2013-10-01", "2013-11-05", "2013-11-12"),
    ("2018-12-18", "2019-03-05", "2019-03-12"),
    ("2023-01-31", "2023-03-14", "2023-03-28"),
    ("2025-09-30", "2025-12-16", "2025-12-30"),
)
DAY_MS = 86_400_000
# 合成の報告日の最初の火曜
FIRST = date(2024, 1, 2)
NOW = 1_800_000_000_000


# {
#   "責務": {"utc_ms": "UTCの0時のエポックミリ秒を返す"},
#   "処理": ["年月日の0時を数にする"],
#   "引数": {"year": "年", "month": "月", "day": "日"},
#   "戻り値": {"ms": "エポックミリ秒"}
# }
def utc_ms(year, month, day):
    return int(datetime(year, month, day, tzinfo=UTC).timestamp()) * 1000


# {
#   "責務": {"week": "合成の報告日を返す"},
#   "処理": ["最初の火曜から指定の週だけ進める"],
#   "引数": {"index": "週の番号"},
#   "戻り値": {"day": "報告日"}
# }
def week(index):
    return FIRST + timedelta(weeks=index)


# {
#   "責務": {"series": "1つの通貨の、差し引きの建玉の列から合成の行を作る"},
#   "処理": ["建玉の合計を1000にして、差し引きを買いと売りに分ける"],
#   "引数": {"currency": "通貨", "nets": "週ごとの買いから売りを引いた数"},
#   "戻り値": {"rows": "週の順の行"}
# }
def series(currency, nets):
    return [
        CotRow(week(i), currency, 500 + net, 500, 1000)
        for i, net in enumerate(nets)
        if net is not None
    ]


# {
#   "責務": {"deviation": "期待する偏差を、値の列から求める"},
#   "処理": ["最後の値から平均を引き、ばらつきで割る"],
#   "引数": {"values": "週の順の値"},
#   "戻り値": {"value": "偏差"}
# }
def deviation(values):
    return (values[-1] - np.mean(values)) / np.std(values)


# {
#   "責務": {"item": "取得元の応答の1行を作る"},
#   "処理": ["数を文字列にする"],
#   "引数": {"day": "報告日", "currency": "通貨", "changes": "差し替える項目"},
#   "戻り値": {"item": "応答の行"}
# }
def item(day, currency="JPY", **changes):
    values = {
        "cftc_contract_market_code": CURRENCIES[currency],
        "report_date_as_yyyy_mm_dd": f"{day}T00:00:00.000",
        "open_interest_all": "1000",
        "noncomm_positions_long_all": "300",
        "noncomm_positions_short_all": "100",
        "market_and_exchange_names": "synthetic",
    }
    return values | changes


# {
#   "責務": {"reader": "決めた応答を順に返す、仮の取得関数を作る"},
#   "処理": ["呼び出し先を覚えて、次の応答をJSONにして返す"],
#   "引数": {"pages": "応答の一覧", "seen": "呼び出し先を足す一覧"},
#   "戻り値": {"read": "取得関数"}
# }
def reader(pages, seen=None):
    waiting = list(pages)

    # {
    #   "責務": {"read": "次の応答を返す"},
    #   "処理": ["呼び出し先を覚えて、次の応答を返す"],
    #   "引数": {"url": "呼び出し先"},
    #   "戻り値": {"body": "本文"}
    # }
    def read(url):
        if seen is not None:
            seen.append(url)
        return json.dumps(waiting.pop(0)).encode()

    return read


# {
#   "責務": {"test_fetch_cot_reads_pages_and_checks_fields": "複数の応答を1つの一覧にする"},
#   "処理": ["上限の件数の応答の次を、位置をずらして読むことと、条件の指定を確かめる"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_fetch_cot_reads_pages_and_checks_fields(monkeypatch):
    monkeypatch.setattr(cot, "_PAGE_LIMIT", 2)
    pages = [
        [item("2026-03-03", "JPY"), item("2026-03-03", "EUR")],
        [item("2026-03-10", "AUD", noncomm_positions_long_all="0")],
    ]
    seen = []
    rows = fetch_cot(reader(pages, seen), date(2011, 1, 1))
    assert rows == [
        CotRow(date(2026, 3, 3), "JPY", 300, 100, 1000),
        CotRow(date(2026, 3, 3), "EUR", 300, 100, 1000),
        CotRow(date(2026, 3, 10), "AUD", 0, 100, 1000),
    ]
    parts = [urllib.parse.urlsplit(url) for url in seen]
    assert {f"{p.scheme}://{p.netloc}{p.path}" for p in parts} == {
        "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
    }
    queries = [dict(urllib.parse.parse_qsl(p.query)) for p in parts]
    assert [query["$offset"] for query in queries] == ["0", "2"]
    assert all(query["$limit"] == "2" for query in queries)
    assert queries[0]["$order"] == "report_date_as_yyyy_mm_dd,cftc_contract_market_code"
    assert queries[0]["$where"] == (
        "cftc_contract_market_code in('097741','099741','096742','232741') "
        "AND report_date_as_yyyy_mm_dd>='2011-01-01'"
    )


# {
#   "責務": {"test_fetch_cot_reads_until_a_short_page": "上限と同じ件数なら次を読むことを確かめる"},
#   "処理": ["上限と同じ件数の後の空の応答で終わる"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_fetch_cot_reads_until_a_short_page(monkeypatch):
    monkeypatch.setattr(cot, "_PAGE_LIMIT", 1)
    seen = []
    rows = fetch_cot(reader([[item("2026-03-03")], []], seen), date(2026, 1, 1))
    assert len(rows) == 1
    assert len(seen) == 2


# {
#   "責務": {"test_fetch_cot_rejects_bad_rows": "項目の欠けと不正な値を断ることを確かめる"},
#   "処理": ["壊れた応答でValueErrorになる"],
#   "引数": {"page": "応答"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "page",
    [
        [{k: v for k, v in item("2026-03-03").items() if k != "open_interest_all"}],
        [{k: v for k, v in item("2026-03-03").items() if k != "cftc_contract_market_code"}],
        [{k: v for k, v in item("2026-03-03").items() if k != "report_date_as_yyyy_mm_dd"}],
        [item("2026-03-03", noncomm_positions_long_all="-1")],
        [item("2026-03-03", noncomm_positions_short_all="-1")],
        [item("2026-03-03", open_interest_all="-1000")],
        [item("2026-03-03", open_interest_all="0")],
        [item("2026-03-03", noncomm_positions_long_all="1001")],
        [item("2026-03-03", noncomm_positions_short_all="1001")],
        [item("2026-03-03", noncomm_positions_long_all="1.5")],
        [item("2026-03-03", noncomm_positions_long_all="")],
        [item("2026-03-03", noncomm_positions_long_all=None)],
        [item("2026-03-03", cftc_contract_market_code="000000")],
        [item("2026-03-03", cftc_contract_market_code=["097741"])],
        [item("2026-03-03", report_date_as_yyyy_mm_dd="March 3")],
        [item("2026-03-03", report_date_as_yyyy_mm_dd=20260303)],
        [item("2026-03-03"), item("2026-03-03")],
        ["row"],
        {"error": True},
    ],
)
def test_fetch_cot_rejects_bad_rows(page):
    with pytest.raises(ValueError):
        fetch_cot(reader([page]), date(2011, 1, 1))


# {
#   "責務": {"test_fetch_cot_accepts_counts_up_to_open_interest": "合計と同じ枚数は受け付ける"},
#   "処理": ["買いと売りが建玉の合計と同じ行を読む"],
#   "引数": {},
#   "戻り値": []
# }
def test_fetch_cot_accepts_counts_up_to_open_interest():
    page = [
        item(
            "2026-03-03",
            noncomm_positions_long_all="1000",
            noncomm_positions_short_all="1000",
        )
    ]
    rows = fetch_cot(reader([page]), date(2011, 1, 1))
    assert rows == [CotRow(date(2026, 3, 3), "JPY", 1000, 1000, 1000)]


# {
#   "責務": {"test_fetch_cot_rejects_repeats_across_pages": "同じ行が続く応答を断る"},
#   "処理": ["位置が効かず同じ応答が続いても、終わらない読み込みにしない"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_fetch_cot_rejects_repeats_across_pages(monkeypatch):
    monkeypatch.setattr(cot, "_PAGE_LIMIT", 1)
    page = [item("2026-03-03")]
    with pytest.raises(ValueError):
        fetch_cot(reader([page, page]), date(2011, 1, 1))


# {
#   "責務": {"test_fetch_cot_rejects_broken_body": "JSONでない本文を断ることを確かめる"},
#   "処理": ["HTMLの本文でValueErrorになる"],
#   "引数": {},
#   "戻り値": []
# }
def test_fetch_cot_rejects_broken_body():
    with pytest.raises(ValueError):
        fetch_cot(lambda url: b"<html>", date(2011, 1, 1))


# {
#   "責務": {"test_available_ms_default_and_delay": "利用できる時刻を確かめる"},
#   "処理": ["通常は7日後の0時、公表が遅れた範囲は設定の日付と通常の遅い方"],
#   "引数": {},
#   "戻り値": []
# }
def test_available_ms_default_and_delay():
    assert available_ms(date(2026, 3, 3), DELAYS) == utc_ms(2026, 3, 10)
    assert available_ms(date(2025, 10, 7), DELAYS) == utc_ms(2025, 12, 30)
    assert available_ms(date(2023, 3, 14), DELAYS) == utc_ms(2023, 3, 28)
    # 範囲の両端を含む
    assert available_ms(date(2025, 9, 30), DELAYS) == utc_ms(2025, 12, 30)
    assert available_ms(date(2025, 12, 16), DELAYS) == utc_ms(2025, 12, 30)
    assert available_ms(date(2023, 1, 31), DELAYS) == utc_ms(2023, 3, 28)
    assert available_ms(date(2025, 9, 23), DELAYS) == utc_ms(2025, 9, 30)
    assert available_ms(date(2025, 12, 30), DELAYS) == utc_ms(2026, 1, 6)
    assert available_ms(date(2023, 1, 24), DELAYS) == utc_ms(2023, 1, 31)
    # 設定の日付より通常が遅い場合は、通常の日付
    early = (("2026-03-01", "2026-03-31", "2026-03-05"),)
    assert available_ms(date(2026, 3, 3), early) == utc_ms(2026, 3, 10)


# {
#   "責務": {"test_save_and_load_cot": "保存した行を同じ内容で読み込むことを確かめる"},
#   "処理": ["取得元と取得の時刻も残り、作業用のファイルは残らない"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_save_and_load_cot(tmp_path):
    path = tmp_path / "external" / "cot.csv"
    rows = series("JPY", [10, -20]) + series("EUR", [5])
    save_cot(path, rows, NOW)
    assert load_cot(path) == rows
    text = path.read_text(encoding="utf-8-sig")
    assert text.count(cot.SOURCE_URL) == 3
    assert text.count(str(NOW)) == 3
    assert [p.name for p in path.parent.iterdir()] == ["cot.csv"]


# {
#   "責務": {"test_save_cot_keeps_old_file_on_failure": "書き込みの失敗で前の内容を残す"},
#   "処理": ["行の途中で失敗させて、前のファイルが同じことを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_save_cot_keeps_old_file_on_failure(tmp_path):
    path = tmp_path / "cot.csv"
    save_cot(path, series("JPY", [10]), NOW)
    before = path.read_bytes()
    with pytest.raises(AttributeError):
        save_cot(path, [*series("EUR", [1]), None], NOW)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["cot.csv"]


HEADER = "report_date,currency,long,short,open_interest,source_url,fetched_ms\n"
LINE = "2024-01-02,JPY,10,20,100,https://example.invalid,1\n"


# {
#   "責務": {"test_load_cot_rejects_broken_files": "壊れたファイルを断ることを確かめる"},
#   "処理": ["内容ごとにValueErrorになる"],
#   "引数": {"tmp_path": "一時フォルダ", "content": "ファイルの内容"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"a,b\n1,2\n",
        b"\xff\xfe\x00",
        (HEADER + "2024-01-02,JPY,10\n").encode(),
        (HEADER + LINE.replace("2024-01-02", "yesterday")).encode(),
        (HEADER + LINE.replace("JPY", "CHF")).encode(),
        (HEADER + LINE.replace(",10,", ",-10,")).encode(),
        (HEADER + LINE.replace(",100,", ",0,")).encode(),
        (HEADER + LINE.replace(",10,", ",101,")).encode(),
        (HEADER + LINE.replace(",20,", ",101,")).encode(),
        (HEADER + LINE.replace(",1\n", ",\n")).encode(),
        (HEADER + LINE + LINE).encode(),
        (HEADER + '2024-01-02,"JPY').encode(),
    ],
)
def test_load_cot_rejects_broken_files(tmp_path, content):
    path = tmp_path / "cot.csv"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        load_cot(path)


# {
#   "責務": {"test_load_cot_reads_a_valid_line": "壊れていない行は読めることを確かめる"},
#   "処理": ["上の壊れた例の元の内容を読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_load_cot_reads_a_valid_line(tmp_path):
    path = tmp_path / "cot.csv"
    path.write_text(HEADER + LINE, encoding="utf-8")
    assert load_cot(path) == [CotRow(date(2024, 1, 2), "JPY", 10, 20, 100)]


# {
#   "責務": {"test_pair_values_ignore_unreleased_rows": "公表前の行を使わないことを確かめる"},
#   "処理": [
#     "利用できる時刻の直前は前の行までの値で、後の行を変えても変わらない",
#     "利用できる時刻からは、その行を使う"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_ignore_unreleased_rows():
    nets = [(i * 37) % 101 - 50 for i in range(40)]
    rows = series("JPY", nets)
    release = available_ms(week(30), DELAYS)
    ts = np.array([release - 1, release])
    values = pair_values(rows, "USD_JPY", ts, DELAYS)
    shares = [-net / 1000 for net in nets]
    assert values[0] == pytest.approx(deviation(shares[:30]))
    assert values[1] == pytest.approx(deviation(shares[:31]))
    changed = series("JPY", nets[:30] + [400] * 10)
    assert pair_values(changed, "USD_JPY", ts[:1], DELAYS)[0] == values[0]
    assert pair_values(changed, "USD_JPY", ts[1:], DELAYS)[0] != values[1]
    # 行の順は結果を変えない
    assert np.array_equal(pair_values(rows[::-1], "USD_JPY", ts, DELAYS), values)


# {
#   "責務": {"test_pair_values_wait_for_delayed_rows": "公表が遅れた行を早く使わない"},
#   "処理": ["範囲の行は、設定の日付の直前まで使わず、日付からまとめて使う"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_wait_for_delayed_rows():
    delays = ((week(30).isoformat(), week(34).isoformat(), week(40).isoformat()),)
    nets = [(i * 37) % 101 - 50 for i in range(35)]
    rows = series("JPY", nets)
    released = available_ms(week(34), delays)
    assert released > available_ms(week(34), ())
    ts = np.array([released - 1, released])
    values = pair_values(rows, "USD_JPY", ts, delays, max_age_days=100)
    shares = [-net / 1000 for net in nets]
    assert values == pytest.approx([deviation(shares[:30]), deviation(shares)])


# {
#   "責務": {"test_pair_values_use_the_latest_report_date": "公表の順が前後する場合を確かめる"},
#   "処理": ["古い報告が後から公表されても、最新の値は新しい報告日の値"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_use_the_latest_report_date():
    delays = ((week(1).isoformat(), week(1).isoformat(), week(20).isoformat()),)
    rows = series("JPY", [10, 200, 30, 70])
    ts = np.array([available_ms(week(3), delays), available_ms(week(1), delays)])
    values = pair_values(rows, "USD_JPY", ts, delays, min_weeks=2, max_age_days=200)
    assert values == pytest.approx(
        [deviation([-0.01, -0.03, -0.07]), deviation([-0.01, -0.2, -0.03, -0.07])]
    )


# {
#   "責務": {"test_pair_values_signs": "組の向きを確かめる"},
#   "処理": [
#     "最後の週だけ買いが増える通貨を作る",
#     "米ドルと円の組は円の符号が逆、ユーロと円の組はユーロ引く円、ユーロと米ドルの組はユーロ"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_signs():
    flat, rise = [0] * 30, [0] * 29 + [100]
    ts = np.array([available_ms(week(29), DELAYS)])
    size = math.sqrt(29)
    yen = series("JPY", rise) + series("EUR", flat)
    assert pair_values(yen, "USD_JPY", ts, DELAYS)[0] == pytest.approx(-size)
    assert pair_values(yen, "EUR_JPY", ts, DELAYS)[0] == pytest.approx(-size)
    assert math.isnan(pair_values(yen, "EUR_USD", ts, DELAYS)[0])
    euro = series("JPY", flat) + series("EUR", rise)
    assert pair_values(euro, "EUR_JPY", ts, DELAYS)[0] == pytest.approx(size)
    assert pair_values(euro, "EUR_USD", ts, DELAYS)[0] == pytest.approx(size)
    assert math.isnan(pair_values(euro, "USD_JPY", ts, DELAYS)[0])
    for currency in ("GBP", "AUD"):
        rows = series("JPY", flat) + series(currency, rise)
        assert pair_values(rows, f"{currency}_JPY", ts, DELAYS)[0] == pytest.approx(size)


# {
#   "責務": {"test_pair_values_window": "直近の週の数だけで偏差を作ることを確かめる"},
#   "処理": ["週の数を指定して、古い値が影響しないことを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_window():
    nets = [400, -400, 10, 30, 20, 90]
    ts = np.array([available_ms(week(5), ())])
    values = pair_values(series("EUR", nets), "EUR_USD", ts, (), weeks=4, min_weeks=4)
    assert values[0] == pytest.approx(deviation([0.01, 0.03, 0.02, 0.09]))


# {
#   "責務": {"test_pair_values_default_window_is_52_weeks": "既定の週の数を確かめる"},
#   "処理": ["60週の行で、直近52週の偏差になる"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_default_window_is_52_weeks():
    nets = [(i * 37) % 101 - 50 for i in range(60)]
    ts = np.array([available_ms(week(59), ())])
    values = pair_values(series("EUR", nets), "EUR_USD", ts, ())
    assert values[0] == pytest.approx(deviation([net / 1000 for net in nets[-52:]]))


# {
#   "責務": {"test_pair_values_need_min_weeks": "週の数が足りない時刻は値なしにする"},
#   "処理": ["26週目の公表で初めて値ができ、最初の公表より前も値なし"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_need_min_weeks():
    rows = series("EUR", list(range(26)))
    release = available_ms(week(25), ())
    ts = np.array([0, release - 1, release])
    values = pair_values(rows, "EUR_USD", ts, ())
    assert np.isnan(values).tolist() == [True, True, False]


# {
#   "責務": {"test_pair_values_drop_stale_values": "古い値を使わないことを確かめる"},
#   "処理": [
#     "一番新しい報告日の0時から、期限の日数ちょうどは値、1ミリ秒後は値なし",
#     "期限の指定がなければ21日"
#   ],
#   "引数": {"options": "期限の指定", "days": "期限の日数"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("options", "days"),
    [({}, 21), ({"max_age_days": 21}, 21), ({"max_age_days": 10}, 10)],
)
def test_pair_values_drop_stale_values(options, days):
    nets = [(i * 37) % 101 - 50 for i in range(30)]
    day = week(29)
    limit = utc_ms(day.year, day.month, day.day) + days * DAY_MS
    ts = np.array([limit, limit + 1])
    values = pair_values(series("EUR", nets), "EUR_USD", ts, (), **options)
    assert values[0] == pytest.approx(deviation([net / 1000 for net in nets]))
    assert math.isnan(values[1])


# {
#   "責務": {"test_pair_values_age_uses_the_newest_pair_week": "古さは組の週で数える"},
#   "処理": ["片方の通貨だけに新しい行があっても、組の一番新しい週の日付で期限を数える"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_age_uses_the_newest_pair_week():
    rows = series("EUR", list(range(31))) + series("JPY", list(range(0, 60, 2)))
    day = week(29)
    limit = utc_ms(day.year, day.month, day.day) + 21 * DAY_MS
    ts = np.array([limit, limit + 1])
    assert np.isnan(pair_values(rows, "EUR_JPY", ts, ())).tolist() == [False, True]
    assert np.isnan(pair_values(rows, "EUR_USD", ts, ())).tolist() == [False, False]


# {
#   "責務": {"test_pair_values_skip_weeks_missing_a_currency": "片方がない週を飛ばす"},
#   "処理": ["片方の行がない週は、組の値にも週の数にも入れない"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_skip_weeks_missing_a_currency():
    euro = [10, 20, 300, 40, 50]
    yen = [5, -5, None, 15, None]
    rows = series("EUR", euro) + series("JPY", yen)
    ts = np.array([available_ms(week(4), ())])
    values = pair_values(rows, "EUR_JPY", ts, (), min_weeks=3)
    assert values[0] == pytest.approx(deviation([0.005, 0.025, 0.025]))
    assert math.isnan(pair_values(rows, "EUR_JPY", ts, (), min_weeks=4)[0])


# {
#   "責務": {"test_pair_values_zero_deviation_is_nan": "ばらつきがなければ値なしにする"},
#   "処理": ["同じ割合が続く場合は、丸めの誤差があっても値なし"],
#   "引数": {},
#   "戻り値": []
# }
def test_pair_values_zero_deviation_is_nan():
    rows = series("EUR", [100] * 30) + series("JPY", [-200] * 30)
    ts = np.array([available_ms(week(29), ())])
    assert math.isnan(pair_values(rows, "EUR_JPY", ts, ())[0])


# {
#   "責務": {"test_pair_values_unknown_symbol_is_nan": "対象外の銘柄は全部値なしにする"},
#   "処理": ["暗号資産、知らない通貨、組でない名前は値なし。行がない場合も値なし"],
#   "引数": {"symbol": "銘柄"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "symbol", ["BTC", "BTC_JPY", "USD_CHF", "JPY_JPY", "USD_USD", "USD_JPY_X", ""]
)
def test_pair_values_unknown_symbol_is_nan(symbol):
    rows = series("JPY", list(range(30)))
    ts = np.array([available_ms(week(29), ())] * 2)
    values = pair_values(rows, symbol, ts, ())
    assert values.shape == (2,)
    assert np.isnan(values).all()
    assert np.isnan(pair_values([], "USD_JPY", ts, ())).all()


# {
#   "責務": {"paths": "保存先を一時フォルダにした設定ファイルを作る"},
#   "処理": ["2つの設定ファイルの保存先を書き換えて保存する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": ["コマンドの共通の引数", "建玉のファイル"]
# }
@pytest.fixture
def paths(tmp_path):
    common = []
    target = tmp_path / "external" / "cot.csv"
    for option, name, old, new in (
        ("--config", "default.toml", "data/fx_trader.sqlite3", tmp_path / "fx.sqlite3"),
        ("--predict-config", "predict.toml", "data/external/cot.csv", target),
    ):
        text = (CONFIG / name).read_text(encoding="utf-8")
        assert f'"{old}"' in text
        path = tmp_path / name
        path.write_text(text.replace(f'"{old}"', json.dumps(new.as_posix())), encoding="utf-8")
        common += [option, str(path)]
    return common, target


# {
#   "責務": {"four": "4通貨の応答の行を作る"},
#   "処理": ["指定の報告日で、除く通貨以外の行を作る"],
#   "引数": {"day": "報告日", "without": "除く通貨"},
#   "戻り値": {"page": "応答"}
# }
def four(day, without=None):
    return [item(day, currency) for currency in CURRENCIES if currency != without]


# {
#   "責務": {"fetched": "4通貨の応答を保存した場合の行を作る"},
#   "処理": ["指定の報告日の行を通貨の順に作る"],
#   "引数": {"day": "報告日"},
#   "戻り値": {"rows": "行"}
# }
def fetched(day):
    return [CotRow(date.fromisoformat(day), currency, 300, 100, 1000) for currency in CURRENCIES]


# {
#   "責務": {"test_fetch_cot_command_saves_rows": "コマンドが設定の場所に保存することを確かめる"},
#   "処理": ["仮の応答を保存し、指定の開始日で取得して件数を表示する"],
#   "引数": {"paths": "共通の引数と保存先", "capsys": "出力"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("extra", "since"), [([], "2011-01-01"), (["--since", "2020-02-03"], "2020-02-03")]
)
def test_fetch_cot_command_saves_rows(paths, capsys, extra, since):
    common, target = paths
    seen = []
    download = reader([four("2026-03-03")], seen)
    code = main([*common, "fetch-cot", *extra], download=download, now_ms=NOW)
    assert code == 0
    assert load_cot(target) == fetched("2026-03-03")
    assert str(NOW) in target.read_text(encoding="utf-8-sig")
    assert f">='{since}'" in urllib.parse.unquote_plus(seen[0])
    assert "4件" in capsys.readouterr().out


# {
#   "責務": {
#     "test_fetch_cot_command_keeps_old_file_on_failure": "取得の失敗で前のファイルを残す"
#   },
#   "処理": ["取得の失敗、壊れた応答、空の応答で、終了コード1と同じ内容を確かめる"],
#   "引数": {"paths": "共通の引数と保存先", "capsys": "出力", "failure": "例外か応答"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "failure",
    [
        FetchError("切断"),
        HttpStatusError(400, "https://example.invalid"),
        b"<html>",
        b"[]",
        json.dumps([item("2026-03-03", open_interest_all="-1")]).encode(),
    ],
)
def test_fetch_cot_command_keeps_old_file_on_failure(paths, capsys, failure):
    common, target = paths
    save_cot(target, series("JPY", [10]), 1)
    before = target.read_bytes()

    # {
    #   "責務": {"download": "決めた失敗か応答を返す"},
    #   "処理": ["例外は送出し、本文はそのまま返す"],
    #   "引数": {"url": "呼び出し先"},
    #   "戻り値": {"body": "本文"}
    # }
    def download(url):
        if isinstance(failure, Exception):
            raise failure
        return failure

    assert main([*common, "fetch-cot"], download=download, now_ms=NOW) == 1
    assert target.read_bytes() == before
    assert [p.name for p in target.parent.iterdir()] == ["cot.csv"]
    assert "更新できません" in capsys.readouterr().err


# {
#   "責務": {"test_fetch_cot_command_needs_all_currencies": "足りない通貨がある結果を断る"},
#   "処理": ["1通貨がない応答は、終了コード1で前のファイルを残し、通貨の名前を表示する"],
#   "引数": {"paths": "共通の引数と保存先", "capsys": "出力", "missing": "ない通貨"},
#   "戻り値": []
# }
@pytest.mark.parametrize("missing", list(CURRENCIES))
def test_fetch_cot_command_needs_all_currencies(paths, capsys, missing):
    common, target = paths
    save_cot(target, series("JPY", [10]), 1)
    before = target.read_bytes()
    download = reader([four("2011-01-04", without=missing)])
    assert main([*common, "fetch-cot"], download=download, now_ms=NOW) == 1
    assert target.read_bytes() == before
    assert missing in capsys.readouterr().err


# {
#   "責務": {"test_fetch_cot_command_keeps_longer_history": "短い結果で長い履歴を消さない"},
#   "処理": ["前のファイルより後から始まる結果は、終了コード1で指定の直し方を表示する"],
#   "引数": {"paths": "共通の引数と保存先", "capsys": "出力"},
#   "戻り値": []
# }
def test_fetch_cot_command_keeps_longer_history(paths, capsys):
    common, target = paths
    # 行の順に関係なく、一番早い報告日で比べる
    save_cot(target, series("JPY", [10, 20])[::-1], 1)
    before = target.read_bytes()
    download = reader([four(week(1).isoformat())])
    assert main([*common, "fetch-cot"], download=download, now_ms=NOW) == 1
    assert target.read_bytes() == before
    error = capsys.readouterr().err
    assert "--since" in error
    assert week(0).isoformat() in error


# {
#   "責務": {"test_fetch_cot_command_replaces_old_file": "置き換えられる前のファイルを確かめる"},
#   "処理": [
#     "同じ日か後から始まる前のファイル、行がないファイル、壊れたファイルは置き換える"
#   ],
#   "引数": {"paths": "共通の引数と保存先", "old": "前のファイルを作る内容"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "old",
    [
        series("JPY", [10]),
        series("JPY", [None, 10]),
        [],
        b"broken",
        b"\xff\xfe\x00",
        (HEADER + "2000-01-04,JPY,10\n").encode(),
    ],
)
def test_fetch_cot_command_replaces_old_file(paths, old):
    common, target = paths
    if isinstance(old, bytes):
        target.parent.mkdir(parents=True)
        target.write_bytes(old)
    else:
        save_cot(target, old, 1)
    download = reader([four(week(0).isoformat())])
    assert main([*common, "fetch-cot"], download=download, now_ms=NOW) == 0
    assert load_cot(target) == fetched(week(0).isoformat())


# {
#   "責務": {"test_cot_download_uses_30_seconds": "既定の取得の時間切れを確かめる"},
#   "処理": ["差し替えがない場合の取得関数の指定を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_cot_download_uses_30_seconds():
    context = cli.Context(load_config(CONFIG / "default.toml"), None, None)
    assert context.cot_download.func is cli.get_bytes
    assert context.cot_download.keywords["timeout_s"] == 30
