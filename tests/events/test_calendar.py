# {
#   "責務": {
#     "test_calendar": "暦の変換・窓・経過分・規則の日・解析をネット無しで確かめる"
#   }
# }
from datetime import UTC, date, datetime

import numpy as np
import pytest

from fx_trader.cli import build_parser
from fx_trader.events.calendar import (
    BERLIN,
    NEW_YORK,
    TOKYO,
    Event,
    event_mask,
    iso_to_ms,
    load_events,
    local_to_ms,
    minutes_since_last,
    minutes_to_next,
    save_events,
)
from fx_trader.events.fetch import (
    collect_events,
    fomc_events,
    nfp_events,
    nfp_rule_date,
    parse_boj_schedule,
    parse_ecb_calendar,
    parse_ecb_decisions,
    parse_fomc_current,
    parse_fomc_historical,
)

MIN = 60_000


# {
#   "責務": {"_ms": "UTCの年月日時分をエポックミリ秒にする試験用の補助"},
#   "処理": ["UTCの時刻を作ってミリ秒にする"],
#   "引数": {"parts": "年, 月, 日, 時, 分"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"}
# }
def _ms(*parts: int) -> int:
    return int(datetime(*parts, tzinfo=UTC).timestamp() * 1000)


# {
#   "責務": {
#     "test_local_to_ms_handles_dst": "夏時間の境目の前後でUTCが1時間ずれるのを確かめる"
#   },
#   "処理": ["切替の前後の日の同じ現地時刻を変換し、UTCの時を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_local_to_ms_handles_dst() -> None:
    # 米国: 2024-03-10 に夏時間へ。8:30 ET は 3/8 が13:30Z、3/11 が12:30Z
    assert local_to_ms(date(2024, 3, 8), 8, 30, NEW_YORK) == _ms(2024, 3, 8, 13, 30)
    assert local_to_ms(date(2024, 3, 11), 8, 30, NEW_YORK) == _ms(2024, 3, 11, 12, 30)
    # 米国: 2024-11-03 に標準時へ
    assert local_to_ms(date(2024, 11, 1), 8, 30, NEW_YORK) == _ms(2024, 11, 1, 12, 30)
    assert local_to_ms(date(2024, 11, 4), 8, 30, NEW_YORK) == _ms(2024, 11, 4, 13, 30)
    # 欧州は米国より遅く 2024-03-31 に切替。3/14 は米国だけ夏時間の時期
    assert local_to_ms(date(2024, 3, 14), 14, 15, BERLIN) == _ms(2024, 3, 14, 13, 15)
    assert local_to_ms(date(2024, 4, 11), 14, 15, BERLIN) == _ms(2024, 4, 11, 12, 15)
    # 日本は夏時間が無い
    assert local_to_ms(date(2024, 7, 31), 12, 0, TOKYO) == _ms(2024, 7, 31, 3, 0)


# {
#   "責務": {"test_csv_round_trip": "保存して読むと同じ暦に戻り、時刻の順になることを確かめる"},
#   "処理": ["順不同で重複つきの一覧を保存する", "読み戻して比べる", "列の見出しを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_csv_round_trip(tmp_path) -> None:
    events = [
        Event(_ms(2024, 1, 5, 13, 30), "nfp", "USD", True),
        Event(_ms(2024, 1, 23, 3, 0), "boj", "JPY", False),
        Event(_ms(2024, 1, 5, 13, 30), "nfp", "USD", True),
    ]
    path = tmp_path / "sub" / "calendar.csv"
    save_events(path, reversed(events))
    loaded = load_events(path)
    assert loaded == sorted(set(events))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "utc_iso,kind,currency,time_known"
    assert lines[1] == "2024-01-05T13:30:00Z,nfp,USD,true"
    assert iso_to_ms("2024-01-05T13:30:00Z") == _ms(2024, 1, 5, 13, 30)


# {
#   "責務": {
#     "test_event_mask_window_edges": "窓が始まりを含み終わりを含まないのを確かめる"
#   },
#   "処理": ["発表の前後の境目の時刻で判定する", "種類の絞り込みと、重なる窓のまとめを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_event_mask_window_edges() -> None:
    t0 = _ms(2024, 1, 5, 13, 30)
    events = [Event(t0, "nfp", "USD"), Event(t0 + 20 * MIN, "fomc", "USD")]
    ts = np.array([t0 - 31 * MIN, t0 - 30 * MIN, t0, t0 + 59 * MIN, t0 + 60 * MIN])
    assert event_mask(ts, events, 30, 60, kinds=["nfp"]).tolist() == [
        False,
        True,
        True,
        True,
        False,
    ]
    # fomc も入れると窓が後ろへ20分延びる(重なりをまとめても正しい)
    both = event_mask(ts, events, 30, 60)
    assert both.tolist() == [False, True, True, True, True]
    assert not event_mask(ts, [], 30, 60).any()
    assert not event_mask(ts, events, 30, 60, kinds=["ecb"]).any()


# {
#   "責務": {
#     "test_event_mask_unknown_full_day": "時刻が不確かなら日本時間の日全体が窓になる"
#   },
#   "処理": ["日銀の仮の時刻(12:00 JST)から離れた同じ日と翌日の時刻で判定する"],
#   "引数": {},
#   "戻り値": []
# }
def test_event_mask_unknown_full_day() -> None:
    boj = Event(local_to_ms(date(2024, 7, 31), 12, 0, TOKYO), "boj", "JPY", False)
    day_start = local_to_ms(date(2024, 7, 31), 0, 0, TOKYO)
    ts = np.array([day_start - 1, day_start, day_start + 86_400_000 - 1, day_start + 86_400_000])
    assert event_mask(ts, [boj], 30, 60).tolist() == [False, False, False, False]
    assert event_mask(ts, [boj], 30, 60, unknown_full_day=True).tolist() == [
        False,
        True,
        True,
        False,
    ]
    # 時刻が確かな発表は広げない
    known = Event(boj.ts_ms, "boj", "JPY", True)
    assert not event_mask(ts, [known], 30, 60, unknown_full_day=True).any()


# {
#   "責務": {
#     "test_minutes_since_and_to_next": "searchsortedの境界で経過分と残り分を確かめる"
#   },
#   "処理": ["2件の発表の前・同時刻・間・後の時刻で計算する"],
#   "引数": {},
#   "戻り値": []
# }
def test_minutes_since_and_to_next() -> None:
    a, b = _ms(2024, 1, 5, 13, 30), _ms(2024, 1, 5, 15, 0)
    events = [Event(b, "fomc", "USD"), Event(a, "nfp", "USD")]
    ts = np.array([a - 10 * MIN, a, a + 30 * MIN, b, b + 5 * MIN])
    since = minutes_since_last(ts, events)
    to_next = minutes_to_next(ts, events)
    assert np.isnan(since[0])
    assert since[1:].tolist() == [0.0, 30.0, 0.0, 5.0]
    assert to_next[:3].tolist() == [10.0, 90.0, 60.0]
    assert np.isnan(to_next[3]) and np.isnan(to_next[4])
    # 種類で絞る
    assert np.isnan(minutes_since_last(ts, events, kinds=["fomc"])[2])
    assert np.isnan(minutes_to_next(ts, [], None)).all()


# {
#   "責務": {
#     "test_nfp_rule_matches_2024": "規則の雇用統計の日が2024年の実際と一致する"
#   },
#   "処理": ["2023年12月〜2024年11月分の規則の日を、実際の日と比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_nfp_rule_matches_2024() -> None:
    actual = [(1, 5), (2, 2), (3, 8), (4, 5), (5, 3), (6, 7), (7, 5), (8, 2), (9, 6)]
    actual += [(10, 4), (11, 1), (12, 6)]
    expected = [date(2024, m, d) for m, d in actual]
    months = [(2023, 12)] + [(2024, m) for m in range(1, 12)]
    assert [nfp_rule_date(y, m) for y, m in months] == expected


# {
#   "責務": {
#     "test_nfp_holidays_and_overrides": "独立記念日・元日の扱いと、政府閉鎖の例外表を確かめる"
#   },
#   "処理": ["7/4 前後と1/1 に当たる年の規則の日を確かめる", "例外の年の発表のUTC時刻を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_nfp_holidays_and_overrides() -> None:
    # 7/4 が金曜 → 木曜、7/4 が土曜(7/3 振替) → 7/2 木曜、1/1 金曜 → 1/8
    assert nfp_rule_date(2025, 6) == date(2025, 7, 3)
    assert nfp_rule_date(2015, 6) == date(2015, 7, 2)
    assert nfp_rule_date(2015, 12) == date(2016, 1, 8)
    assert nfp_rule_date(2020, 12) == date(2021, 1, 8)
    released = {
        datetime.fromtimestamp(e.ts_ms / 1000, tz=NEW_YORK).date() for e in nfp_events(2013, 2025)
    }
    assert date(2013, 10, 22) in released and date(2013, 10, 4) not in released
    assert date(2013, 11, 8) in released and date(2013, 11, 1) not in released
    assert date(2025, 11, 20) in released and date(2025, 10, 3) not in released
    assert date(2025, 11, 7) not in released and date(2025, 12, 16) in released
    assert len(nfp_events(2024, 2024)) == 12
    assert len(nfp_events(2025, 2025)) == 11


FOMC_CURRENT = """
<div class="panel-heading"><h4><a id="1">2024 FOMC Meetings</a></h4></div>
<div class="fomc-meeting__month col-xs-5"><strong>March</strong></div>
<div class="fomc-meeting__date col-xs-4">19-20*</div>
<div class="fomc-meeting--shaded fomc-meeting__month col-xs-5"><strong>Apr/May</strong></div>
<div class="fomc-meeting__date col-xs-4">30-1</div>
<div class="panel-heading"><h4><a id="2">2025 FOMC Meetings</a></h4></div>
<div class="fomc-meeting__month col-xs-5"><strong>August</strong></div>
<div class="fomc-meeting__date col-xs-4">22 (notation vote)</div>
<div class="fomc-meeting__month col-xs-5"><strong>December</strong></div>
<div class="fomc-meeting__date col-xs-4">9-10*</div>
"""

FOMC_HISTORICAL = """
<h5 class="panel-heading panel-heading--shaded">March 13 Meeting - 2012</h5>
<h5 class="panel-heading panel-heading--shaded">July 31-August 1  Meeting - 2012</h5>
<h5 class="panel-heading panel-heading--shaded">October 16 (unscheduled) - 2013</h5>
<h5 class="panel-heading panel-heading--shaded">March 2 (unscheduled) Meeting - 2020</h5>
<h5 class="panel-heading panel-heading--shaded">March 17-18 (cancelled) Meeting - 2020</h5>
<h5 class="panel-heading panel-heading--shaded">April/May 30-1 Meeting - 2013</h5>
"""


# {
#   "責務": {
#     "test_parse_fomc": "FOMCの直近と過去の頁の断片から、定例の最終日だけが取れることを確かめる"
#   },
#   "処理": [
#     "手で作った断片を解析する",
#     "臨時・中止・書面採決が除かれ、月またぎが後の月になることを見る"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_fomc() -> None:
    assert parse_fomc_current(FOMC_CURRENT) == [
        date(2024, 3, 20),
        date(2024, 5, 1),
        date(2025, 12, 10),
    ]
    assert parse_fomc_historical(FOMC_HISTORICAL) == [
        date(2012, 3, 13),
        date(2012, 8, 1),
        date(2013, 5, 1),
    ]
    events = fomc_events([date(2012, 12, 12), date(2013, 1, 30), date(2024, 3, 20)])
    assert [e.time_known for e in events] == [False, False, True]
    # 2012-12-12 は12:30 EST、2024-03-20 は14:00 EDT
    assert events[0].ts_ms == _ms(2012, 12, 12, 17, 30)
    assert events[2].ts_ms == _ms(2024, 3, 20, 18, 0)


BOJ_PAGE = """
<table><caption class="non-caption">表　2025年</caption><tbody>
<tr><td><a href="x.pdf">1月23日（木）・24日（金） [PDF 123KB]</a></td><td>1月24日</td></tr>
<tr><td><a href="y.pdf">4月30日（水）・5月1日（木） [PDF 1KB]</a> | <a>HTML</a></td></tr>
</tbody></table>
<table><caption class="non-caption">表 2020年</caption><tbody>
<tr><td>&nbsp;3月16日（月）</td></tr>
<tr><td>5月22日（金）</td></tr>
</tbody></table>
"""


# {
#   "責務": {
#     "test_parse_boj": "日銀の日程表の断片から最終日が取れ、臨時会合が除かれることを確かめる"
#   },
#   "処理": ["手で作った断片を解析する"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_boj() -> None:
    assert parse_boj_schedule(BOJ_PAGE) == [
        date(2020, 3, 16),
        date(2025, 1, 24),
        date(2025, 5, 1),
    ]


ECB_DECISIONS = """
<dt isoDate="2020-04-30"><div class="date">30 April 2020</div></dt><dd>
<div class="title"><a href="a">ECB announces new pandemic emergency longer-term</a></div></dd>
<dt isoDate="2020-04-30"><div class="date">30 April 2020</div></dt><dd>
<div class="title"><a href="b" >Monetary policy decisions</a></div></dd>
<dt isoDate="2020-03-18"><div class="date">18 March 2020</div></dt><dd>
<div class="title"><a href="c">ECB announces &euro;750 billion Pandemic Emergency</a></div></dd>
"""

ECB_CALENDAR = """
<dl><dt>
16/12/2026
</dt><dd>
Governing Council of the ECB: monetary policy meeting in Frankfurt (Day 1)<br></dd>
<dt> 17/12/2026 </dt><dd>Governing Council of the ECB: monetary policy meeting in Frankfurt
(Day 2), followed by press conference</dd>
<dt>24/02/2027</dt><dd>Governing Council of the ECB: non-monetary policy meeting (virtual)</dd>
</dl>
"""


# {
#   "責務": {
#     "test_parse_ecb": "ECBの決定の一覧と予定表の断片から、定例の発表日だけが取れることを確かめる"
#   },
#   "処理": ["手で作った断片を解析する"],
#   "引数": {},
#   "戻り値": []
# }
def test_parse_ecb() -> None:
    assert parse_ecb_decisions(ECB_DECISIONS) == [date(2020, 4, 30)]
    assert parse_ecb_calendar(ECB_CALENDAR) == [date(2026, 12, 17)]


# {
#   "責務": {
#     "test_collect_events_offline": "ネット無しで暦が集まり、失敗が記録される"
#   },
#   "処理": ["URLに応じて断片を返す偽の取得関数で集める", "日銀だけ失敗させる"],
#   "引数": {},
#   "戻り値": []
# }
def test_collect_events_offline() -> None:
    from fx_trader.http import FetchError

    def get(url: str) -> str:
        if "boj.or.jp" in url:
            raise FetchError("試験の失敗")
        if "fomccalendars" in url:
            return FOMC_CURRENT
        if "fomchistorical" in url:
            return ""
        if "mgcgc" in url:
            return ECB_CALENDAR
        return ECB_DECISIONS if "/2020/" in url else ""

    events, failures = collect_events(get, 2020, 2026)
    kinds = {e.kind for e in events}
    assert kinds == {"fomc", "ecb", "nfp"}
    assert set(failures) == {"boj"}


# {
#   "責務": {"test_cli_has_fetch_events": "fetch-events のコマンドが登録されていることを確かめる"},
#   "処理": ["引数を解析し、既定値を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_cli_has_fetch_events() -> None:
    args = build_parser().parse_args(["fetch-events", "--end-year", "2025"])
    assert args.start_year == 2012 and args.end_year == 2025
    assert str(args.out).endswith("calendar.csv")
    assert callable(args.run)


# {
#   "責務": {
#     "test_load_events_rejects_bad_flag": "time_known が読めない行で誤りになることを確かめる"
#   },
#   "処理": ["壊れた行を書いて読む"],
#   "引数": {"tmp_path": "一時フォルダ", "bad": "壊れた値"},
#   "戻り値": []
# }
@pytest.mark.parametrize("bad", ["yes", ""])
def test_load_events_rejects_bad_flag(tmp_path, bad: str) -> None:
    path = tmp_path / "c.csv"
    path.write_text(f"utc_iso,kind,currency,time_known\n2024-01-05T13:30:00Z,nfp,USD,{bad}\n")
    with pytest.raises(ValueError):
        load_events(path)


def test_event_blackout_in_evaluate(tmp_path):
    from fx_trader.events.calendar import Event, save_events
    from fx_trader.predict.evaluate import event_blackout

    path = tmp_path / "calendar.csv"
    t = 1_700_000_000_000
    save_events(path, [Event(t, "nfp", "USD", True)])
    ts = np.array([t - 31 * 60_000, t - 30 * 60_000, t, t + 29 * 60_000, t + 31 * 60_000])
    assert event_blackout(ts, 0, str(path), ("nfp",)) is None
    mask = event_blackout(ts, 30, str(path), ("nfp",))
    assert mask.tolist() == [False, True, True, True, False]
    assert not event_blackout(ts, 30, str(path), ("fomc",)).any()
