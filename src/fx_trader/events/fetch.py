# {
#   "責務": {
#     "fetch": "FOMC・日銀・ECBの公式サイトの会合日を解析し、雇用統計の発表日を規則で作り、暦を作る"
#   },
#   "補足": [
#     "解析の関数(HTMLの文字列→日付の一覧)は取得から分けてあり、試験はネットを使いません",
#     "fetch-events コマンドの登録(add_parser)もここに置きます",
#     "設計は docs/features/event-calendar.md です"
#   ]
# }
import argparse
import html
import logging
import re
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from fx_trader.events.calendar import (
    BERLIN,
    NEW_YORK,
    TOKYO,
    Event,
    load_events,
    local_to_ms,
    save_events,
)
from fx_trader.http import FetchError, HttpStatusError, RateLimiter, get_bytes

LOG = logging.getLogger(__name__)

# 暦の保存先の既定
DEFAULT_OUT = Path("config/events/calendar.csv")

FOMC_CURRENT_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_HISTORICAL_URL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
BOJ_CURRENT_URL = "https://www.boj.or.jp/mopo/mpmsche_minu/index.htm"
BOJ_PAST_URL = "https://www.boj.or.jp/mopo/mpmsche_minu/past.htm"
ECB_CALENDAR_URL = "https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html"
ECB_DECISIONS_URL = "https://www.ecb.europa.eu/press/govcdec/mopo/{year}/html/index_include.en.html"

_MONTHS = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}

# 2013年3月19-20日の会合から、声明は全て米東部14:00(2013-03-13の公表)
FOMC_FIXED_TIME_FROM = date(2013, 3, 20)
# それより前で記者会見があった会合。声明は12:30と推定(公式の頁に時刻の記載が無い)
FOMC_PRESS_CONFERENCE_BEFORE_2013 = frozenset(
    {date(2012, 1, 25), date(2012, 4, 25), date(2012, 6, 20), date(2012, 9, 13), date(2012, 12, 12)}
)

# 日銀の臨時会合(公式の表に区別が無いので手で除く)
BOJ_EXTRAORDINARY = frozenset({date(2020, 5, 22)})

# ECBの決定の公表時刻。2022年7月の会合から中欧時間14:15、それまでは13:45
ECB_LATE_FROM = date(2022, 7, 21)

# 雇用統計の規則の例外。対象月(年, 月) → 実際の発表日。Noneは単独の発表が無い
NFP_OVERRIDES: dict[tuple[int, int], date | None] = {
    # 2013年10月の政府閉鎖。9月分は10/22(火)、10月分は11/8
    (2013, 9): date(2013, 10, 22),
    (2013, 10): date(2013, 11, 8),
    # 2025年10〜11月の政府閉鎖。9月分は11/20(木)、10月分は11月分と一緒に12/16(火)
    (2025, 9): date(2025, 11, 20),
    (2025, 10): None,
    (2025, 11): date(2025, 12, 16),
    # 閉鎖の後の日程の組み直しで、12月分は2026年1月9日(金)
    (2025, 12): date(2026, 1, 9),
}


# {
#   "責務": {"_text": "HTMLの断片からタグを除き、空白を詰めた文字列にする"},
#   "処理": ["タグを除く", "文字参照を戻す", "空白を1つに詰める"],
#   "引数": {"fragment": "HTMLの断片"},
#   "戻り値": {"text": "素の文字列"}
# }
def _text(fragment: str) -> str:
    plain = html.unescape(re.sub(r"<[^>]+>", " ", fragment))
    return re.sub(r"\s+", " ", plain).strip()


# {
#   "責務": {"_month": "英語の月名(略称も可)を月の番号にする"},
#   "処理": ["先頭3文字を小文字で引く"],
#   "引数": {"name": "January や Jan"},
#   "戻り値": {"month": "1〜12"},
#   "エラー": {"KeyError": "月名でない"}
# }
def _month(name: str) -> int:
    return _MONTHS[name.strip()[:3].lower()]


# {
#   "責務": {"_fomc_last_day": "FOMCの月と日の表記から、会合の最終日を返す"},
#   "処理": [
#     "括弧つき(臨時・中止・書面採決)はNoneにする",
#     "日の範囲の最後の数字を最終日にする",
#     "月がまたがる時(Apr/May や July 31-August 1)は後の月を使う"
#   ],
#   "引数": {
#     "year": "年",
#     "month_text": "January・Apr/May など",
#     "day_text": "27-28・30-1・13 など"
#   },
#   "戻り値": {"day": "最終日。除く会合はNone"}
# }
def _fomc_last_day(year: int, month_text: str, day_text: str) -> date | None:
    if "(" in day_text or "(" in month_text:
        return None
    match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(?:([A-Za-z]+)\s+)?(\d+))?\s*\*?\s*", day_text)
    if match is None:
        return None
    if match.group(3) is None:
        return date(year, _month(month_text.split("/")[0]), int(match.group(1)))
    month_name = match.group(2) or month_text.split("/")[-1]
    return date(year, _month(month_name), int(match.group(3)))


# {
#   "責務": {"parse_fomc_current": "FOMCの直近の暦の頁から、定例の会合の最終日を返す"},
#   "処理": [
#     "『YYYY FOMC Meetings』の見出しで年を区切る",
#     "各年の月(fomc-meeting__month)と日(fomc-meeting__date)の組を読む",
#     "臨時・書面採決など括弧つきを除き、最終日にする"
#   ],
#   "引数": {"page": "fomccalendars.htm のHTML"},
#   "戻り値": {"days": "最終日の昇順の一覧"}
# }
def parse_fomc_current(page: str) -> list[date]:
    days: set[date] = set()
    parts = re.split(r">\s*(\d{4}) FOMC Meetings\s*<", page)
    for year_text, body in zip(parts[1::2], parts[2::2], strict=True):
        months = re.findall(r'fomc-meeting__month[^"]*"[^>]*>(.*?)</div>', body, re.S)
        dates = re.findall(r'fomc-meeting__date[^"]*"[^>]*>(.*?)</div>', body, re.S)
        for month_html, day_html in zip(months, dates, strict=False):
            day = _fomc_last_day(int(year_text), _text(month_html), _text(day_html))
            if day is not None:
                days.add(day)
    return sorted(days)


# {
#   "責務": {"parse_fomc_historical": "FOMCの年ごとの過去の頁から、定例の会合の最終日を返す"},
#   "処理": [
#     "『Month D-D Meeting - YYYY』の見出し(h5)を読む",
#     "臨時(unscheduled)・中止・書面採決など括弧つきを除く",
#     "最終日にする"
#   ],
#   "引数": {"page": "fomchistoricalYYYY.htm のHTML"},
#   "戻り値": {"days": "最終日の昇順の一覧"}
# }
def parse_fomc_historical(page: str) -> list[date]:
    days: set[date] = set()
    for heading in re.findall(r"<h5[^>]*panel-heading[^>]*>(.*?)</h5>", page, re.S):
        text = _text(heading)
        match = re.fullmatch(r"([A-Za-z/]+)\s+(.+?)\s+Meeting\s*-\s*(\d{4})", text)
        if match is None:
            # 「October 16 (unscheduled) - 2013」のように Meeting の無い見出しも除く
            continue
        day = _fomc_last_day(int(match.group(3)), match.group(1), match.group(2))
        if day is not None:
            days.add(day)
    return sorted(days)


# {
#   "責務": {"fomc_events": "FOMCの会合の最終日から、声明の発表のEventを作る"},
#   "処理": [
#     "2013-03-20以降は米東部14:00で時刻は確か",
#     "それより前は、記者会見つきは12:30、他は14:15と推定し、時刻は不確かとする"
#   ],
#   "引数": {"days": "会合の最終日の一覧"},
#   "戻り値": {"events": "fomc のEventの一覧"}
# }
def fomc_events(days: list[date]) -> list[Event]:
    events = []
    for day in days:
        if day >= FOMC_FIXED_TIME_FROM:
            hour, minute, known = 14, 0, True
        elif day in FOMC_PRESS_CONFERENCE_BEFORE_2013:
            hour, minute, known = 12, 30, False
        else:
            hour, minute, known = 14, 15, False
        events.append(Event(local_to_ms(day, hour, minute, NEW_YORK), "fomc", "USD", known))
    return events


# {
#   "責務": {"parse_boj_schedule": "日銀の決定会合の日程の頁(当年・過去)から、会合の最終日を返す"},
#   "処理": [
#     "表の見出し『表 YYYY年』で年を区切る",
#     "各行の最初の欄(開催日)から『M月D日』を読み、最後の日を最終日にする",
#     "月の無い日(・23日)は直前の月を使う",
#     "臨時会合の表(BOJ_EXTRAORDINARY)に載る日を除く"
#   ],
#   "引数": {"page": "index.htm または past.htm のHTML"},
#   "戻り値": {"days": "最終日の昇順の一覧"}
# }
def parse_boj_schedule(page: str) -> list[date]:
    days: set[date] = set()
    parts = re.split(r"<caption[^>]*>\s*表\s*(\d{4})年\s*</caption>", page)
    for year_text, body in zip(parts[1::2], parts[2::2], strict=True):
        table = body.split("</table>")[0]
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S):
            cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
            if not cells:
                continue
            month = None
            last: date | None = None
            for month_text, day_text in re.findall(
                r"(?:(\d{1,2})月)?\s*(\d{1,2})日", _text(cells[0])
            ):
                if month_text:
                    month = int(month_text)
                if month is not None:
                    last = date(int(year_text), month, int(day_text))
            if last is not None and last not in BOJ_EXTRAORDINARY:
                days.add(last)
    return sorted(days)


# {
#   "責務": {"boj_events": "日銀の会合の最終日から、発表のEventを作る"},
#   "処理": ["時刻が決まっていないので、日本時間12:00を仮の時刻にし、time_known=Falseにする"],
#   "引数": {"days": "最終日の一覧"},
#   "戻り値": {"events": "boj のEventの一覧"}
# }
def boj_events(days: list[date]) -> list[Event]:
    return [Event(local_to_ms(day, 12, 0, TOKYO), "boj", "JPY", False) for day in days]


# {
#   "責務": {
#     "parse_ecb_decisions": "ECBの年ごとの決定の一覧(index_include)から、定例の決定の日を返す"
#   },
#   "処理": [
#     "dt の isoDate と、続く題名を読む",
#     "題名が『Monetary policy decisions』の物だけを残す(臨時の発表は題名が違うので除かれる)"
#   ],
#   "引数": {"page": "govcdec/mopo/YYYY/html/index_include.en.html のHTML"},
#   "戻り値": {"days": "決定の日の昇順の一覧"}
# }
def parse_ecb_decisions(page: str) -> list[date]:
    days: set[date] = set()
    pattern = r'<dt[^>]*isoDate="(\d{4})-(\d{2})-(\d{2})"[^>]*>.*?<div class="title">(.*?)</div>'
    for year, month, day, title in re.findall(pattern, page, re.S):
        if _text(title) == "Monetary policy decisions":
            days.add(date(int(year), int(month), int(day)))
    return sorted(days)


# {
#   "責務": {"parse_ecb_calendar": "ECBの会合の予定表から、記者会見つきの金融政策の会合の日を返す"},
#   "処理": [
#     "dt(日/月/年)と dd(内容)の組を読む",
#     "『monetary policy meeting』と『press conference』を含み、non-monetary でない日を残す"
#   ],
#   "引数": {"page": "calendars/mgcgc/html/index.en.html のHTML"},
#   "戻り値": {"days": "発表の日の昇順の一覧"}
# }
def parse_ecb_calendar(page: str) -> list[date]:
    days: set[date] = set()
    pattern = r"<dt[^>]*>\s*(\d{2})/(\d{2})/(\d{4})\s*</dt>\s*<dd[^>]*>(.*?)</dd>"
    for day, month, year, body in re.findall(pattern, page, re.S):
        text = _text(body).lower()
        if (
            "monetary policy meeting" in text
            and "non-monetary" not in text
            and "press conference" in text
        ):
            days.add(date(int(year), int(month), int(day)))
    return sorted(days)


# {
#   "責務": {"ecb_events": "ECBの決定の日から、発表のEventを作る"},
#   "処理": ["2022-07-21以降は中欧時間14:15、それより前は13:45にする"],
#   "引数": {"days": "決定の日の一覧"},
#   "戻り値": {"events": "ecb のEventの一覧"}
# }
def ecb_events(days: list[date]) -> list[Event]:
    events = []
    for day in days:
        hour, minute = (14, 15) if day >= ECB_LATE_FROM else (13, 45)
        events.append(Event(local_to_ms(day, hour, minute, BERLIN), "ecb", "EUR", True))
    return events


# {
#   "責務": {"nfp_rule_date": "雇用統計の発表日を、規則で求める(例外表は使わない)"},
#   "処理": [
#     "対象月の12日を含む週(日〜土)の土曜を求める",
#     "その後の3回目の金曜(土曜+20日)を発表日にする",
#     "独立記念日(7/4か振替の7/3)に当たれば前の木曜にする",
#     "1月1日に当たれば1週後の金曜にする"
#   ],
#   "引数": {"year": "対象月の年", "month": "対象月"},
#   "戻り値": {"day": "発表日(米東部)"}
# }
def nfp_rule_date(year: int, month: int) -> date:
    twelfth = date(year, month, 12)
    # weekday(): 月=0 … 土=5, 日=6。12日を含む日〜土の週の土曜
    saturday = twelfth + timedelta(days=(5 - twelfth.weekday()) % 7)
    release = saturday + timedelta(days=20)
    july4 = date(release.year, 7, 4)
    observed = july4 - timedelta(days=1) if july4.weekday() == 5 else july4
    if release == observed:
        release -= timedelta(days=1)
    if release.month == 1 and release.day == 1:
        release += timedelta(days=7)
    return release


# {
#   "責務": {"nfp_events": "雇用統計の発表のEventを、規則と例外表で作る"},
#   "処理": [
#     "発表日が範囲に入る対象月を順に回る",
#     "例外表があればそれを使い、Noneなら飛ばす。無ければ規則の日にする",
#     "米東部8:30をUTCにする"
#   ],
#   "引数": {"start_year": "発表日の最初の年", "end_year": "発表日の最後の年(含む)"},
#   "戻り値": {"events": "nfp のEventの一覧"},
#   "補足": ["労働統計局のサイトは自動取得を拒否(403)するので、取得はしません"]
# }
def nfp_events(start_year: int, end_year: int) -> list[Event]:
    events = []
    year, month = start_year - 1, 12
    while (year, month) <= (end_year, 12):
        if (year, month) in NFP_OVERRIDES:
            release = NFP_OVERRIDES[(year, month)]
        else:
            release = nfp_rule_date(year, month)
        if release is not None and start_year <= release.year <= end_year:
            events.append(Event(local_to_ms(release, 8, 30, NEW_YORK), "nfp", "USD", True))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return events


# 取得関数。URLを受け、本文の文字列を返す
type PageGetter = Callable[[str], str]


# {
#   "責務": {"http_page_getter": "既存のhttpの部品で、間隔を守ってHTMLを取る関数を作る"},
#   "処理": ["RateLimiterを作り、get_bytesの結果をUTF-8で読む関数を返す"],
#   "引数": {"min_interval_s": "呼び出しの最小の間隔(秒)"},
#   "戻り値": {"get": "URLから本文の文字列を返す関数"}
# }
def http_page_getter(min_interval_s: float = 1.0) -> PageGetter:
    limiter = RateLimiter(min_interval_s)

    # {
    #   "責務": {"get": "1頁を取得して文字列にする"},
    #   "処理": ["get_bytesで取る", "UTF-8で読む(読めない文字は置き換える)"],
    #   "引数": {"url": "取得先"},
    #   "戻り値": {"page": "本文"}
    # }
    def get(url: str) -> str:
        return get_bytes(url, limiter=limiter, timeout_s=30).decode("utf-8", errors="replace")

    return get


# {
#   "責務": {"collect_events": "全ての取得元から暦を集め、取れなかった取得元を返す"},
#   "処理": [
#     "FOMC: 年ごとの過去の頁(無い年は飛ばす)と直近の頁を読む",
#     "日銀: 当年と過去の日程の頁を読む",
#     "ECB: 年ごとの決定の一覧と、先の予定表を読む",
#     "雇用統計: 規則と例外表で作る",
#     "取得元ごとに失敗を捕まえ、失敗した種類を記録して続ける",
#     "start_year より前の発表は除く"
#   ],
#   "引数": {
#     "get": "URLから本文を返す関数",
#     "start_year": "最初の年",
#     "end_year": "最後の年(含む。雇用統計の規則の範囲と、年ごとの頁の範囲)"
#   },
#   "戻り値": ["Eventの一覧", "取れなかった種類と理由の対応"]
# }
def collect_events(
    get: PageGetter, start_year: int, end_year: int
) -> tuple[list[Event], dict[str, str]]:
    events: list[Event] = []
    failures: dict[str, str] = {}

    # FOMC
    try:
        fomc_days: set[date] = set(parse_fomc_current(get(FOMC_CURRENT_URL)))
        for year in range(start_year, end_year + 1):
            try:
                fomc_days.update(parse_fomc_historical(get(FOMC_HISTORICAL_URL.format(year=year))))
            except HttpStatusError as error:
                # 直近の年は過去の頁が無く、直近の頁に載る
                LOG.info("FOMCの過去の頁がありません: %s: %s", year, error)
        events.extend(fomc_events(sorted(fomc_days)))
    except (FetchError, HttpStatusError, ValueError, KeyError) as error:
        failures["fomc"] = str(error)

    # 日銀
    try:
        boj_days = set(parse_boj_schedule(get(BOJ_CURRENT_URL)))
        boj_days.update(parse_boj_schedule(get(BOJ_PAST_URL)))
        events.extend(boj_events(sorted(boj_days)))
    except (FetchError, HttpStatusError, ValueError) as error:
        failures["boj"] = str(error)

    # ECB
    try:
        ecb_days = set(parse_ecb_calendar(get(ECB_CALENDAR_URL)))
        for year in range(start_year, end_year + 1):
            try:
                ecb_days.update(parse_ecb_decisions(get(ECB_DECISIONS_URL.format(year=year))))
            except HttpStatusError as error:
                LOG.info("ECBの決定の一覧がありません: %s: %s", year, error)
        events.extend(ecb_events(sorted(ecb_days)))
    except (FetchError, HttpStatusError, ValueError) as error:
        failures["ecb"] = str(error)

    # 雇用統計(規則)
    events.extend(nfp_events(start_year, end_year))
    start_ms = local_to_ms(date(start_year, 1, 1), 0, 0, TOKYO)
    return [event for event in events if event.ts_ms >= start_ms], failures


# {
#   "責務": {"_run_fetch": "fetch-events の本体。暦を集めてCSVへ書く"},
#   "処理": [
#     "取得元から集める",
#     "取れなかった種類は、既存のCSVにある同じ種類の行を残す",
#     "CSVへ書き、種類ごとの件数と失敗を表示する"
#   ],
#   "引数": {"args": "コマンドの引数"},
#   "戻り値": {"code": "全部取れたら0、どれか取れなければ1"},
#   "副作用": {"args.out": "CSVを上書きする", "標準出力": "件数を書く"}
# }
def _run_fetch(args: argparse.Namespace) -> int:
    end_year = args.end_year or date.today().year + 1
    events, failures = collect_events(http_page_getter(args.interval), args.start_year, end_year)
    if failures and args.out.exists():
        # 取れなかった種類は前回の暦を残す
        events.extend(e for e in load_events(args.out) if e.kind in failures)
    save_events(args.out, events)
    counts: dict[str, int] = {}
    for event in set(events):
        counts[event.kind] = counts.get(event.kind, 0) + 1
    print(f"書き出し: {args.out} {dict(sorted(counts.items()))}")
    for kind, reason in failures.items():
        print(f"取得できませんでした: {kind}: {reason}", file=sys.stderr)
    return 1 if failures else 0


# {
#   "責務": {"add_parser": "fetch-events のコマンドを登録する"},
#   "処理": ["引数を足し、動かす関数を結ぶ"],
#   "引数": {"commands": "argparseのサブコマンドの登録先"},
#   "戻り値": []
# }
def add_parser(commands: Any) -> None:
    fetch = commands.add_parser(
        "fetch-events",
        help="FOMC・日銀・ECBの会合日を公式サイトから取り、雇用統計の日を規則で作り、暦のCSVにする",
    )
    fetch.add_argument("--out", type=Path, default=DEFAULT_OUT, help="書き出すCSV")
    fetch.add_argument("--start-year", type=int, default=2012, help="最初の年")
    fetch.add_argument("--end-year", type=int, default=None, help="最後の年。既定は来年")
    fetch.add_argument("--interval", type=float, default=1.0, help="取得の間隔(秒)")
    fetch.set_defaults(run=lambda _context, args: _run_fetch(args))
