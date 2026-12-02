# {
#   "責務": {
#     "calendar": "発表の暦(Event)の読み書き、現地時刻からUTCへの変換、見送りの窓、発表からの経過分"
#   },
#   "補足": [
#     "時刻はすべてUTCのエポックミリ秒で扱います",
#     "夏時間は zoneinfo の America/New_York・Europe/Berlin・Asia/Tokyo で扱います",
#     "設計は docs/features/event-calendar.md です"
#   ]
# }
import csv
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

# 発表元の地域の時間帯
NEW_YORK = ZoneInfo("America/New_York")
BERLIN = ZoneInfo("Europe/Berlin")
TOKYO = ZoneInfo("Asia/Tokyo")

# CSVの列の順
CSV_COLUMNS = ("utc_iso", "kind", "currency", "time_known")

_MS_PER_MIN = 60_000
_MS_PER_DAY = 86_400_000


# {
#   "責務": {"Event": "1件の発表(中央銀行の決定・経済指標)を表す"},
#   "フィールド": {
#     "ts_ms": "発表のUTCエポックミリ秒。時刻が不確かな時は仮の時刻",
#     "kind": "発表の種類。fomc・boj・ecb・nfp・cpi_us など",
#     "currency": "主に動く通貨。USD・JPY・EUR",
#     "time_known": "時刻が確かならTrue。日銀のように時刻が決まっていなければFalse"
#   }
# }
@dataclass(frozen=True, order=True)
class Event:
    ts_ms: int
    kind: str
    currency: str
    time_known: bool = True


# {
#   "責務": {"local_to_ms": "現地の日付と時刻を、夏時間を考えてUTCのエポックミリ秒にする"},
#   "処理": ["日付と時刻を現地の時間帯つきの時刻にする", "UTCのミリ秒にする"],
#   "引数": {"day": "現地の日付", "hour": "現地の時", "minute": "現地の分", "tz": "現地の時間帯"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"},
#   "補足": ["夏時間の切替の前後で同じ現地時刻でもUTCは1時間ずれます"]
# }
def local_to_ms(day: date, hour: int, minute: int, tz: ZoneInfo) -> int:
    local = datetime.combine(day, time(hour, minute), tzinfo=tz)
    return int(local.timestamp() * 1000)


# {
#   "責務": {"ms_to_iso": "UTCのエポックミリ秒を、CSVに書くISOの文字列にする"},
#   "処理": ["UTCの時刻にして、末尾にZを付けた文字列にする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": {"text": "2024-01-05T13:30:00Z の形"}
# }
def ms_to_iso(ts_ms: int) -> str:
    moment = datetime.fromtimestamp(ts_ms / 1000, tz=UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


# {
#   "責務": {"iso_to_ms": "ISOの文字列をUTCのエポックミリ秒にする"},
#   "処理": ["Zを+00:00に直して読む", "時間帯が無ければUTCとみなす"],
#   "引数": {"text": "2024-01-05T13:30:00Z の形"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"},
#   "エラー": {"ValueError": "ISOの形でない"}
# }
def iso_to_ms(text: str) -> int:
    moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return int(moment.timestamp() * 1000)


# {
#   "責務": {"load_events": "CSVの暦を読み、時刻の順に並べたEventの一覧を返す"},
#   "処理": ["CSVを見出しつきで読む", "各行をEventにする", "時刻の順に並べる"],
#   "引数": {"path": "CSVの場所。列は utc_iso, kind, currency, time_known"},
#   "戻り値": {"events": "時刻の順のEventの一覧"},
#   "エラー": {"ValueError": "時刻やtime_knownが読めない行がある", "OSError": "ファイルが読めない"}
# }
def load_events(path: Path | str) -> list[Event]:
    events: list[Event] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            known = row["time_known"].strip().lower()
            if known not in ("true", "false", "1", "0"):
                raise ValueError(f"time_known が読めません: {row}")
            events.append(
                Event(
                    ts_ms=iso_to_ms(row["utc_iso"]),
                    kind=row["kind"].strip(),
                    currency=row["currency"].strip(),
                    time_known=known in ("true", "1"),
                )
            )
    return sorted(events)


# {
#   "責務": {"save_events": "Eventの一覧を、時刻の順にCSVへ書く"},
#   "処理": ["親のフォルダを作る", "重複を除いて時刻の順に並べる", "見出しと各行を書く"],
#   "引数": {"path": "書き出す場所", "events": "Eventの一覧"},
#   "戻り値": [],
#   "副作用": {"path": "ファイルを上書きする"}
# }
def save_events(path: Path | str, events: Iterable[Event]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for event in sorted(set(events)):
            writer.writerow(
                [ms_to_iso(event.ts_ms), event.kind, event.currency, str(event.time_known).lower()]
            )


# {
#   "責務": {"_select": "種類で絞ったEventの一覧を返す"},
#   "処理": ["kindsがNoneなら全部、そうでなければ含まれる種類だけを残す"],
#   "引数": {"events": "Eventの一覧", "kinds": "残す種類。Noneなら全部"},
#   "戻り値": {"selected": "絞った一覧"}
# }
def _select(events: Iterable[Event], kinds: Iterable[str] | None) -> list[Event]:
    if kinds is None:
        return list(events)
    wanted = set(kinds)
    return [event for event in events if event.kind in wanted]


# {
#   "責務": {"_tokyo_day_bounds": "時刻を含む日本時間の日の、0時と24時のUTCミリ秒を返す"},
#   "処理": ["日本時間の日付を求める", "その日の0時と翌日の0時をUTCのミリ秒にする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": ["日の始まり(含む)", "日の終わり(含まない)"]
# }
def _tokyo_day_bounds(ts_ms: int) -> tuple[int, int]:
    day = datetime.fromtimestamp(ts_ms / 1000, tz=TOKYO).date()
    start = local_to_ms(day, 0, 0, TOKYO)
    return start, start + _MS_PER_DAY


# {
#   "責務": {"event_mask": "各時刻が、どれかの発表の見送りの窓の中かを返す"},
#   "処理": [
#     "種類で発表を絞る",
#     "発表ごとに窓[発表-before_min分, 発表+after_min分)を作る",
#     "unknown_full_day なら、時刻が不確かな発表の窓を日本時間のその日の0時〜24時まで広げる",
#     "窓を始まりの順に並べ、重なりをまとめる",
#     "searchsortedで各時刻の直前の窓を探し、その終わりより前なら窓の中とする"
#   ],
#   "引数": {
#     "ts_ms": "調べる時刻(UTCのエポックミリ秒)の配列",
#     "events": "Eventの一覧",
#     "before_min": "発表の何分前から見送るか",
#     "after_min": "発表の何分後まで見送るか(終わりは含まない)",
#     "kinds": "使う発表の種類。Noneなら全部",
#     "unknown_full_day": "時刻が不確かな発表は、その日本時間の日全体も窓にする"
#   },
#   "戻り値": {"mask": "ts_ms と同じ形の真偽の配列。窓の中ならTrue"},
#   "補足": ["窓は重なってもよい。まとめてから判定するので発表の数に比例した時間で済みます"]
# }
def event_mask(
    ts_ms: np.ndarray,
    events: Iterable[Event],
    before_min: float,
    after_min: float,
    kinds: Iterable[str] | None = None,
    *,
    unknown_full_day: bool = False,
) -> np.ndarray:
    times = np.asarray(ts_ms, dtype=np.int64)
    selected = _select(events, kinds)
    if not selected:
        return np.zeros(times.shape, dtype=bool)
    before_ms = int(round(before_min * _MS_PER_MIN))
    after_ms = int(round(after_min * _MS_PER_MIN))
    windows: list[tuple[int, int]] = []
    for event in selected:
        start, end = event.ts_ms - before_ms, event.ts_ms + after_ms
        if unknown_full_day and not event.time_known:
            # 時刻が不確かなので、日本時間のその日全体を含める
            day_start, day_end = _tokyo_day_bounds(event.ts_ms)
            start, end = min(start, day_start), max(end, day_end)
        if end > start:
            windows.append((start, end))
    if not windows:
        return np.zeros(times.shape, dtype=bool)
    windows.sort()
    # 重なる窓をまとめ、終わりが単調に増えるようにする
    starts: list[int] = [windows[0][0]]
    ends: list[int] = [windows[0][1]]
    for start, end in windows[1:]:
        if start <= ends[-1]:
            ends[-1] = max(ends[-1], end)
        else:
            starts.append(start)
            ends.append(end)
    start_arr = np.asarray(starts, dtype=np.int64)
    end_arr = np.asarray(ends, dtype=np.int64)
    # 時刻以下で最後に始まった窓の位置
    index = np.searchsorted(start_arr, times, side="right") - 1
    inside = index >= 0
    safe = np.clip(index, 0, None)
    return inside & (times < end_arr[safe])


# {
#   "責務": {"_event_times": "種類で絞った発表の時刻を、昇順のint64配列で返す"},
#   "処理": ["種類で絞る", "時刻を取り出して並べる"],
#   "引数": {"events": "Eventの一覧", "kinds": "使う種類。Noneなら全部"},
#   "戻り値": {"times": "昇順の発表時刻(UTCミリ秒)"}
# }
def _event_times(events: Iterable[Event], kinds: Iterable[str] | None) -> np.ndarray:
    return np.sort(np.asarray([e.ts_ms for e in _select(events, kinds)], dtype=np.int64))


# {
#   "責務": {
#     "minutes_since_last": "各時刻について、直前(同時刻を含む)の発表から何分たったかを返す"
#   },
#   "処理": [
#     "発表の時刻を昇順に並べる",
#     "searchsorted(side=right)で、時刻以下の最後の発表を探す",
#     "差を分にする。前に発表が無ければnan"
#   ],
#   "引数": {
#     "ts_ms": "調べる時刻の配列",
#     "events": "Eventの一覧",
#     "kinds": "使う種類。Noneなら全部"
#   },
#   "戻り値": {"minutes": "経過分の浮動小数の配列。発表と同時刻は0"}
# }
def minutes_since_last(
    ts_ms: np.ndarray, events: Iterable[Event], kinds: Iterable[str] | None = None
) -> np.ndarray:
    times = np.asarray(ts_ms, dtype=np.int64)
    marks = _event_times(events, kinds)
    result = np.full(times.shape, np.nan)
    if marks.size == 0:
        return result
    index = np.searchsorted(marks, times, side="right") - 1
    found = index >= 0
    result[found] = (times[found] - marks[index[found]]) / _MS_PER_MIN
    return result


# {
#   "責務": {"minutes_to_next": "各時刻について、次の(同時刻を含まない)発表まで何分かを返す"},
#   "処理": [
#     "発表の時刻を昇順に並べる",
#     "searchsorted(side=right)で、時刻より後の最初の発表を探す",
#     "差を分にする。後に発表が無ければnan"
#   ],
#   "引数": {
#     "ts_ms": "調べる時刻の配列",
#     "events": "Eventの一覧",
#     "kinds": "使う種類。Noneなら全部"
#   },
#   "戻り値": {"minutes": "残り分の浮動小数の配列"},
#   "補足": ["発表と同時刻は『もう起きた』とみなし、minutes_since_last 側で0になります"]
# }
def minutes_to_next(
    ts_ms: np.ndarray, events: Iterable[Event], kinds: Iterable[str] | None = None
) -> np.ndarray:
    times = np.asarray(ts_ms, dtype=np.int64)
    marks = _event_times(events, kinds)
    result = np.full(times.shape, np.nan)
    if marks.size == 0:
        return result
    index = np.searchsorted(marks, times, side="right")
    found = index < marks.size
    result[found] = (marks[index[found]] - times[found]) / _MS_PER_MIN
    return result
