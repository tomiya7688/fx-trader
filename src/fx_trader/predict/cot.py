# {
#   "責務": {"predict.cot": "CFTCの建玉の取得、保存、読み込みと、組の偏りの値を扱う"}
# }
import csv
import json
import urllib.parse
from bisect import insort
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np

from fx_trader.reports import open_csv

# CFTCの公式APIの、Legacy Futures Onlyのデータセット。認証と鍵は使わない
SOURCE_URL = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
# 通貨と、その通貨の先物の市場の番号
CURRENCIES = {"JPY": "097741", "EUR": "099741", "GBP": "096742", "AUD": "232741"}
# 建玉の相手になる通貨。偏りは0とする
_BASE_CURRENCY = "USD"
# 1回の応答の上限の件数
_PAGE_LIMIT = 1000
# 報告日(火曜)から、利用できるとする日までの日数
_PUBLISH_DAYS = 7
_DAY_MS = 86_400_000
# ばらつきがこれ以下なら、丸めの誤差とみなして0とする
_ZERO_DEVIATION = 1e-12
# 保存するファイルの見出し
_HEADER = [
    "report_date",
    "currency",
    "long",
    "short",
    "open_interest",
    "source_url",
    "fetched_ms",
]


# {
#   "責務": {"CotRow": "1つの報告日の、1つの通貨の建玉を保持する"},
#   "フィールド": {
#     "report_date": "報告日", "currency": "通貨", "long": "非商業部門の買いの枚数",
#     "short": "非商業部門の売りの枚数", "open_interest": "建玉の合計の枚数"
#   }
# }
@dataclass(frozen=True)
class CotRow:
    report_date: date
    currency: str
    long: int
    short: int
    open_interest: int


# {
#   "責務": {"fetch_cot": "対象の通貨の、指定の日からの建玉の行を取得する"},
#   "処理": [
#     "市場の番号と開始の日で絞り、報告日と番号の順に取得する",
#     "上限と同じ件数の応答の場合は、位置をずらして次を読む",
#     "項目と値を検査し、報告日と通貨が重なる行を断る"
#   ],
#   "引数": {"read": "URLを受けて本文を返す関数", "since": "開始の報告日(含む)"},
#   "戻り値": {"rows": "取得した順の行"},
#   "エラー": {
#     "ValueError": "JSONでない、一覧でない、項目の欠け、不正な値、行の重複",
#     "FetchError": "readが取得できない場合",
#     "HttpStatusError": "readが失敗の応答を受けた場合"
#   }
# }
def fetch_cot(read: Callable[[str], bytes], since: date) -> list[CotRow]:
    codes = ",".join(f"'{code}'" for code in CURRENCIES.values())
    condition = (
        f"cftc_contract_market_code in({codes}) "
        f"AND report_date_as_yyyy_mm_dd>='{since.isoformat()}'"
    )
    rows: list[CotRow] = []
    seen: set[tuple[date, str]] = set()
    offset = 0
    while True:
        query = urllib.parse.urlencode(
            {
                "$where": condition,
                "$order": "report_date_as_yyyy_mm_dd,cftc_contract_market_code",
                "$limit": _PAGE_LIMIT,
                "$offset": offset,
            }
        )
        page = json.loads(read(f"{SOURCE_URL}?{query}"))
        if not isinstance(page, list):
            raise ValueError("建玉の応答が一覧ではありません")
        for item in page:
            # 重複はここで断るので、位置が効かない応答でも読み続けない
            _add_unique(rows, seen, _api_row(item))
        if len(page) < _PAGE_LIMIT:
            return rows
        offset += len(page)


# {
#   "責務": {"save_cot": "建玉の行を、取得元のURLと取得の時刻を付けてCSVに保存する"},
#   "処理": ["作業用のファイルに全部の行を書いてから、保存先を置き換える"],
#   "引数": {"path": "保存先", "rows": "行", "fetched_ms": "取得の時刻(UTCのエポックミリ秒)"},
#   "戻り値": [],
#   "副作用": {"ファイル": "成功した時だけ保存先を上書きする"},
#   "エラー": {"OSError": "書けない場合。前のファイルは残る"}
# }
def save_cot(path: Path, rows: Sequence[CotRow], fetched_ms: int) -> None:
    with open_csv(path, _HEADER) as writer:
        for row in rows:
            writer.writerow(
                [
                    row.report_date.isoformat(),
                    row.currency,
                    row.long,
                    row.short,
                    row.open_interest,
                    SOURCE_URL,
                    fetched_ms,
                ]
            )


# {
#   "責務": {"check_replacement": "取得した結果で保存先を置き換えてよいか調べる"},
#   "処理": [
#     "4通貨の全部の行があるか調べる",
#     "読める前のファイルがある場合は、結果の一番早い報告日がそれより後でないか調べる"
#   ],
#   "引数": {"path": "保存先", "rows": "取得した行"},
#   "戻り値": [],
#   "エラー": {
#     "ValueError": "行がない通貨がある、前のファイルより後から始まる",
#     "OSError": "前のファイルがあるのに読み出せない"
#   },
#   "補足": ["前のファイルがないか壊れている場合は、置き換えを止めません"]
# }
def check_replacement(path: Path, rows: Sequence[CotRow]) -> None:
    found = {row.currency for row in rows}
    missing = [name for name in CURRENCIES if name not in found]
    if missing:
        raise ValueError(f"行がない通貨があります: {', '.join(missing)}")
    try:
        old = load_cot(path)
    except FileNotFoundError, ValueError:
        return
    if not old:
        return
    first = min(row.report_date for row in rows)
    old_first = min(row.report_date for row in old)
    if old_first < first:
        raise ValueError(
            f"結果は{first}からで、前のファイルは{old_first}から始まります。"
            f"--since に{old_first}以前の日付を指定してください"
        )


# {
#   "責務": {"load_cot": "保存した建玉の行を読み込む"},
#   "処理": [
#     "見出し、列の数、日付、通貨、数、行の重複を検査して読む",
#     "beforeを指定すると、報告日がその日以後の行は日付だけ見て、値を解釈せずに飛ばす"
#   ],
#   "引数": {"path": "保存先", "before": "この日以後の報告日の行を読まない(Noneは全部)"},
#   "戻り値": {"rows": "ファイルの順の行"},
#   "エラー": {"ValueError": "壊れている場合", "OSError": "ファイルがないか読めない場合"}
# }
def load_cot(path: Path, before: date | None = None) -> list[CotRow]:
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as file:
            lines = list(csv.reader(file, strict=True))
    except csv.Error as error:
        raise ValueError(f"建玉のファイルを読めません: {path}: {error}") from error
    if not lines or lines[0] != _HEADER:
        raise ValueError(f"建玉のファイルの見出しが違います: {path}")
    rows: list[CotRow] = []
    seen: set[tuple[date, str]] = set()
    for line in lines[1:]:
        if len(line) != len(_HEADER):
            raise ValueError(f"建玉のファイルの列の数が違います: {path}")
        record = dict(zip(_HEADER, line, strict=True))
        if before is not None and date.fromisoformat(record["report_date"]) >= before:
            continue
        if record["currency"] not in CURRENCIES:
            raise ValueError(f"建玉のファイルに知らない通貨があります: {record['currency']!r}")
        # 取得の時刻は最後の列なので、途中で切れた行も見つけられる
        _count("fetched_ms", record["fetched_ms"])
        row = _row(
            date.fromisoformat(record["report_date"]),
            record["currency"],
            record["long"],
            record["short"],
            record["open_interest"],
        )
        _add_unique(rows, seen, row)
    return rows


# {
#   "責務": {"available_ms": "報告日の建玉を利用できる時刻を返す"},
#   "処理": [
#     "通常は報告日の7日後の0時(UTC)にする",
#     "公表が遅れた範囲の報告日は、設定の日付と通常の遅い方にする"
#   ],
#   "引数": {
#     "report_date": "報告日",
#     "delays": "始め、終わり(含む)、利用できる日の3つのISO形式の日付の一覧"
#   },
#   "戻り値": {"ms": "UTCのエポックミリ秒"}
# }
def available_ms(report_date: date, delays: Sequence[Sequence[str]]) -> int:
    usable = report_date + timedelta(days=_PUBLISH_DAYS)
    for first, last, released in delays:
        if date.fromisoformat(first) <= report_date <= date.fromisoformat(last):
            usable = max(usable, date.fromisoformat(released))
    return _midnight_ms(usable)


# {
#   "責務": {"_midnight_ms": "日付の0時(UTC)の時刻を返す"},
#   "処理": ["0時の日時にして、ミリ秒にする"],
#   "引数": {"day": "日付"},
#   "戻り値": {"ms": "UTCのエポックミリ秒"}
# }
def _midnight_ms(day: date) -> int:
    return int(datetime.combine(day, time(), UTC).timestamp()) * 1000


# {
#   "責務": {"pair_values": "予測の時刻ごとに、組の建玉の偏りの偏差を返す"},
#   "処理": [
#     "通貨の値を、買いから売りを引いて建玉の合計で割った値にする。米ドルは0",
#     "両方の通貨の行がある週だけ、前の通貨の値から後の通貨の値を引く",
#     "各時刻までに利用できる週のうち、報告日が新しい方からweeks週を使う",
#     "一番新しい週の値から平均を引き、ばらつき(標準偏差)で割る",
#     "一番新しい週の報告日の0時(UTC)から期限の日数を超えた時刻は、値なしにする"
#   ],
#   "引数": {
#     "rows": "建玉の行", "symbol": "USD_JPYのような銘柄",
#     "ts_ms": "予測の時刻(UTCのエポックミリ秒)の配列",
#     "delays": "公表が遅れた範囲。available_msと同じ形",
#     "weeks": "偏差に使う週の数の上限", "min_weeks": "偏差に必要な週の数",
#     "max_age_days": "一番新しい週の報告日から、値を使える日数"
#   },
#   "戻り値": {
#     "values": "時刻と同じ形の偏差。対象外の銘柄、週の不足、ばらつきが0、古い値の時刻はnan"
#   },
#   "補足": ["利用できる時刻が時刻より後の行は、平均にも一番新しい値にも使いません"]
# }
def pair_values(
    rows: Sequence[CotRow],
    symbol: str,
    ts_ms: np.ndarray,
    delays: Sequence[Sequence[str]],
    weeks: int = 52,
    min_weeks: int = 26,
    max_age_days: int = 21,
) -> np.ndarray:
    currencies = symbol.split("_")
    known = {*CURRENCIES, _BASE_CURRENCY}
    if len(currencies) != 2 or len(set(currencies)) != 2 or not known.issuperset(currencies):
        return np.full(np.shape(ts_ms), np.nan)

    # 通貨ごとの、報告日と値の対応
    shares: dict[str, dict[date, float]] = {name: {} for name in CURRENCIES}
    for row in rows:
        shares[row.currency][row.report_date] = (row.long - row.short) / row.open_interest
    days = set.intersection(*(set(shares[name]) for name in currencies if name != _BASE_CURRENCY))
    base, quote = (shares.get(name, {}) for name in currencies)
    # 利用できる時刻の順の、(利用できる時刻, 報告日, 組の値)
    released = sorted(
        (available_ms(day, delays), day, base.get(day, 0.0) - quote.get(day, 0.0)) for day in days
    )

    # levels[n]は、先にn週が利用できる場合の偏差。週は報告日の順に持つ
    levels = np.full(len(released) + 1, np.nan)
    # newest[n]は、その時の一番新しい報告日の0時(UTC)。値がないnは使わないので0
    newest = np.zeros(len(released) + 1, dtype=np.int64)
    usable: list[tuple[date, float]] = []
    for count, (_, day, value) in enumerate(released, 1):
        insort(usable, (day, value))
        newest[count] = _midnight_ms(usable[-1][0])
        window = np.array([item for _, item in usable[-weeks:]])
        if len(window) < min_weeks:
            continue
        spread = window.std()
        if spread > _ZERO_DEVIATION:
            levels[count] = (window[-1] - window.mean()) / spread
    times = np.array([moment for moment, _, _ in released], dtype=np.int64)
    # 利用できる時刻がちょうど予測の時刻の週は使う
    counts = np.searchsorted(times, ts_ms, side="right")
    stale = ts_ms - newest[counts] > max_age_days * _DAY_MS
    return np.where(stale, np.nan, levels[counts])


# {
#   "責務": {"_api_row": "取得元の応答の1行をCotRowにする"},
#   "処理": ["必要な項目を調べ、市場の番号を通貨に、日時を日付にする"],
#   "引数": {"item": "応答の行"},
#   "戻り値": {"row": "行"},
#   "エラー": {"ValueError": "形の違い、項目の欠け、知らない番号、不正な値"}
# }
def _api_row(item: object) -> CotRow:
    if not isinstance(item, dict):
        raise ValueError(f"建玉の行が表ではありません: {item!r}")
    try:
        code = item["cftc_contract_market_code"]
        stamp = item["report_date_as_yyyy_mm_dd"]
        counts = [
            item[name]
            for name in (
                "noncomm_positions_long_all",
                "noncomm_positions_short_all",
                "open_interest_all",
            )
        ]
    except KeyError as error:
        raise ValueError(f"建玉の項目がありません: {error}") from error
    currency = next((name for name, value in CURRENCIES.items() if value == code), None)
    if currency is None:
        raise ValueError(f"知らない市場の番号です: {code!r}")
    if not isinstance(stamp, str):
        raise ValueError(f"報告日が文字列ではありません: {stamp!r}")
    return _row(datetime.fromisoformat(stamp).date(), currency, *counts)


# {
#   "責務": {"_row": "文字列の枚数を検査して、CotRowを作る"},
#   "処理": [
#     "枚数を整数にする",
#     "建玉の合計が0の行と、買いか売りが合計を超える行を断る"
#   ],
#   "引数": {
#     "report_date": "報告日", "currency": "通貨", "long": "買いの枚数の文字列",
#     "short": "売りの枚数の文字列", "open_interest": "建玉の合計の文字列"
#   },
#   "戻り値": {"row": "行"},
#   "エラー": {"ValueError": "0以上の整数でない、建玉の合計が0、枚数が合計を超える"}
# }
def _row(
    report_date: date, currency: str, long: object, short: object, open_interest: object
) -> CotRow:
    row = CotRow(
        report_date,
        currency,
        _count("long", long),
        _count("short", short),
        _count("open_interest", open_interest),
    )
    # 合計で割るので、0は使えない
    if row.open_interest == 0:
        raise ValueError(f"建玉の合計が0です: {report_date} {currency}")
    if max(row.long, row.short) > row.open_interest:
        raise ValueError(f"枚数が建玉の合計を超えています: {report_date} {currency}")
    return row


# {
#   "責務": {"_count": "枚数などの文字列を0以上の整数にする"},
#   "処理": ["半角の数字だけの文字列を受け付ける"],
#   "引数": {"name": "項目名", "value": "値"},
#   "戻り値": {"number": "整数"},
#   "エラー": {"ValueError": "文字列でない、負、小数、空"}
# }
def _count(name: str, value: object) -> int:
    if not isinstance(value, str) or not (value.isascii() and value.isdigit()):
        raise ValueError(f"{name} は0以上の整数にします: {value!r}")
    return int(value)


# {
#   "責務": {"_add_unique": "報告日と通貨が重ならない行を一覧に足す"},
#   "処理": ["重なる場合は断り、そうでなければ足して覚える"],
#   "引数": {"rows": "行の一覧", "seen": "足した報告日と通貨の組", "row": "足す行"},
#   "戻り値": [],
#   "副作用": {"rows": "行を足す", "seen": "組を足す"},
#   "エラー": {"ValueError": "重複"}
# }
def _add_unique(rows: list[CotRow], seen: set[tuple[date, str]], row: CotRow) -> None:
    key = (row.report_date, row.currency)
    if key in seen:
        raise ValueError(f"建玉の行が重複しています: {row.report_date} {row.currency}")
    seen.add(key)
    rows.append(row)
