# {
#   "責務": {"gmo_swaps": "GMOコインの外国為替FXの、日ごとのスワップの実績を取得してCSVに保存する"},
#   "補足": [
#     "取得先はスワップのページが内部で使うJSON(認証なし)です。公式のAPIの仕様には載っていません",
#     "値は1万通貨あたりの円で、付与の日数(swapDays)の分を含みます。0日の日は付与がありません",
#     "銘柄の番号は、スワップのページのスクリプトの対応表(2026-12-02に確認)です",
#     "設計: docs/features/fx-swaps.md"
#   ]
# }
import csv
import datetime as dt
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from fx_trader.sources import SourceError, finite_float

CALENDAR_URL = "https://coin.z.com/api/v1/fx/master/getSwapCalender"

PRODUCT_IDS: dict[str, int] = {
    "USD_JPY": 100001,
    "EUR_JPY": 100002,
    "GBP_JPY": 100003,
    "AUD_JPY": 100004,
    "NZD_JPY": 100005,
    "CAD_JPY": 100006,
    "CHF_JPY": 100007,
    "EUR_USD": 100008,
    "TRY_JPY": 100009,
    "ZAR_JPY": 100010,
    "MXN_JPY": 100011,
    "GBP_USD": 100012,
    "AUD_USD": 100013,
    "NZD_USD": 100014,
    "HUF_JPY": 100015,
    "SEK_JPY": 100016,
    "EUR_GBP": 100017,
    "AUD_NZD": 100018,
    "AUD_CAD": 100019,
    "NZD_CAD": 100020,
    "NOK_SEK": 100021,
}


# {
#   "責務": {"SwapRow": "1銘柄1日のスワップを保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "day": "付与の日", "buy": "買いの1万通貨あたりの円(付与の日数分)",
#     "sell": "売りの同じ値", "days": "付与の日数"
#   }
# }
@dataclass(frozen=True)
class SwapRow:
    symbol: str
    day: dt.date
    buy: float
    sell: float
    days: int


# {
#   "責務": {"calendar_url": "銘柄と月のスワップの表のURLを返す"},
#   "引数": {"symbol": "銘柄", "year": "年", "month": "月"},
#   "戻り値": {"url": "URL"},
#   "エラー": {"KeyError": "知らない銘柄"}
# }
def calendar_url(symbol: str, year: int, month: int) -> str:
    return f"{CALENDAR_URL}?productId={PRODUCT_IDS[symbol]}&year_month={year:04d}{month:02d}"


# {
#   "責務": {"parse_calendar": "月の表のJSONを、行の一覧にする"},
#   "処理": [
#     "状態が0でなければ失敗にする", "日付、買い、売り、日数を読む",
#     "買いと売りは有限の数値だけ受け付ける",
#     "使う日(wanted)でない行の非有限な買い・売りは、その行だけ飛ばす(月全体は拒否しない)"
#   ],
#   "引数": {
#     "body": "JSONの本文", "symbol": "銘柄",
#     "wanted": "使う日かを返す関数。Noneなら全行を検査する"
#   },
#   "戻り値": {"rows": "SwapRowの一覧"},
#   "エラー": {
#     "ValueError": "状態が0でない、形が違う",
#     "SourceError": "使う日の買いまたは売りがNaNや無限大"
#   },
#   "補足": ["使わない日の欠けを月全体の失敗にすると、その日の記録が止まるため"]
# }
def parse_calendar(
    body: bytes, symbol: str, wanted: Callable[[dt.date], bool] | None = None
) -> list[SwapRow]:
    payload = json.loads(body)
    if payload.get("status") != 0:
        raise ValueError(f"スワップの表の状態が違います: {payload.get('messages')}")
    rows = []
    for item in payload.get("data") or []:
        text = str(item["swapDate"])
        day = dt.date(int(text[:4]), int(text[4:6]), int(text[6:]))
        try:
            buy = finite_float(item["swapBuy"])
            sell = finite_float(item["swapSell"])
        except SourceError:
            # 使わない日の非有限な値は、その1行だけの欠けとして飛ばす
            if wanted is not None and not wanted(day):
                continue
            raise
        rows.append(SwapRow(symbol, day, buy, sell, int(item["swapDays"])))
    return rows


# {
#   "責務": {"fetch_history": "銘柄と月の範囲の、スワップの表を取得する"},
#   "処理": [
#     "月ごとに取得して読む。空の月は飛ばす",
#     "wantedを渡すと、使わない日の非有限な行は飛ばす"
#   ],
#   "引数": {
#     "symbols": "銘柄", "months": "(年, 月)の列", "get": "URLから本文を返す関数",
#     "wanted": "使う日かを返す関数。Noneなら全行を検査する"
#   },
#   "戻り値": {"rows": "SwapRowの一覧"}
# }
def fetch_history(
    symbols: Iterable[str],
    months: Iterable[tuple[int, int]],
    get: Callable[[str], bytes],
    wanted: Callable[[dt.date], bool] | None = None,
) -> list[SwapRow]:
    rows: list[SwapRow] = []
    span = list(months)
    for symbol in symbols:
        for year, month in span:
            rows.extend(parse_calendar(get(calendar_url(symbol, year, month)), symbol, wanted))
    return rows


# {
#   "責務": {"save_rows": "行をCSVに書く"},
#   "引数": {"path": "CSVのパス", "rows": "行"},
#   "副作用": {"ファイル": "CSVを書く"}
# }
def save_rows(path: Path, rows: Iterable[SwapRow]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symbol", "day", "buy", "sell", "days"])
        for row in rows:
            writer.writerow([row.symbol, row.day.isoformat(), row.buy, row.sell, row.days])


# {
#   "責務": {"load_rows": "CSVから行を読む"},
#   "引数": {"path": "CSVのパス"},
#   "戻り値": {"rows": "SwapRowの一覧"}
# }
def load_rows(path: Path) -> list[SwapRow]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [
            SwapRow(
                r["symbol"],
                dt.date.fromisoformat(r["day"]),
                float(r["buy"]),
                float(r["sell"]),
                int(r["days"]),
            )
            for r in csv.DictReader(handle)
        ]


# {
#   "責務": {"annual_rates": "1日あたりのスワップを、建値に対する年率の割合に直す"},
#   "処理": ["付与のある日だけ、(円÷日数)×365÷(1万通貨の円の価値)にする"],
#   "引数": {"rows": "1銘柄の行", "jpy_per_unit": "日付→1通貨(銘柄の先の通貨)の円の価値"},
#   "戻り値": {"rates": "(日付, 買いの年率, 売りの年率)の一覧。価値の無い日は除く"},
#   "補足": ["円のクロスでない銘柄(EUR_USDなど)も円で付くので、先の通貨の円の価値で割ります"]
# }
def annual_rates(
    rows: Iterable[SwapRow], jpy_per_unit: dict[dt.date, float]
) -> list[tuple[dt.date, float, float]]:
    out = []
    for row in rows:
        value = jpy_per_unit.get(row.day)
        if row.days <= 0 or not value:
            continue
        scale = 365.0 / (row.days * 10_000 * value)
        out.append((row.day, row.buy * scale, row.sell * scale))
    return out
