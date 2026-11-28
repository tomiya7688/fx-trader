# {
#   "責務": {"fxcm": "FXCMが個人利用向けに公開する週単位の1分足ファイルを読む"}
# }
import csv
import gzip
import io
import zlib
from datetime import UTC, datetime

from fx_trader.models import Bar, to_ms
from fx_trader.sources import SourceError, decimal_value

SOURCE = "fxcm"
BASE_URL = "https://candledata.fxcorporate.com/m1"
# 公式の説明にある最初の年
FIRST_YEAR = 2012
_TIME_FORMAT = "%m/%d/%Y %H:%M:%S.%f"
_PRICES = ("Open", "High", "Low", "Close")


# {
#   "責務": {"candle_url": "1週間分の1分足ファイルのURLを作る"},
#   "処理": ["銘柄の区切りを除いて組み立てる"],
#   "引数": {"symbol": "銘柄(例 USD_JPY)", "year": "年", "week": "週の番号(1から)"},
#   "戻り値": {"url": "ファイルのURL"}
# }
def candle_url(symbol: str, year: int, week: int) -> str:
    return f"{BASE_URL}/{symbol.replace('_', '')}/{year}/{week}.csv.gz"


# {
#   "責務": {"parse_candles": "圧縮されたCSVを買値と売値の1分足にする"},
#   "処理": [
#     "展開する", "見出しを調べる",
#     "時刻をUTCとして読み、1行から買値と売値の足を作る"
#   ],
#   "引数": {"body": "gzipのバイト列", "symbol": "銘柄"},
#   "戻り値": {"bars": "足の一覧(行ごとに買値、売値の順)"},
#   "エラー": {"SourceError": "圧縮でない、見出しか行の形が違う、行がない。1件も返さない"}
# }
def parse_candles(body: bytes, symbol: str) -> list[Bar]:
    try:
        text = gzip.decompress(body).decode("utf-8-sig")
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as error:
        raise SourceError(f"圧縮されたCSVではありません: {body[:40]!r}") from error
    reader = csv.DictReader(io.StringIO(text))
    required = {"DateTime"} | {side + name for side in ("Bid", "Ask") for name in _PRICES}
    if not required <= set(reader.fieldnames or []):
        raise SourceError(f"見出しが違います: {reader.fieldnames}")
    bars = []
    for number, row in enumerate(reader, start=2):
        try:
            stamp = datetime.strptime(row["DateTime"], _TIME_FORMAT).replace(tzinfo=UTC)
            start_ms = to_ms(stamp)
            for side in ("Bid", "Ask"):
                prices = [decimal_value(row[side + name]) for name in _PRICES]
                bars.append(Bar(SOURCE, symbol, start_ms, side.lower(), *prices, "file"))
        except (TypeError, ValueError, SourceError) as error:
            raise SourceError(f"{number}行目の形が違います: {error}") from error
    if not bars:
        # 中身のない週を完了にしないため、失敗にする
        raise SourceError("足がありません")
    return bars
