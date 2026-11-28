# {
#   "責務": {"histdata": "HistData.comのGeneric ASCII 1分足ファイルを取り込む"}
# }
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fx_trader.models import Bar, to_ms
from fx_trader.sources import SourceError, decimal_value
from fx_trader.storage import Store

SOURCE = "histdata"
# 夏時間の調整がないEST
_EST = timezone(timedelta(hours=-5))
_NAME = re.compile(r"DAT_ASCII_([A-Z]{3})([A-Z]{3})_M1_\d+\.csv", re.IGNORECASE)


# {
#   "責務": {"symbol_from_name": "ファイル名から銘柄を読む"},
#   "処理": ["名前の形を調べて通貨の組にする"],
#   "引数": {"name": "ファイル名"},
#   "戻り値": {"symbol": "銘柄(例 EUR_USD)"},
#   "エラー": {"SourceError": "1分足の名前の形でない"}
# }
def symbol_from_name(name: str) -> str:
    match = _NAME.fullmatch(name)
    if match is None:
        raise SourceError(f"HistDataの1分足のファイル名ではありません: {name}")
    return f"{match[1].upper()}_{match[2].upper()}"


# {
#   "責務": {"parse_m1_line": "1行を買値の1分足にする"},
#   "処理": ["区切りで分ける", "時刻をUTC-5として読む", "4本値を読む"],
#   "引数": {"line": "行", "symbol": "銘柄"},
#   "戻り値": {"bar": "足"},
#   "エラー": {"SourceError": "形か値が違う"}
# }
def parse_m1_line(line: str, symbol: str) -> Bar:
    parts = line.strip().split(";")
    try:
        if len(parts) != 6:
            raise ValueError("項目の数が違います")
        stamp = datetime.strptime(parts[0], "%Y%m%d %H%M%S").replace(tzinfo=_EST)
        open_, high, low, close = (decimal_value(text) for text in parts[1:5])
        return Bar(SOURCE, symbol, to_ms(stamp), "bid", open_, high, low, close, "file")
    except (ValueError, SourceError) as error:
        raise SourceError(f"行の形が違います: {line[:80]!r}: {error}") from error


# {
#   "責務": {"import_file": "ファイル全体を読み、全行が正しい場合だけ保存する"},
#   "処理": ["名前から銘柄を読む", "全行を変換する", "まとめて保存して履歴に残す"],
#   "引数": {"store": "保存先", "path": "ファイル"},
#   "戻り値": {"count": "取り込んだ足の件数"},
#   "エラー": {"SourceError": "名前か行の違反、または読めない"}
# }
def import_file(store: Store, path: Path) -> int:
    symbol = symbol_from_name(path.name)
    bars = []
    try:
        with path.open(encoding="ascii") as file:
            for number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    bars.append(parse_m1_line(line, symbol))
                except SourceError as error:
                    raise SourceError(f"{path.name} {number}行目: {error}") from error
    except (OSError, UnicodeDecodeError) as error:
        raise SourceError(f"ファイルを読めません: {path}: {error}") from error
    store.upsert_bars(bars)
    store.log_import(SOURCE, symbol, path.name, len(bars), "ok")
    return len(bars)
