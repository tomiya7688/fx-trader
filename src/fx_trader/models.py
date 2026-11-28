# {
#   "責務": {"models": "取得元に依存しない共通のデータ型と、値の検査を定義する"}
# }
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

MINUTE_MS = 60_000
PRICE_TYPES = ("bid", "ask", "trade")
# 足の取得方法の優先順位。大きいほど優先する
ORIGIN_RANK = {"quote": 1, "file": 2, "execution": 3, "broker": 4}


# {
#   "責務": {"Quote": "ある時点の買値と売値を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄", "ts_ms": "UTCのエポックミリ秒",
#     "bid": "買値(Bid)", "ask": "売値(Ask)"
#   }
# }
@dataclass(frozen=True)
class Quote:
    source: str
    symbol: str
    ts_ms: int
    bid: Decimal
    ask: Decimal

    # {
    #   "責務": {"__post_init__": "気配の値を検査する"},
    #   "処理": ["価格が有限の正の数か調べる", "買値が売値以下か調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "価格の違反"}
    # }
    def __post_init__(self) -> None:
        _check_positive(self.bid, self.ask)
        if self.bid > self.ask:
            raise ValueError(f"bidがaskを超えています: {self}")


# {
#   "責務": {"Bar": "1分間の始値、高値、安値、終値を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄", "start_ms": "開始のUTCエポックミリ秒",
#     "price_type": "bid、ask、tradeのどれか", "open": "始値", "high": "高値",
#     "low": "安値", "close": "終値", "origin": "足の取得方法", "volume": "数量(ない場合はNone)"
#   }
# }
@dataclass(frozen=True)
class Bar:
    source: str
    symbol: str
    start_ms: int
    price_type: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    origin: str
    volume: Decimal | None = None

    # {
    #   "責務": {"__post_init__": "足の値を検査する"},
    #   "処理": ["分の境界と種類を調べる", "価格を調べる", "高値と安値の関係を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値の違反"}
    # }
    def __post_init__(self) -> None:
        if self.start_ms % MINUTE_MS:
            raise ValueError(f"開始が分の境界ではありません: {self.start_ms}")
        if self.price_type not in PRICE_TYPES or self.origin not in ORIGIN_RANK:
            raise ValueError(f"種類が不明です: {self.price_type}, {self.origin}")
        prices = (self.open, self.high, self.low, self.close)
        _check_positive(*prices)
        if self.high != max(prices) or self.low != min(prices):
            raise ValueError(f"高値か安値が矛盾しています: {self}")
        if self.volume is not None and (not self.volume.is_finite() or self.volume < 0):
            raise ValueError(f"数量が不正です: {self.volume}")


# {
#   "責務": {"Execution": "業者で成立した約定1件を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄", "exec_id": "業者の約定番号",
#     "ts_ms": "UTCのエポックミリ秒", "price": "価格", "size": "数量"
#   }
# }
@dataclass(frozen=True)
class Execution:
    source: str
    symbol: str
    exec_id: int
    ts_ms: int
    price: Decimal
    size: Decimal

    # {
    #   "責務": {"__post_init__": "約定の値を検査する"},
    #   "処理": ["価格と数量が有限の正の数か調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値の違反"}
    # }
    def __post_init__(self) -> None:
        _check_positive(self.price, self.size)


# {
#   "責務": {"Market": "取得元が取り扱う銘柄1件を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "取得元の銘柄名そのまま",
#     "kind": "fx、spot(現物)、margin(証拠金)、futures(先物)。知らない種類は応答の値の小文字"
#   }
# }
@dataclass(frozen=True)
class Market:
    source: str
    symbol: str
    kind: str

    # {
    #   "責務": {"__post_init__": "銘柄の値を検査する"},
    #   "処理": ["銘柄名と種類が空でない文字列か調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "文字列でないか空"}
    # }
    def __post_init__(self) -> None:
        for value in (self.symbol, self.kind):
            if not isinstance(value, str) or not value:
                raise ValueError(f"銘柄名か種類が不正です: {value!r}")


# {
#   "責務": {"to_ms": "タイムゾーン付きの日時をUTCのエポックミリ秒にする"},
#   "処理": ["タイムゾーンを調べる", "起点との差を整数で計算する"],
#   "引数": {"value": "タイムゾーン付きの日時"},
#   "戻り値": {"ms": "エポックミリ秒"},
#   "エラー": {"ValueError": "タイムゾーンがない"}
# }
def to_ms(value: datetime) -> int:
    if value.utcoffset() is None:
        raise ValueError(f"タイムゾーンがありません: {value}")
    # floatを経由せず、整数で計算する
    delta = value - datetime.fromisoformat("1970-01-01T00:00:00+00:00")
    return (delta.days * 86_400 + delta.seconds) * 1000 + delta.microseconds // 1000


# {
#   "責務": {"_check_positive": "値が有限の正のDecimalか調べる"},
#   "処理": ["型、有限性、符号を順に調べる"],
#   "引数": {"values": "調べる値"},
#   "戻り値": [],
#   "エラー": {"ValueError": "Decimalでない、有限でない、0以下"}
# }
def _check_positive(*values: Decimal) -> None:
    for value in values:
        if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
            raise ValueError(f"有限の正のDecimalではありません: {value!r}")
