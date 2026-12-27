# {
#   "責務": {"yahoo": "Yahoo Financeの公開チャートAPI(非公式)の足を取得して変換する"},
#   "補足": [
#     "利用は本人の利用だけで、再配布しません。非公式のため仕様が変わりえます",
#     "取引した価格の足だけで、買値と売値はありません。足は価格の種類tradeで保存します",
#     "1分足は取得元yahooです。補助の5分足と日足は、取得元の名前を分けて混ぜません",
#     "分割と併合(株数の変更)は events.splits で知ります",
#     "分割の前の足が未調整なら、分割の比で割ってそろえます(split_factors)"
#   ]
# }
import math
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

from fx_trader.http import Getter, HttpStatusError, RateLimitedError
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS, Bar
from fx_trader.sources import NonFiniteValue, SourceError, SourceRejected, decimal_value

SOURCE = "yahoo"
# ブラウザや他のサービスの名前を名乗らない
USER_AGENT = "fx-trader/0.1 (personal research)"
BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
# 足の長さごとの、取得する範囲と足の長さ(ミリ秒)
RANGES = {"1m": "5d", "5m": "60d", "1d": "5y"}
INTERVAL_MS = {"1m": MINUTE_MS, "5m": 5 * MINUTE_MS, "1d": 86_400_000}
# 外部市場の日足を取る範囲。range=maxは日足の指定でも月足や四半期の足で返るため、
# 日足のまま返る最長の20年にする
MACRO_RANGE = "20y"
# 429の後に待つ秒数。使い切っても429なら取得を止める
THROTTLE_WAITS_S = (60.0, 120.0, 240.0)
# 市場の取引時間に入っていなければならない足の割合の下限
_MIN_INSIDE_RATIO = 0.95
_TIMEZONES = {"jpx": "Asia/Tokyo", "us": "America/New_York"}
_PRICE_DIGITS = Decimal("0.0001")
_FIELDS = ("open", "high", "low", "close")
# 分割と併合の出来事を応答に含める指定
EVENTS = "split"


# {
#   "責務": {"YahooThrottled": "取得元が429を続け、待っても取得できないことを表す"},
#   "フィールド": {}
# }
class YahooThrottled(SourceError):
    pass


# {
#   "責務": {"Chart": "1回の取得で読めた足と、矛盾のため飛ばした足の件数を表す"},
#   "フィールド": {"bars": "足の一覧(古い順)", "skipped": "高値と安値が矛盾して飛ばした足の件数"}
# }
@dataclass(frozen=True)
class Chart:
    bars: list[Bar]
    skipped: int


# {
#   "責務": {"source_for": "足の長さに応じた取得元の名前を返す"},
#   "処理": ["1分はyahoo、他は長さを付けた名前にする"],
#   "引数": {"interval": "足の長さ(1m、5m、1d)"},
#   "戻り値": {"source": "取得元の名前"},
#   "エラー": {"ValueError": "知らない足の長さ"}
# }
def source_for(interval: str) -> str:
    if interval not in RANGES:
        raise ValueError(f"知らない足の長さです: {interval}")
    return SOURCE if interval == "1m" else f"{SOURCE}_{interval}"


# {
#   "責務": {"parse_chart": "チャートの応答を、足の一覧にする"},
#   "処理": [
#     "エラー、シンボル、粒度、タイムゾーン、時刻の差を確かめる",
#     "時刻を分の境界のUTCにして、足の長さの短い系列は取引時間に入っているか確かめる",
#     "日足の分の境界でない時刻(取引中の現在の足)は、飛ばして数える",
#     "分割の前の未調整の足は、分割の比で価格を割り出来高を掛ける(split_factors)",
#     "価格を4桁に丸め、空の足は飛ばし、矛盾する足や有限でない値の足は1行ずつ飛ばして数える",
#     "数値として読めない形の違いは、応答全体を失敗にする"
#   ],
#   "引数": {
#     "payload": "応答のJSON(小数はDecimal)", "symbol": "シンボル",
#     "interval": "足の長さ", "exchange": "取引所。指定すると時刻の基準を確かめる"
#   },
#   "戻り値": {"chart": "足と飛ばした件数"},
#   "エラー": {"SourceError": "形が違う、時刻の基準が合わない、足がない。1件も返さない"}
# }
def parse_chart(
    payload: object, symbol: str, interval: str = "1m", *, exchange: Exchange | None = None
) -> Chart:
    source = source_for(interval)
    result = _result(payload, symbol)
    meta = result.get("meta")
    if not isinstance(meta, dict):
        raise SourceError("metaがありません")
    if str(meta.get("symbol", "")).upper() != symbol.upper():
        raise SourceError(f"シンボルが違います: {meta.get('symbol')!r}")
    if meta.get("dataGranularity", interval) != interval:
        raise SourceError(f"粒度が違います: {meta.get('dataGranularity')!r}")
    stamps = result.get("timestamp")
    try:
        quote = result["indicators"]["quote"][0]
        columns = {name: quote[name] for name in (*_FIELDS, "volume")}
    except (KeyError, IndexError, TypeError) as error:
        raise SourceError(f"indicatorsの形が違います: {error!r}") from error
    if not isinstance(stamps, list) or not stamps:
        raise SourceError("足がありません")
    if any(
        not isinstance(values, list) or len(values) != len(stamps) for values in columns.values()
    ):
        raise SourceError("時刻と価格の長さが合いません")
    # 日足の末尾は、取引中の現在の足のことがあり、時刻が現在の時刻になる。足が終わるまで使わない
    starts = [_start_ms(stamp, lenient=interval == "1d") for stamp in stamps]
    # 昼休みなどの時刻は、値のない行として含まれる。時刻の基準は値のある足で確かめる
    traded = [
        start
        for index, start in enumerate(starts)
        if start is not None and all(columns[name][index] is not None for name in _FIELDS)
    ]
    if exchange is not None and traded:
        _check_time_basis(meta, traded, interval, exchange)

    # 分割の前の足を、分割の後の株数の単位へそろえる係数
    factors = [Decimal(str(factor)) for factor in split_factors(result, stamps, columns["close"])]
    bars, skipped = [], 0
    for index, start_ms in enumerate(starts):
        prices = [columns[name][index] for name in _FIELDS]
        if any(price is None for price in prices):
            continue
        if start_ms is None:
            skipped += 1
            continue
        volume = columns["volume"][index]
        factor = factors[index]
        try:
            values = [(decimal_value(price) / factor).quantize(_PRICE_DIGITS) for price in prices]
            if volume is not None and factor != 1:
                volume = decimal_value(volume) * factor
            bars.append(
                Bar(
                    source,
                    symbol,
                    start_ms,
                    "trade",
                    *values,
                    "file",
                    None if volume is None else decimal_value(volume),
                )
            )
        # 有限でない値(NaNや無限大)や、Barの値の違反は、この1行だけの欠けとして数える
        except ValueError, NonFiniteValue:
            skipped += 1
        # 数値として読めない形の違いは、応答全体の失敗にする
        except SourceError as error:
            raise SourceError(f"価格の形が違います: {error}") from error
    if not bars and not skipped:
        raise SourceError("足がありません")
    return Chart(bars, skipped)


# 分割の日から何日(暦日)以内に始まる区間を、取得元の返し方の乱れとして調べるか
_BLOCK_WINDOW_S = 10 * 86_400
# 乱れた区間の長さの上限(足の本数)
_BLOCK_MAX_BARS = 5
# これより比が小さい分割は、普通の値動きと区別できないので区間の戻しをしない
_BLOCK_MIN_LOG = math.log(1.5)


# {
#   "責務": {"_block_corrections": "分割の日の前後の、短い区間の二重の調整を見つける"},
#   "処理": [
#     "分割の日の近くで、直前の足からの飛びが比(またはその逆)に近い足を区間の始まりにする",
#     "数本のうちに逆向きの同じ大きさの飛びがあれば、その間を乱れた区間にする"
#   ],
#   "引数": {
#     "valid": "時刻と終値がそろった足(位置、時刻、終値)",
#     "date": "分割の日の時刻", "ratio": "分割の比"
#   },
#   "戻り値": {"found": "足の位置から、その足だけに使う係数への対応"}
# }
def _block_corrections(
    valid: list[tuple[int, int, float]], date: int, ratio: float
) -> dict[int, float]:
    size = abs(math.log(ratio))
    if size < _BLOCK_MIN_LOG:
        return {}
    limit = min(0.25, 0.3 * size)
    jumps = [0.0] + [math.log(b[2] / a[2]) for a, b in zip(valid, valid[1:], strict=False)]
    for start in range(1, len(valid)):
        if abs(valid[start][1] - date) > _BLOCK_WINDOW_S or abs(abs(jumps[start]) - size) > limit:
            continue
        back = -math.copysign(size, jumps[start])
        for end in range(start + 1, min(start + 1 + _BLOCK_MAX_BARS, len(valid))):
            if abs(jumps[end] - back) <= limit:
                # 価格は係数で割るので、下へ飛んだ区間は1より小さい係数で戻す
                factor = ratio if jumps[start] * math.log(ratio) > 0 else 1.0 / ratio
                return {valid[i][0]: factor for i in range(start, end)}
    return {}


# {
#   "責務": {"split_factors": "分割と併合の出来事から、足ごとに価格を割る係数を求める"},
#   "処理": [
#     "events.splits の各出来事で、比(numerator/denominator)を求める",
#     "分割の日の前後の短い区間だけが比で余分に割られている時は、先にその区間を戻す",
#     "出来事の日の直前の終値と、その日以後の最初の終値の飛びを測る",
#     "飛びが比に近い(比で割ると飛びが小さくなる)時だけ、出来事の日より前の足の係数に比を掛ける"
#   ],
#   "引数": {
#     "result": "応答の結果の1件", "stamps": "足の時刻(エポック秒)",
#     "closes": "足の終値(欠けはNone)"
#   },
#   "戻り値": {"factors": "足ごとの係数(1なら調整なし)。価格はこれで割り、出来高は掛ける"},
#   "補足": [
#     "Yahooの価格(quote)は通常は分割で調整済みです",
#     "ただし分割の日の前後の数日が未調整で返ることや、取り込みの時期で混ざることがあります",
#     "調整済みの応答を二重に割らないよう、実際の値の飛びで未調整かを判定します",
#     "adjcloseは配当も含めて過去の値を毎回書き換え、始値・高値・安値がないため使いません"
#   ]
# }
def split_factors(result: dict, stamps: list, closes: list) -> list[float]:
    factors = [1.0] * len(stamps)
    events = result.get("events")
    splits = events.get("splits") if isinstance(events, dict) else None
    if not isinstance(splits, dict):
        return factors
    # 時刻と終値がそろった足だけを、飛びの判定に使う
    valid = [
        (index, stamp, float(close))
        for index, (stamp, close) in enumerate(zip(stamps, closes, strict=False))
        if type(stamp) is int and close is not None and float(close) > 0
    ]
    for event in splits.values():
        try:
            date = int(event["date"])
            ratio = float(event["numerator"]) / float(event["denominator"])
        except KeyError, TypeError, ValueError, ZeroDivisionError:
            continue
        if not math.isfinite(ratio) or ratio <= 0 or ratio == 1:
            continue
        for index, factor in _block_corrections(valid, date, ratio).items():
            factors[index] *= factor
        before = [close / factors[i] for i, stamp, close in valid if stamp < date]
        after = [close / factors[i] for i, stamp, close in valid if stamp >= date]
        if not before or not after:
            continue
        jump = math.log(after[0] / before[-1])
        # 比で割った後の飛びが小さければ、分割の前の足は未調整
        if abs(jump + math.log(ratio)) >= abs(jump):
            continue
        for index, stamp in enumerate(stamps):
            if type(stamp) is int and stamp < date:
                factors[index] *= ratio
    return factors


# {
#   "責務": {"_result": "応答からエラーを確かめ、結果の1件を取り出す"},
#   "処理": ["chartの形を調べる", "エラーがあれば内容を付けて失敗にする"],
#   "引数": {"payload": "応答", "symbol": "シンボル"},
#   "戻り値": {"result": "結果の1件"},
#   "エラー": {"SourceError": "形が違う、エラーの応答、結果がない"}
# }
def _result(payload: object, symbol: str) -> dict:
    chart = payload.get("chart") if isinstance(payload, dict) else None
    if not isinstance(chart, dict):
        raise SourceError(f"chartがありません: {str(payload)[:200]}")
    error = chart.get("error")
    if error:
        raise SourceError(f"{symbol}: 取得元のエラー: {error}")
    results = chart.get("result")
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        raise SourceError(f"{symbol}: 結果がありません")
    return results[0]


# {
#   "責務": {"_start_ms": "エポック秒を、分の境界のUTCエポックミリ秒にする"},
#   "処理": ["整数か調べる", "ミリ秒にして分の境界か調べる"],
#   "引数": {"stamp": "エポック秒", "lenient": "Trueなら、分の境界でない時刻はNoneにする"},
#   "戻り値": {"ms": "エポックミリ秒。lenientで分の境界でなければNone"},
#   "エラー": {"SourceError": "整数でない、分の境界でない(lenientでない場合)"}
# }
def _start_ms(stamp: object, *, lenient: bool = False) -> int | None:
    if type(stamp) is not int:
        raise SourceError(f"時刻が整数ではありません: {stamp!r}")
    if stamp * 1000 % MINUTE_MS:
        if lenient:
            return None
        raise SourceError(f"時刻が分の境界ではありません: {stamp}")
    return stamp * 1000


# {
#   "責務": {"_check_time_basis": "時刻の基準が市場の規則と合うか確かめる"},
#   "処理": [
#     "タイムゾーンの名前を調べる", "最後の時刻のUTCとの差(gmtoffset)を規則と比べる",
#     "1分と5分の足は、足の始まりの95%以上が取引時間に入るか調べる"
#   ],
#   "引数": {
#     "meta": "応答のmeta", "starts": "足の始まり", "interval": "足の長さ", "exchange": "取引所"
#   },
#   "戻り値": [],
#   "エラー": {"SourceError": "タイムゾーン、gmtoffset、取引時間のどれかが合わない"}
# }
def _check_time_basis(meta: dict, starts: list[int], interval: str, exchange: Exchange) -> None:
    expected_zone = _TIMEZONES.get(exchange.name)
    if meta.get("exchangeTimezoneName") != expected_zone:
        raise SourceError(f"タイムゾーンが違います: {meta.get('exchangeTimezoneName')!r}")
    offset = meta.get("gmtoffset")
    expected = exchange.offset_ms(starts[-1]) // 1000
    if type(offset) is not int or offset != expected:
        raise SourceError(f"gmtoffsetが規則と合いません: {offset!r}(規則は{expected})")
    if interval == "1d":
        return
    inside = sum(1 for start in starts if exchange.is_open(start))
    if inside < _MIN_INSIDE_RATIO * len(starts):
        raise SourceError(f"時刻の基準が違う可能性があります: 取引時間の足は{inside}/{len(starts)}")


# {
#   "責務": {"fetch_chart": "1銘柄のチャートを取得して足にする"},
#   "処理": [
#     "範囲と足の長さと分割の出来事を指定して取得する",
#     "429は専用の失敗、404は拒否にして足にする"
#   ],
#   "引数": {
#     "symbol": "シンボル", "interval": "足の長さ", "get": "取得関数。名乗る名前と間隔を含む",
#     "exchange": "時刻の基準を確かめる取引所", "range_": "取得する範囲。省略はRANGESの値"
#   },
#   "戻り値": {"chart": "足と飛ばした件数"},
#   "エラー": {
#     "YahooThrottled": "429", "SourceRejected": "404などで断られた",
#     "FetchError": "接続の失敗など(そのまま送出)", "SourceError": "応答の形が違う"
#   }
# }
def fetch_chart(
    symbol: str,
    interval: str = "1m",
    *,
    get: Getter,
    exchange: Exchange | None = None,
    range_: str | None = None,
) -> Chart:
    params = {"interval": interval, "range": range_ or RANGES[interval], "events": EVENTS}
    try:
        payload = get(BASE_URL + symbol, params)
    except RateLimitedError as error:
        raise YahooThrottled(f"{symbol}: 429が返りました") from error
    except HttpStatusError as error:
        raise SourceRejected(f"{symbol}: 取得元に断られました: {error}") from error
    return parse_chart(payload, symbol, interval, exchange=exchange)


# {
#   "責務": {"fetch_with_backoff": "429が返ったら待って取り直し、それでも続けば失敗にする"},
#   "処理": ["待ちの秒数の数だけ、待って取り直す", "最後の取り直しも429なら送出する"],
#   "引数": {
#     "call": "取得する関数", "sleep": "待つ関数",
#     "waits": "429の後に待つ秒数(既定は60、120、240)"
#   },
#   "戻り値": {"value": "取得の結果"},
#   "エラー": {"YahooThrottled": "待っても429が続いた"}
# }
def fetch_with_backoff[T](
    call: Callable[[], T],
    *,
    sleep: Callable[[float], None],
    waits: tuple[float, ...] = THROTTLE_WAITS_S,
) -> T:
    for wait in waits:
        try:
            return call()
        except YahooThrottled:
            sleep(wait)
    return call()
