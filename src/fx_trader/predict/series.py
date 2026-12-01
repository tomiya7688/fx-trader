# {
#   "責務": {"series": "保存した1分足を中値の配列にして読み込み、欠けを扱う"}
# }
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.models import MINUTE_MS, Bar
from fx_trader.storage import Store

_HOUR_MS = 3_600_000
_JST_HOURS = 9
# SQLiteの整数の上限。全期間の読み出しに使う
_ALL_END_MS = 2**63 - 1


# {
#   "責務": {"Series": "中値の足とスプレッドを、同じ長さの配列で保持する"},
#   "フィールド": {
#     "ts_ms": "足の開始のUTCエポックミリ秒(int64、昇順)", "open": "中値の始値",
#     "high": "中値の高値", "low": "中値の安値", "close": "中値の終値",
#     "spread": "足の終わりのスプレッド(価格差)。記録した買値と売値からは差の大きさ"
#   }
# }
@dataclass(frozen=True, eq=False)
class Series:
    ts_ms: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    spread: np.ndarray


# {
#   "責務": {"load_series": "期間内の1分足を、中値の配列として読み込む"},
#   "処理": [
#     "約定、売値、買値の足の有無から中値の作り方を選ぶ",
#     "1件ずつ読みながら配列に追加する",
#     "追加した領域をnumpyの配列にする"
#   ],
#   "引数": {
#     "store": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "start_ms": "開始(含む)", "end_ms": "終了(含まない)",
#     "assumed_spread": "時刻から仮定のスプレッドを返す関数。約定の足か買値だけの場合に必要",
#     "prefer_quotes": "Trueなら、期間内に買値と売値の足があれば約定の足より優先する",
#     "quotes_only": "Trueなら、買値と売値の足がそろう分だけを使う。仮定のスプレッドは使わない",
#     "choose_from_ms": "中値の作り方は、この時刻から終了までの足の有無で選ぶ。Noneは開始から"
#   },
#   "戻り値": {"series": "中値の足。該当する足がなければ長さ0"},
#   "エラー": {"ValueError": "仮定が必要なのにassumed_spreadがない、仮定の値が求められない"}
# }
def load_series(
    store: Store,
    source: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    assumed_spread: Callable[[int], float] | None = None,
    *,
    prefer_quotes: bool = False,
    quotes_only: bool = False,
    choose_from_ms: int | None = None,
) -> Series:
    times = array("q")
    # 始値、高値、安値、終値、スプレッドの順
    columns = tuple(array("d") for _ in range(5))
    if quotes_only:
        rows = _quote_rows(store, source, symbol, start_ms, end_ms)
    else:
        rows = _mid_rows(
            store,
            source,
            symbol,
            start_ms,
            end_ms,
            assumed_spread,
            prefer_quotes,
            start_ms if choose_from_ms is None else choose_from_ms,
        )
    with closing(rows):
        for ts_ms, *values in rows:
            times.append(ts_ms)
            for column, value in zip(columns, values, strict=True):
                column.append(value)
    return Series(
        np.frombuffer(times, dtype=np.int64),
        *(np.frombuffer(column, dtype=np.float64) for column in columns),
    )


# {
#   "責務": {"_quote_rows": "買値と売値の足がそろう分から、中値の足を1件ずつ作る"},
#   "処理": ["両方の読み出しを開いて組にする", "片方が先に終わっても、両方の読み出しを閉じる"],
#   "引数": {
#     "store": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "start_ms": "開始(含む)", "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"rows": "(開始時刻, 始値, 高値, 安値, 終値, スプレッド)の反復子"},
#   "補足": ["読みかけを残すと、記録の処理の書き込みの整理が止まります"]
# }
def _quote_rows(
    store: Store, source: str, symbol: str, start_ms: int, end_ms: int
) -> Iterator[tuple[int, float, float, float, float, float]]:
    with (
        closing(store.iter_bars(source, symbol, "bid", start_ms, end_ms)) as bids,
        closing(store.iter_bars(source, symbol, "ask", start_ms, end_ms)) as asks,
    ):
        yield from _paired_rows(bids, asks)


# {
#   "責務": {"_mid_rows": "保存した足から、中値の足を1件ずつ作る"},
#   "処理": [
#     "作り方を選ぶ期間の足の有無を調べる",
#     "気配を優先して買値と売値がある場合を除き、約定の足があれば仮定のスプレッドを付ける",
#     "約定の足を使わず売値の足があれば、買値と売値がそろう分だけを使う",
#     "売値の足もなければ、買値の足に仮定のスプレッドを付ける"
#   ],
#   "引数": {
#     "store": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "start_ms": "開始", "end_ms": "終了", "assumed_spread": "仮定のスプレッドを返す関数かNone",
#     "prefer_quotes": "Trueなら、買値と売値の足の両方がある場合は約定の足を使わない",
#     "choose_from_ms": "作り方を選ぶ期間の開始。終了は読む期間と同じ"
#   },
#   "戻り値": {"rows": "(開始時刻, 始値, 高値, 安値, 終値, スプレッド)の反復子"},
#   "エラー": {"ValueError": "仮定のスプレッドが必要なのにない"},
#   "補足": [
#     "記録した気配は期間が短いので、指定がなければ約定の足がある時は気配の足を使いません",
#     "作り方を選ぶ期間より前の足は、作り方を変えません。選んだ種類の足だけを前へ延ばします",
#     "終値の売値が買値より低い分も残し、差の大きさをスプレッドにします"
#   ]
# }
def _mid_rows(
    store: Store,
    source: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    assumed_spread: Callable[[int], float] | None,
    prefer_quotes: bool,
    choose_from_ms: int,
) -> Iterator[tuple[int, float, float, float, float, float]]:
    chosen = (choose_from_ms, end_ms)
    quoted = prefer_quotes and _has_both_sides(store, source, symbol, *chosen)
    if not quoted and _has_bars(store, source, symbol, "trade", *chosen):
        with closing(store.iter_bars(source, symbol, "trade", start_ms, end_ms)) as trades:
            # 約定価格は中値とみなす(近似)
            yield from _assumed_rows(trades, 0.0, assumed_spread)
        return
    paired = _has_bars(store, source, symbol, "ask", *chosen)
    with closing(store.iter_bars(source, symbol, "bid", start_ms, end_ms)) as bids:
        if not paired:
            # 中値は、買値に仮定の半分を足す
            yield from _assumed_rows(bids, 0.5, assumed_spread)
            return
        with closing(store.iter_bars(source, symbol, "ask", start_ms, end_ms)) as asks:
            yield from _paired_rows(bids, asks)


# {
#   "責務": {"_paired_rows": "同じ時刻の買値と売値の足から、中値の足を作る"},
#   "処理": ["買値の時刻まで売値を進め、同じ時刻の組だけを中値にする"],
#   "引数": {"bids": "古い順の買値の足", "asks": "古い順の売値の足"},
#   "戻り値": {"rows": "(開始時刻, 始値, 高値, 安値, 終値, スプレッド)の反復子"}
# }
def _paired_rows(
    bids: Iterable[Bar], asks: Iterable[Bar]
) -> Iterator[tuple[int, float, float, float, float, float]]:
    asks = iter(asks)
    ask = next(asks, None)
    for bid in bids:
        # 売値を買値と同じ時刻まで進める
        while ask is not None and ask.start_ms < bid.start_ms:
            ask = next(asks, None)
        if ask is None:
            return
        if ask.start_ms == bid.start_ms:
            # Decimalのまま足し引きして、小数の誤差を重ねない
            yield (
                bid.start_ms,
                float(bid.open + ask.open) / 2,
                float(bid.high + ask.high) / 2,
                float(bid.low + ask.low) / 2,
                float(bid.close + ask.close) / 2,
                float(abs(ask.close - bid.close)),
            )


# {
#   "責務": {"_has_both_sides": "期間内に買値と売値の足の両方があるか調べる"},
#   "処理": ["買値と売値のそれぞれに足があるか調べる"],
#   "引数": {
#     "store": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "start_ms": "開始(含む)", "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"found": "両方あればTrue"}
# }
def _has_both_sides(store: Store, source: str, symbol: str, start_ms: int, end_ms: int) -> bool:
    return all(_has_bars(store, source, symbol, side, start_ms, end_ms) for side in ("bid", "ask"))


# {
#   "責務": {"_has_bars": "期間内に指定の価格の種類の足があるか調べる"},
#   "処理": ["最初の1本を読んで、読み出しを閉じる"],
#   "引数": {
#     "store": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "price_type": "trade、bid、askのどれか", "start_ms": "開始(含む)", "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"found": "あればTrue"}
# }
def _has_bars(
    store: Store, source: str, symbol: str, price_type: str, start_ms: int, end_ms: int
) -> bool:
    with closing(store.iter_bars(source, symbol, price_type, start_ms, end_ms)) as bars:
        return next(bars, None) is not None


# {
#   "責務": {"_assumed_rows": "片側の足に仮定のスプレッドを付けて、中値の足を作る"},
#   "処理": ["足の時刻の仮定のスプレッドを求める", "価格に中値までの差を足す"],
#   "引数": {
#     "bars": "買値か約定の足", "shift_ratio": "中値までの差のスプレッドに対する割合",
#     "assumed_spread": "仮定のスプレッドを返す関数かNone"
#   },
#   "戻り値": {"rows": "(開始時刻, 始値, 高値, 安値, 終値, スプレッド)の反復子"},
#   "エラー": {"ValueError": "足があるのに仮定のスプレッドがない"}
# }
def _assumed_rows(
    bars: Iterable[Bar],
    shift_ratio: float,
    assumed_spread: Callable[[int], float] | None,
) -> Iterator[tuple[int, float, float, float, float, float]]:
    for bar in bars:
        if assumed_spread is None:
            raise ValueError(f"仮定のスプレッドが必要です: {bar.source} {bar.symbol}")
        spread = assumed_spread(bar.start_ms)
        shift = spread * shift_ratio
        yield (
            bar.start_ms,
            float(bar.open) + shift,
            float(bar.high) + shift,
            float(bar.low) + shift,
            float(bar.close) + shift,
            spread,
        )


# {
#   "責務": {"contiguous": "指定の位置で終わる区間に、分の欠けがないか調べる"},
#   "処理": ["区間が系列内に収まるか調べる", "先頭と末尾の時刻の差を調べる"],
#   "引数": {"series": "1分足", "end_index": "区間の最後の位置", "minutes": "区間の分の数(1以上)"},
#   "戻り値": {"ok": "区間の分がすべてそろえばTrue"}
# }
def contiguous(series: Series, end_index: int, minutes: int) -> bool:
    first = end_index - minutes + 1
    if first < 0 or not 0 <= end_index < len(series.ts_ms):
        return False
    # 時刻は昇順で重複がないので、両端の差だけで欠けがないと分かる
    return int(series.ts_ms[end_index] - series.ts_ms[first]) == (minutes - 1) * MINUTE_MS


# {
#   "責務": {"resample": "1分足を、全部の分がそろう区間だけの長い足にまとめる"},
#   "処理": [
#     "UTCの起点からの時刻の境目で区切る",
#     "分の数がそろう区間を選ぶ",
#     "始値、高値、安値、終値、終わりのスプレッドを作る"
#   ],
#   "引数": {"series": "1分足", "minutes": "まとめる分の数"},
#   "戻り値": {"series": "まとめた足。ts_msは区間の開始時刻"},
#   "補足": ["足の値が分かるのは、区間の開始からminutes分後です"]
# }
def resample(series: Series, minutes: int) -> Series:
    width = minutes * MINUTE_MS
    buckets, first, counts = np.unique(series.ts_ms // width, return_index=True, return_counts=True)
    full = counts == minutes
    starts = first[full]
    ends = starts + minutes - 1
    # reduceatは全区間の先頭で区切って計算し、そろう区間だけを残す
    return Series(
        buckets[full] * width,
        series.open[starts],
        np.maximum.reduceat(series.high, first)[full],
        np.minimum.reduceat(series.low, first)[full],
        series.close[ends],
        series.spread[ends],
    )


# {
#   "責務": {"spread_profile": "記録した気配から、日本時間の時ごとの仮定スプレッドを作る"},
#   "処理": ["気配から時ごとの表を作る", "表を、時刻から値を返す関数にする"],
#   "引数": {"store": "価格の保存先", "source": "気配の取得元", "symbol": "銘柄"},
#   "戻り値": {"spread_at": "UTCのエポックミリ秒から、その時の90%の値を返す関数"},
#   "エラー": {"ValueError": "気配の記録がない。返す関数は、記録がない時を指定すると失敗する"}
# }
def spread_profile(store: Store, source: str, symbol: str) -> Callable[[int], float]:
    return spread_from_table(spread_table(store, source, symbol), f"{source} {symbol}")


# {
#   "責務": {"spread_table": "記録した気配から、日本時間の時ごとの仮定スプレッドの表を作る"},
#   "処理": ["全期間の気配の表を作る", "記録がなければ失敗にする"],
#   "引数": {
#     "store": "価格の保存先", "source": "気配の取得元", "symbol": "銘柄",
#     "percentile": "時ごとに取る値の百分位(既定90)"
#   },
#   "戻り値": {"table": "日本時間の時(0から23)と百分位の値の対応。記録がある時だけ"},
#   "エラー": {"ValueError": "気配の記録がない"}
# }
def spread_table(store: Store, source: str, symbol: str, percentile: int = 90) -> dict[int, float]:
    table = _quote_table(store, source, symbol, _ALL_END_MS, percentile)
    if not table:
        raise ValueError(f"気配の記録がありません: {source} {symbol}")
    return table


# {
#   "責務": {"training_spread_table": "学習の仮定スプレッドの表を、なるべく境目より前の気配で作る"},
#   "処理": [
#     "境目より前の気配で表を作る",
#     "24時間分がそろわなければ、全部の気配で作り直す"
#   ],
#   "引数": {
#     "store": "価格の保存先", "source": "気配の取得元", "symbol": "銘柄",
#     "holdout_ms": "最終確認の境目", "percentile": "時ごとに取る値の百分位(既定90)"
#   },
#   "戻り値": [
#     "日本時間の時と百分位の値の対応",
#     "全部の気配で作り直した場合(最終確認の期間の気配を含み得る)はTrue"
#   ],
#   "エラー": {"ValueError": "気配の記録がない"},
#   "補足": ["記録を始めたばかりの取得元は、境目より前の気配がありません"]
# }
def training_spread_table(
    store: Store, source: str, symbol: str, holdout_ms: int, percentile: int = 90
) -> tuple[dict[int, float], bool]:
    table = _quote_table(store, source, symbol, holdout_ms, percentile)
    if len(table) == 24:
        return table, False
    return spread_table(store, source, symbol, percentile), True


# {
#   "責務": {"venue_spread_table": "境目より前の取引先の価格から、時ごとのスプレッドの表を作る"},
#   "処理": [
#     "境目より前の気配で表を作る",
#     "境目までに終わった買値と売値の足があれば、足の差の配列を時ごとに分ける",
#     "足がある時は、足の差の90%の値に置き換える"
#   ],
#   "引数": {
#     "store": "価格の保存先", "source": "取引先の取得元", "symbol": "取引先の銘柄",
#     "end_ms": "最終確認の境目", "percentile": "時ごとに取る値の百分位(既定90)"
#   },
#   "戻り値": {"table": "日本時間の時と百分位の値の対応。価格がない時は入らない"}
# }
def venue_spread_table(
    store: Store, source: str, symbol: str, end_ms: int, percentile: int = 90
) -> dict[int, float]:
    table = _quote_table(store, source, symbol, end_ms, percentile)
    # 境目をまたぐ足の終値は境目より後の値なので、境目までに終わる足だけを読む
    bar_end_ms = end_ms - MINUTE_MS + 1
    if _has_both_sides(store, source, symbol, 0, bar_end_ms):
        # 両方の足があるので、仮定のスプレッドは使わない
        bars = load_series(store, source, symbol, 0, bar_end_ms, prefer_quotes=True)
        hours = _jst_hour(bars.ts_ms)
        for hour in range(24):
            found = bars.spread[hours == hour]
            if len(found):
                table[hour] = _high_value(found, percentile)
    return table


# {
#   "責務": {"floor_spread": "足のスプレッドを、同じ日本時間の時の表の値以上にする"},
#   "処理": ["表を24時間の配列にする", "足ごとに、足のスプレッドと表の値の大きい方にする"],
#   "引数": {"series": "1分足", "table": "日本時間の時と値の対応。ない時は足の値のまま"},
#   "戻り値": {"series": "スプレッドだけを置き換えた足。価格は元の配列"}
# }
def floor_spread(series: Series, table: Mapping[int, float]) -> Series:
    by_hour = np.full(24, np.nan)
    for hour, value in table.items():
        by_hour[hour] = value
    # fmaxは、表の値がないnanの時に足の値を残す
    return replace(series, spread=np.fmax(series.spread, by_hour[_jst_hour(series.ts_ms)]))


# {
#   "責務": {"with_assumed_spread": "足のスプレッドを、同じ日本時間の時の仮定の値に置き換える"},
#   "処理": ["表を24時間の配列にする", "足の時の値にする。値がない時があれば失敗にする"],
#   "引数": {
#     "series": "1分足", "table": "日本時間の時と値の対応。時はJSONから読んだ文字列でもよい",
#     "label": "エラーに表示する取得元と銘柄"
#   },
#   "戻り値": {"series": "スプレッドだけを置き換えた足。価格は元の配列"},
#   "エラー": {"ValueError": "表がないか、足の時の値がない"},
#   "補足": ["spread_from_tableを仮定のスプレッドにして読む、学習の読み方と同じ値です"]
# }
def with_assumed_spread(
    series: Series, table: Mapping[int | str, float] | None, label: str
) -> Series:
    if table is None:
        raise ValueError(f"仮定のスプレッドの表が版にありません: {label}")
    by_hour = np.full(24, np.nan)
    for hour, value in table.items():
        by_hour[int(hour)] = float(value)
    hours = _jst_hour(series.ts_ms)
    spread = by_hour[hours]
    if np.isnan(spread).any():
        missing = int(hours[np.isnan(spread)][0])
        raise ValueError(f"{missing}時(日本時間)の仮定のスプレッドの値がありません: {label}")
    return replace(series, spread=spread)


# {
#   "責務": {"_quote_table": "指定の時刻より前の気配から、時ごとの表を作る"},
#   "処理": ["気配の差を時ごとに集める", "時ごとの90%の値を求める"],
#   "引数": {
#     "store": "価格の保存先", "source": "気配の取得元", "symbol": "銘柄",
#     "end_ms": "終了(含まない)", "percentile": "時ごとに取る値の百分位"
#   },
#   "戻り値": {"table": "日本時間の時と百分位の値の対応。気配がある時だけ"}
# }
def _quote_table(
    store: Store, source: str, symbol: str, end_ms: int, percentile: int = 90
) -> dict[int, float]:
    by_hour = [array("d") for _ in range(24)]
    for quote in store.iter_quotes(source, symbol, 0, end_ms):
        by_hour[_jst_hour(quote.ts_ms)].append(float(quote.ask - quote.bid))
    return {
        hour: _high_value(np.frombuffer(values, dtype=np.float64), percentile)
        for hour, values in enumerate(by_hour)
        if values
    }


# {
#   "責務": {"_high_value": "値の百分位の値を、順位による方法で返す"},
#   "処理": ["切り上げた順位の値を取り出す"],
#   "引数": {"values": "1件以上の値の配列。変えない", "percentile": "百分位(1から100。既定90)"},
#   "戻り値": {"value": "百分位の値"},
#   "補足": ["既定の90は費用を厳しく見る値です。50にすると中央値です"]
# }
def _high_value(values: np.ndarray, percentile: int = 90) -> float:
    # statsと同じく、切り上げた順位の値を使う
    rank = max(1, (percentile * len(values) + 99) // 100)
    return float(np.partition(values, rank - 1)[rank - 1])


# {
#   "責務": {"spread_from_table": "時ごとの表を、時刻から仮定スプレッドを返す関数にする"},
#   "処理": ["表の時を整数にして写す", "時刻から値を返す関数を作る"],
#   "引数": {
#     "table": "日本時間の時と値の対応。時はJSONから読んだ文字列でもよい",
#     "label": "エラーに表示する取得元と銘柄"
#   },
#   "戻り値": {"spread_at": "UTCのエポックミリ秒から、その時の値を返す関数"},
#   "エラー": {"ValueError": "返す関数は、表にない時を指定すると失敗する"}
# }
def spread_from_table(table: Mapping[int | str, float], label: str) -> Callable[[int], float]:
    by_hour = {int(hour): float(value) for hour, value in table.items()}

    # {
    #   "責務": {"spread_at": "指定の時刻の日本時間の時に対応する仮定スプレッドを返す"},
    #   "処理": ["日本時間の時を求める", "表から値を返す"],
    #   "引数": {"ts_ms": "UTCのエポックミリ秒"},
    #   "戻り値": {"spread": "仮定のスプレッド"},
    #   "エラー": {"ValueError": "その時の気配の記録がない"}
    # }
    def spread_at(ts_ms: int) -> float:
        hour = _jst_hour(ts_ms)
        if hour not in by_hour:
            raise ValueError(f"{hour}時(日本時間)の気配の記録がありません: {label}")
        return by_hour[hour]

    return spread_at


# {
#   "責務": {"_jst_hour": "時刻の日本時間の時を返す"},
#   "処理": ["時の単位にして時差を足し、24で割った余りを返す"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒。整数かnumpyの整数の配列"},
#   "戻り値": {"hour": "0から23の時。配列には同じ長さの配列"}
# }
def _jst_hour(ts_ms: int) -> int:
    return (ts_ms // _HOUR_MS + _JST_HOURS) % 24


# {
#   "責務": {"fill_flat_minutes": "取引のない短い分を、直前の終値の平らな足で埋める"},
#   "処理": [
#     "隣り合う足の時刻の差から、抜けた分の数を数える",
#     "抜けが指定の分以下の区間だけ、直前の終値を4つの価格にした足を差し込む",
#     "スプレッドは直前の足の値にする"
#   ],
#   "引数": {"series": "1分足", "max_gap_min": "埋める抜けの最大の分。これより長い抜けは埋めない"},
#   "戻り値": {"series": "埋めた足。抜けがなければ同じ足"},
#   "補足": [
#     "取引のない分に足がない取得元(暗号資産の約定の足)のための処理です",
#     "差し込む足は、直前の足までの情報だけで作るので、将来を使いません",
#     "長い抜け(メンテナンスなど)は埋めず、特徴の条件で除かれます"
#   ]
# }
def fill_flat_minutes(series: Series, max_gap_min: int) -> Series:
    ts = series.ts_ms
    if len(ts) < 2:
        return series
    missing = np.diff(ts) // MINUTE_MS - 1
    fill = np.where((missing > 0) & (missing <= max_gap_min), missing, 0)
    if not fill.any():
        return series
    counts = np.ones(len(ts), dtype=np.int64)
    counts[:-1] += fill
    source = np.repeat(np.arange(len(ts)), counts)
    # 各足の後に差し込む足の通し番号。0は元の足
    offset = np.arange(len(source)) - np.repeat(np.cumsum(counts) - counts, counts)
    flat = offset > 0
    close = series.close[source]
    return Series(
        ts[source] + offset * MINUTE_MS,
        np.where(flat, close, series.open[source]),
        np.where(flat, close, series.high[source]),
        np.where(flat, close, series.low[source]),
        close,
        series.spread[source],
    )


# {
#   "責務": {"load_equity_series": "株式とETFの約定の足を、割合のスプレッドを付けて読み込む"},
#   "処理": ["気配の記録がないので、スプレッド0で読む", "スプレッドを、終値に割合を掛けた値にする"],
#   "引数": {
#     "store": "保存先", "source": "取得元(yahoo)", "symbol": "銘柄",
#     "start_ms": "開始(含む)", "end_ms": "終了(含まない)",
#     "spread_rate": "スプレッドの、価格に対する割合(設定のassumed_spread_rates)"
#   },
#   "戻り値": {"series": "中値の足。足がなければ長さ0"},
#   "補足": ["買値と売値の記録がない取得元の仮定のスプレッドです。株価が変わっても割合で追えます"]
# }
def load_equity_series(
    store: Store, source: str, symbol: str, start_ms: int, end_ms: int, spread_rate: float
) -> Series:
    series = load_series(store, source, symbol, start_ms, end_ms, lambda ts_ms: 0.0)
    return replace(series, spread=series.close * spread_rate)
