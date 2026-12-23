# {
#   "責務": {"macro": "外部市場の日足を読み込み、予測の時刻ごとの特徴の列にする"},
#   "補足": [
#     "予測の時刻より後に確定する日足は、1本も使いません",
#     "日足は取引日ごとに1本で、確定の時刻の昇順です。変化とzスコアは、その日足までだけで求めます",
#     "学習、予測、最終確認、合算は、どれも同じload_macroで読み、同じ列を作ります"
#   ]
# }
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from fx_trader.macro import MacroSpec, confirm_ms, market_of
from fx_trader.sources.yahoo import source_for
from fx_trader.storage import Store

_DAY_MS = 86_400_000
# 最新の確定がこれより古い時刻の行は、古い値で予測しないように作らない。連休の長さに余裕を持たせる
MAX_STALE_MS = 10 * _DAY_MS
# 履歴の足りない行を避けるために、必要な期間より前から読み込む期間。20取引日と連休に余裕を持たせる
LEAD_MS = 90 * _DAY_MS
# zスコアの標準偏差が、この割合以下なら0として扱う。丸め誤差の割り算を避ける
_NEGLIGIBLE_STD = 1e-12
_Z_WINDOW = 20
_EPOCH = date(1970, 1, 1)
_PRICE_TYPE = "trade"


# {
#   "責務": {"DailySeries": "外部市場の日足1系列を、取引日ごとの終値と確定の時刻で表す"},
#   "フィールド": {
#     "spec": "系列の設定", "day": "取引日の番号(1970-01-01からの日数、int64、昇順、重複なし)",
#     "confirmed_ms": "終値が確定する時刻のUTCエポックミリ秒(int64、昇順)",
#     "close": "終値(float64)"
#   }
# }
@dataclass(frozen=True, eq=False)
class DailySeries:
    spec: MacroSpec
    day: np.ndarray
    confirmed_ms: np.ndarray
    close: np.ndarray


# {
#   "責務": {"make_daily": "日足の足の開始と終値から、日足の系列を作る"},
#   "処理": [
#     "足の開始から、現地の取引日の番号と確定の時刻を求める",
#     "同じ取引日が複数あれば、最後の足だけを残す",
#     "有限でない終値の日は除く"
#   ],
#   "引数": {"spec": "系列の設定", "start_ms": "日足の開始(昇順)", "close": "終値"},
#   "戻り値": {"series": "日足の系列"}
# }
def make_daily(spec: MacroSpec, start_ms: np.ndarray, close: np.ndarray) -> DailySeries:
    start = np.asarray(start_ms, dtype=np.int64)
    value = np.asarray(close, dtype=np.float64)
    day = np.asarray(market_of(spec).local_day(start), dtype=np.int64)
    confirmed = confirm_ms(spec, start)
    keep = np.isfinite(value)
    if len(day):
        keep &= np.append(day[1:] != day[:-1], True)
    return DailySeries(spec, day[keep], confirmed[keep], value[keep])


# {
#   "責務": {"load_macro": "保存した日足から、外部市場の系列を読み込む"},
#   "処理": [
#     "系列ごとに、取得元yahoo_1dの日足を期間で読む",
#     "日足の系列にする。足が1本もない系列があれば失敗にする"
#   ],
#   "引数": {
#     "store": "日足の保存先", "specs": "系列の設定",
#     "start_ms": "読む足の開始の下限", "end_ms": "読む足の開始の上限(含まない)"
#   },
#   "戻り値": {"macro": "シンボルから日足の系列への表"},
#   "エラー": {"ValueError": "日足がない系列がある"},
#   "補足": [
#     "予測の時刻より後に確定する日足は、特徴を作る時に使いません。end_msは読む量を絞るだけです",
#     "start_msは、必要な期間のLEAD_MS前にします。20取引日の履歴が足りない行を避けるためです"
#   ]
# }
def load_macro(
    store: Store, specs: Iterable[MacroSpec], start_ms: int, end_ms: int
) -> dict[str, DailySeries]:
    source = source_for("1d")
    loaded = {}
    for spec in sorted(specs, key=lambda item: item.symbol):
        bars = store.bars(source, spec.symbol, _PRICE_TYPE, max(start_ms, 0), end_ms)
        if not bars:
            raise ValueError(
                f"外部市場の日足がありません: {spec.symbol}。"
                "backfill-yahoo --interval 1d で取り込みます"
            )
        starts = np.array([bar.start_ms for bar in bars], dtype=np.int64)
        closes = np.array([float(bar.close) for bar in bars], dtype=np.float64)
        loaded[spec.symbol] = make_daily(spec, starts, closes)
    return loaded


# {
#   "責務": {"macro_names": "系列の特徴の列の名前を、作る順に返す"},
#   "処理": ["macro_{名前}_{特徴}の形にする"],
#   "引数": {"spec": "系列の設定"},
#   "戻り値": {"names": "列の名前"}
# }
def macro_names(spec: MacroSpec) -> tuple[str, ...]:
    return tuple(f"macro_{spec.name}_{feature}" for feature in spec.features)


# {
#   "責務": {"macro_columns": "予測の時刻ごとに、確定済みの最新の日足から特徴の列を作る"},
#   "処理": [
#     "日足の列で、変化、差、zスコアを先に求める",
#     "各時刻で、確定の時刻が時刻以前の最新の日足を選ぶ",
#     "最新の確定がMAX_STALE_MSより古い時刻と、値が求められない時刻はnanにする"
#   ],
#   "引数": {"daily": "日足の系列", "ts_ms": "予測の時刻のUTCエポックミリ秒"},
#   "戻り値": {"columns": "系列の特徴の順の列。値が作れない行はnan"},
#   "補足": [
#     "確定の時刻ちょうどの予測の時刻は、その日足を使います。1ミリ秒前は前の日足です",
#     "日足の列の値は、その日足までの日足だけで決まります。後の日足は影響しません"
#   ]
# }
def macro_columns(daily: DailySeries, ts_ms: np.ndarray) -> Iterator[np.ndarray]:
    values = _daily_values(daily)
    last = np.searchsorted(daily.confirmed_ms, ts_ms, side="right") - 1
    found = last >= 0
    found[found] = ts_ms[found] - daily.confirmed_ms[last[found]] <= MAX_STALE_MS
    for feature in daily.spec.features:
        column = np.full(len(ts_ms), np.nan)
        column[found] = values[feature][last[found]]
        yield column


# {
#   "責務": {"macro_matrix": "予測の時刻ごとに、全系列の確定済みの特徴を1つの表にする"},
#   "処理": [
#     "シンボルの順に、系列ごとの列をmacro_columnsで作る",
#     "列を横に並べる。欠けはnanのまま残し、行の集合を変えない"
#   ],
#   "引数": {
#     "macro": "シンボルから日足の系列への表",
#     "ts_ms": "予測の時刻のUTCエポックミリ秒(int64の配列)"
#   },
#   "戻り値": {"matrix": "時刻×列の特徴(float64、欠けはnan)。系列がなければ時刻数×0"},
#   "補足": ["各列は、予測の時刻より後に確定する日足を使わない(macro_columnsと同じ規則)"]
# }
def macro_matrix(macro: Mapping[str, DailySeries], ts_ms: np.ndarray) -> np.ndarray:
    columns = [column for symbol in sorted(macro) for column in macro_columns(macro[symbol], ts_ms)]
    if not columns:
        return np.empty((len(ts_ms), 0), dtype=np.float64)
    return np.column_stack(columns)


# {
#   "責務": {"_daily_values": "日足ごとの特徴の値を求める"},
#   "処理": [
#     "終値の対数の差から、1日と5日の変化を求める",
#     "終値の差から、前の取引日との差を求める",
#     "直近20本の平均と標準偏差から、zスコアを求める"
#   ],
#   "引数": {"daily": "日足の系列"},
#   "戻り値": {"values": "特徴の名前から、日足ごとの値の配列(求められない日はnan)"},
#   "補足": ["終値が0以下の日は、対数の変化がnanになります。標準偏差は母集団の値です"]
# }
def _daily_values(daily: DailySeries) -> dict[str, np.ndarray]:
    close = daily.close
    count = len(close)
    values = {name: np.full(count, np.nan) for name in ("1d", "5d", "d1", "z20")}
    with np.errstate(invalid="ignore", divide="ignore"):
        logs = np.log(close)
        for name, gap in (("1d", 1), ("5d", 5)):
            values[name][gap:] = logs[gap:] - logs[:-gap]
    values["d1"][1:] = close[1:] - close[:-1]
    if count >= _Z_WINDOW:
        windows = np.lib.stride_tricks.sliding_window_view(close, _Z_WINDOW)
        mean, std = windows.mean(axis=1), windows.std(axis=1)
        scale = _NEGLIGIBLE_STD * np.maximum(np.abs(mean), 1.0)
        flat = std <= scale
        values["z20"][_Z_WINDOW - 1 :] = np.where(
            flat, 0.0, (close[_Z_WINDOW - 1 :] - mean) / np.where(flat, 1.0, std)
        )
    return values


# {
#   "責務": {"describe_macro": "読み込んだ系列の日数と期間を、記録できる形にする"},
#   "処理": ["シンボルの順に、本数と最初と最後の取引日を求める"],
#   "引数": {"macro": "シンボルから日足の系列への表"},
#   "戻り値": {"rows": "シンボル、本数、最初の取引日、最後の取引日(YYYY-MM-DD)の表の一覧"}
# }
def describe_macro(macro: Mapping[str, DailySeries]) -> list[dict]:
    rows = []
    for symbol in sorted(macro):
        day = macro[symbol].day
        first = (_EPOCH + timedelta(days=int(day[0]))).isoformat() if len(day) else None
        last = (_EPOCH + timedelta(days=int(day[-1]))).isoformat() if len(day) else None
        rows.append({"symbol": symbol, "rows": len(day), "first_day": first, "last_day": last})
    return rows
