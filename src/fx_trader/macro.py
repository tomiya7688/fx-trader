# {
#   "責務": {"macro": "外部市場の日足の系列の設定と、日足の確定の時刻を扱う"},
#   "補足": [
#     "系列は、Yahoo Financeの日足(取得元yahoo_1d)のシンボルごとに、名前と時刻の規則を持ちます",
#     "時刻の変換は、市場の時間(market_hours)と同じ計算で、タイムゾーンのデータに頼りません"
#   ]
# }
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fx_trader.market_hours import Exchange, load_numpy
from fx_trader.storage import Store

if TYPE_CHECKING:
    import numpy as np

# 作れる特徴の名前。列はこの順に作る
MACRO_FEATURES = ("1d", "5d", "d1", "z20")
# 時刻の基準の名前から、標準時のUTCとの差(分)と、米国の夏時間を使うか
_ZONES = {"us": (-300, True), "jp": (540, False)}
_NAME = re.compile(r"[a-z][a-z0-9]*")
_CLOSE_TIME = re.compile(r"(\d{2}):(\d{2})")
_FIELDS = ("name", "zone", "close_time", "lag_days", "features")
# 取引日から確定までの日数の上限
_MAX_LAG_DAYS = 7


# {
#   "責務": {"MacroSpec": "外部市場の日足の系列1つの、名前と終値が確定する時刻の規則を表す"},
#   "フィールド": {
#     "symbol": "Yahoo Financeのシンボル", "name": "特徴の名前に使う短い名前(小文字と数字)",
#     "zone": "時刻の基準(us=米国東部の夏時間あり、jp=日本時間)",
#     "close_time": "終値が確定する現地の時刻(HH:MM)",
#     "lag_days": "取引日から確定の日までの日数。先物は1(翌日の始め)",
#     "features": "作る特徴。MACRO_FEATURESの順"
#   }
# }
@dataclass(frozen=True)
class MacroSpec:
    symbol: str
    name: str
    zone: str
    close_time: str
    lag_days: int
    features: tuple[str, ...]


# {
#   "責務": {"parse_macro": "設定の外部市場の表を検査して、系列の一覧にする"},
#   "処理": [
#     "シンボルごとの項目の過不足を調べる", "時刻の基準、確定の時刻、日数、特徴、名前を検査する",
#     "特徴はMACRO_FEATURESの順に並べる", "名前の重複を調べる"
#   ],
#   "引数": {"value": "シンボルから項目の表への表"},
#   "戻り値": {"specs": "シンボルから系列への表(設定の順)"},
#   "エラー": {"ValueError": "表の形、項目の過不足、値の誤り、名前の重複"}
# }
def parse_macro(value: object) -> dict[str, MacroSpec]:
    if not isinstance(value, dict):
        raise ValueError("macro はシンボルごとの表にします")
    specs = {}
    for symbol, table in value.items():
        if not isinstance(table, dict) or set(table) != set(_FIELDS):
            raise ValueError(f"macro.{symbol} は {', '.join(_FIELDS)} の表にします")
        specs[symbol] = _checked(MacroSpec(symbol, **table))
    names = [spec.name for spec in specs.values()]
    if len(set(names)) != len(names):
        raise ValueError("macro の name に重複があります")
    return specs


# {
#   "責務": {"_checked": "系列1つの値を検査して、特徴を決まった順にそろえる"},
#   "処理": ["各項目の型と範囲を調べる", "特徴を重複なく、MACRO_FEATURESの順にする"],
#   "引数": {"spec": "検査前の系列"},
#   "戻り値": {"spec": "検査済みの系列"},
#   "エラー": {"ValueError": "値の誤り"}
# }
def _checked(spec: MacroSpec) -> MacroSpec:
    label = f"macro.{spec.symbol}"
    if not isinstance(spec.symbol, str) or not spec.symbol:
        raise ValueError("macro のシンボルは空でない文字列にします")
    if not isinstance(spec.name, str) or not _NAME.fullmatch(spec.name):
        raise ValueError(f"{label}.name は小文字で始まる小文字と数字にします")
    if spec.zone not in _ZONES:
        raise ValueError(f"{label}.zone は {', '.join(_ZONES)} のどれかにします")
    match = _CLOSE_TIME.fullmatch(spec.close_time) if isinstance(spec.close_time, str) else None
    if match is None or int(match[1]) > 23 or int(match[2]) > 59:
        raise ValueError(f"{label}.close_time は HH:MM にします")
    if type(spec.lag_days) is not int or not 0 <= spec.lag_days <= _MAX_LAG_DAYS:
        raise ValueError(f"{label}.lag_days は0から{_MAX_LAG_DAYS}の整数にします")
    features = spec.features
    if not isinstance(features, list | tuple) or not features:
        raise ValueError(f"{label}.features は空でない一覧にします")
    if len(set(features)) != len(features) or not set(features) <= set(MACRO_FEATURES):
        raise ValueError(f"{label}.features は {', '.join(MACRO_FEATURES)} から重複なく選びます")
    ordered = tuple(name for name in MACRO_FEATURES if name in features)
    return MacroSpec(spec.symbol, spec.name, spec.zone, spec.close_time, spec.lag_days, ordered)


# {
#   "責務": {"spec_to_dict": "系列を、版の情報に保存できる表にする"},
#   "処理": ["項目を表にし、特徴は一覧にする"],
#   "引数": {"spec": "系列"},
#   "戻り値": {"data": "JSONにできる表"}
# }
def spec_to_dict(spec: MacroSpec) -> dict:
    return {
        "symbol": spec.symbol,
        "name": spec.name,
        "zone": spec.zone,
        "close_time": spec.close_time,
        "lag_days": spec.lag_days,
        "features": list(spec.features),
    }


# {
#   "責務": {"spec_from_dict": "版の情報に保存した表から、系列を作る"},
#   "処理": ["項目の過不足を調べる", "値を検査する"],
#   "引数": {"data": "spec_to_dictの表"},
#   "戻り値": {"spec": "検査済みの系列"},
#   "エラー": {"ValueError": "表の形か値の誤り"}
# }
def spec_from_dict(data: object) -> MacroSpec:
    if not isinstance(data, dict) or set(data) != {"symbol", *_FIELDS}:
        raise ValueError("macro の系列の項目が合いません")
    return _checked(MacroSpec(**{**data, "features": tuple(data["features"])}))


# {
#   "責務": {"market_of": "系列の時刻の規則を、取引所の時刻の計算として返す"},
#   "処理": ["時刻の基準から標準時の差と夏時間を決める", "閉じる時刻を確定の時刻にする"],
#   "引数": {"spec": "系列"},
#   "戻り値": {"market": "現地の日付とUTCの変換に使う取引所"}
# }
def market_of(spec: MacroSpec) -> Exchange:
    offset, dst = _ZONES[spec.zone]
    hours, minutes = spec.close_time.split(":")
    return Exchange(spec.zone, 0, int(hours) * 60 + int(minutes), offset, us_dst=dst)


# {
#   "責務": {"confirm_ms": "日足の足の開始から、終値が確定する時刻を求める"},
#   "処理": [
#     "足の開始の、市場の現地の日付を求める",
#     "その日にlag_daysを足した日の、確定の時刻をUTCにする"
#   ],
#   "引数": {"spec": "系列", "start_ms": "日足の開始のUTCエポックミリ秒(int64の配列)"},
#   "戻り値": {"confirmed_ms": "確定の時刻のUTCエポックミリ秒(int64の配列)"},
#   "補足": [
#     "足の開始は市場が開く時刻なので、現地の日付が取引日です",
#     "価格の記録の常駐がnumpyを読み込まないように、numpyはこの関数の中で読み込みます"
#   ]
# }
def confirm_ms(spec: MacroSpec, start_ms: np.ndarray) -> np.ndarray:
    np = load_numpy()
    market = market_of(spec)
    days = market.local_day(np.asarray(start_ms, dtype=np.int64)) + spec.lag_days
    return np.asarray(market.close_ms_of_day(days), dtype=np.int64)


# {
#   "責務": {"macro_store": "外部市場の日足の保存先を、あれば開く"},
#   "処理": ["ファイルがなければ作らずにNoneを渡す", "あれば開いて、抜けたら閉じる"],
#   "引数": {"path": "補助の保存先のファイル"},
#   "戻り値": {"store": "保存先。ファイルがなければNone"},
#   "補足": ["使わない実行で空のファイルを作らないために、あるときだけ開きます"]
# }
@contextmanager
def macro_store(path: Path) -> Iterator[Store | None]:
    if not Path(path).exists():
        yield None
        return
    with Store(Path(path)) as store:
        yield store
