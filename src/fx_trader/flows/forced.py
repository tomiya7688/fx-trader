"""強制フロー（フィックス、NYカット、付与、週明けの窓）の決まりを、約定できる価格で取引にします。

設計: docs/features/yen-equation-levers.md の道筋3。決まりは config/forced_flows.toml に固定します。
"""

import datetime as dt
from dataclasses import dataclass

import numpy as np

from fx_trader.flows.calendar import business_days, local_ms, month_end_days
from fx_trader.flows.prices import Quotes, lookup

_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"Spec": "強制フローの1本の決まり"},
#   "フィールド": {
#     "name": "名前", "tz": "時刻の地域", "entry": "入りの現地時刻", "exit": "出の現地時刻",
#     "side": "1=外貨買い、-1=外貨売り、0=直前の動き(または窓)の逆",
#     "signal_from": "直前の動きの始まりの時刻。無ければNone",
#     "signal_to": "直前の動きの終わりの時刻。無ければNone",
#     "ref": "窓の基準(例 friday_NY_16:55)。無ければNone",
#     "min_gap_bp": "窓で建てる最小の大きさ(bp)"
#   }
# }
@dataclass(frozen=True)
class Spec:
    name: str
    tz: str
    entry: str
    exit: str
    side: int
    signal_from: str | None = None
    signal_to: str | None = None
    ref: str | None = None
    min_gap_bp: float = 0.0


# {
#   "責務": {"Fills": "1組の取引の列と、損益の分解(bp)"},
#   "フィールド": {
#     "day": "現地の日付の番号(1970-01-01からの日数)", "side": "向き", "mid_in": "入りの中値",
#     "gross": "中値の粗利", "spread": "価格差の費用", "fee": "手数料(往復)", "slip": "滑り(往復)",
#     "net": "差し引き"
#   }
# }
@dataclass(frozen=True)
class Fills:
    day: np.ndarray
    side: np.ndarray
    mid_in: np.ndarray
    gross: np.ndarray
    spread: np.ndarray
    fee: np.ndarray
    slip: np.ndarray
    net: np.ndarray


# {
#   "責務": {"day_set": "決まりの日の種類を、日付の列にする"},
#   "処理": ["営業日(英国・NY)、月末、曜日を、休日の表から作る"],
#   "引数": {
#     "kind": "business_GB、month_end_GB、business_NY、wednesday_NY、mon_tue_thu_NY、monday_JP",
#     "start": "開始日(含む)",
#     "end": "終了日(含まない)"
#   },
#   "戻り値": {"days": "昇順の日付の列"},
#   "エラー": {"ValueError": "知らない種類"},
#   "補足": [
#     "曜日の種類は、FXの開いている平日をそのまま使い、",
#     "休日で除きません(付与と週明けは休日でも起きるため)"
#   ]
# }
def day_set(kind: str, start: dt.date, end: dt.date) -> list[dt.date]:
    last = end - dt.timedelta(days=1)
    every = [start + dt.timedelta(days=i) for i in range((end - start).days)]
    if kind == "business_GB":
        return business_days(start, last, "GB")
    if kind == "month_end_GB":
        return sorted(month_end_days(start, last, "GB"))
    if kind == "business_NY":
        return business_days(start, last, "XNYS")
    if kind == "wednesday_NY":
        return [d for d in every if d.weekday() == 2]
    if kind == "mon_tue_thu_NY":
        return [d for d in every if d.weekday() in (0, 1, 3)]
    if kind == "monday_JP":
        return [d for d in every if d.weekday() == 0]
    raise ValueError(f"知らない日の種類です: {kind}")


# {
#   "責務": {"_mid_at": "日ごとの現地時刻の中値を返す"},
#   "引数": {"quotes": "Quotes", "days": "日付", "clock": "HH:MM", "tz": "地域"},
#   "戻り値": {"mid": "中値の列。その分の足が無ければNaN"}
# }
def _mid_at(quotes: Quotes, days: list[dt.date], clock: str, tz: str) -> np.ndarray:
    bid, ask = lookup(quotes, local_ms(days, clock, tz))
    return (bid + ask) / 2

    # {
    #   "責務": {"_direction": "決まりの向きを、日ごとに決める(建てる時刻までに分かる値だけ)"},
    #   "処理": [
    #     "固定の向きなら、その値",
    #     "直前の動きの逆: signal_from から signal_to の中値の動きの符号の逆",
    #     "窓の逆: 直近の金曜(NY)の中値から入りの分の中値までの動きが min_gap_bp 以上なら、その逆",
    "直近の金曜は各日より前で、月曜は3日前、火曜は4日前、木曜は6日前"


#   ],
#   "引数": {"quotes": "Quotes", "spec": "Spec", "days": "日付"},
#   "戻り値": {"side": "向きの列。建てない日は0"},
#   "補足": ["窓の大きさは入りの分の始値で測り、同じ始値で建てます。入りの後の値は使いません"]
# }
def _direction(quotes: Quotes, spec: Spec, days: list[dt.date]) -> np.ndarray:
    if spec.side != 0:
        return np.full(len(days), spec.side, dtype=np.int64)
    if spec.signal_from and spec.signal_to:
        move = _mid_at(quotes, days, spec.signal_to, spec.tz) / _mid_at(
            quotes, days, spec.signal_from, spec.tz
        )
        move = (move - 1) * 1e4
    elif spec.ref:
        _, ref_tz, ref_clock = spec.ref.split("_")
        zone = {"NY": "America/New_York"}[ref_tz]
        # 基準は、各日より前の直近の金曜(月曜は3日前、火曜は4日前、木曜は6日前)
        fridays = [d - dt.timedelta(days=(d.weekday() - 4) % 7 or 7) for d in days]
        move = (
            _mid_at(quotes, days, spec.entry, spec.tz) / _mid_at(quotes, fridays, ref_clock, zone)
            - 1
        ) * 1e4
        move = np.where(np.abs(move) >= spec.min_gap_bp, move, 0.0)
    else:
        raise ValueError(f"向きの決め方がありません: {spec.name}")
    side = -np.sign(np.nan_to_num(move, nan=0.0))
    return side.astype(np.int64)


# {
#   "責務": {"fills": "決まりを1組の価格に当て、取引と損益の分解を返す"},
#   "処理": [
#     "日ごとに向きを決める(0の日は建てない)",
#     "入りと出の分の始値の買値と売値で約定させる(買いは売値で建てて買値で閉じる)",
#     "粗利(中値)、価格差、手数料、滑りに分けて差し引きを出す"
#   ],
#   "引数": {
#     "quotes": "Quotes",
#     "spec": "Spec",
#     "days": "日付",
#     "fee_bp": "片道の手数料(bp)",
#     "slip_bp": "片道の滑り(bp)",
#     "shift_min": "全部の時刻をずらす分(対照用、既定0)"
#   },
#   "戻り値": {"fills": "Fills"},
#   "補足": [
#     "出の時刻が入りより前になる決まりは、出を翌日に置きません(この研究の決まりは同じ日の中)"
#   ]
# }
def fills(
    quotes: Quotes,
    spec: Spec,
    days: list[dt.date],
    fee_bp: float,
    slip_bp: float,
    shift_min: int = 0,
) -> Fills:
    if shift_min:
        spec = _shifted(spec, shift_min)
    side = _direction(quotes, spec, days)
    bid_in, ask_in = lookup(quotes, local_ms(days, spec.entry, spec.tz))
    bid_out, ask_out = lookup(quotes, local_ms(days, spec.exit, spec.tz))
    mid_in, mid_out = (bid_in + ask_in) / 2, (bid_out + ask_out) / 2
    long = side > 0
    gross = np.where(long, mid_out / mid_in - 1, mid_in / mid_out - 1) * 1e4
    done = np.where(long, bid_out / ask_in - 1, bid_in / ask_out - 1) * 1e4
    ok = (side != 0) & np.isfinite(done)
    number = np.array([(d - _EPOCH).days for d in days], dtype=np.int64)
    n = int(ok.sum())
    fee, slip = np.full(n, 2 * fee_bp), np.full(n, 2 * slip_bp)
    return Fills(
        number[ok],
        side[ok],
        mid_in[ok],
        gross[ok],
        (gross - done)[ok],
        fee,
        slip,
        done[ok] - fee - slip,
    )


# {
#   "責務": {"_shifted": "決まりの全部の時刻を同じ分だけずらした対照を作る"},
#   "引数": {"spec": "Spec", "minutes": "ずらす分"},
#   "戻り値": {"spec": "ずらしたSpec"}
# }
def _shifted(spec: Spec, minutes: int) -> Spec:
    # {"責務": {"move": "HH:MMをずらす(日をまたぐ所は24時間で回す)"}}
    def move(clock: str | None) -> str | None:
        if clock is None:
            return None
        h, m = map(int, clock.split(":"))
        total = (h * 60 + m + minutes) % 1440
        return f"{total // 60:02d}:{total % 60:02d}"

    ref = spec.ref
    if ref:
        head, zone, clock = ref.split("_")
        ref = f"{head}_{zone}_{move(clock)}"
    return Spec(
        spec.name,
        spec.tz,
        move(spec.entry),
        move(spec.exit),
        spec.side,
        move(spec.signal_from),
        move(spec.signal_to),
        ref,
        spec.min_gap_bp,
    )


# {
#   "責務": {
#     "yen_per_trade": [
#       "元手と倍率から、1組あたりの建玉の数量を最小単位で切り捨て、取引ごとの円を出す"
#     ]
#   },
#   "処理": [
#     "建玉の上限(元手×倍率)を組の数で等分し、入りの中値で数量にして100通貨で切り捨てる",
#     "円 = 差し引きbp × 数量 × 入りの中値"
#   ],
#   "引数": {
#     "fills": "Fills",
#     "capital_jpy": "元手",
#     "multiple": "倍率",
#     "n_pairs": "組の数",
#     "min_units": "最小の注文"
#   },
#   "戻り値": {"yen": "取引ごとの円。最小単位に届かない取引は0"}
# }
def yen_per_trade(
    fills: Fills, capital_jpy: float, multiple: float, n_pairs: int, min_units: int
) -> np.ndarray:
    each = capital_jpy * multiple / n_pairs
    units = np.floor(each / fills.mid_in / min_units) * min_units
    return fills.net * 1e-4 * units * fills.mid_in
