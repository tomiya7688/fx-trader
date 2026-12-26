# ruff: noqa: E501
"""局面の部品(日の局面、直前の変動の段階、暦と季節、株の荒れの印)を、予想の入力の列にする。

設計は docs/features/prediction-scoreboard.md の版10。値は、予測の時刻までに分かることだけで決める。
"""

import numpy as np

from fx_trader.flows.carry_gates import below_mean, jump_top
from fx_trader.groups.seasonality import annual_phase, day_of, dst_flag, holiday_features
from fx_trader.predict.context import hourly_closes
from fx_trader.predict.macro import MAX_STALE_MS, DailySeries
from fx_trader.predict.regime_gate import build_regime
from fx_trader.predict.series import Series
from fx_trader.predict.session_vol_gate import build_vol_table

_HOUR_MS = 3_600_000
# 対象の通貨の国・地域の祝日の暦
_CALENDARS = ("jp", "us", "uk", "eu", "au")
# 直前の変動の段階は、判断の足がこの時間より古ければ欠けにする
_STALE_MS = 3 * _HOUR_MS

_HOLIDAY_NAMES = tuple(f"hol_{c}_{k}" for c in _CALENDARS for k in ("in", "to_next", "since"))
# 暦の列(祝日の窓・年の中の位置・夏時間)。版11はこの列を外す
_CALENDAR_NAMES = (*_HOLIDAY_NAMES, "doy_sin", "doy_cos", "dst_us", "dst_eu")

COLUMN_NAMES = (
    "day_level",
    "day_trend",
    "vol_tier",
    *_HOLIDAY_NAMES,
    "doy_sin",
    "doy_cos",
    "dst_us",
    "dst_eu",
    "vix_jump",
    "spx_below",
)
# 暦の列を外した後の列(版11)。COLUMN_NAMESの順のまま
NO_CALENDAR_NAMES = tuple(name for name in COLUMN_NAMES if name not in _CALENDAR_NAMES)


# {
#   "責務": {"without_calendar": "局面の部品の表から暦の列を外し、版11の5列だけを残す"},
#   "処理": ["NO_CALENDAR_NAMESの列番号を、COLUMN_NAMESの順で取る", "その列番号で列を選ぶ"],
#   "引数": {"matrix": "時刻×COLUMN_NAMESの順の局面の部品の表"},
#   "戻り値": {"matrix": "時刻×NO_CALENDAR_NAMESの順の表(暦の列を除く)"}
# }
def without_calendar(matrix: np.ndarray) -> np.ndarray:
    index = [COLUMN_NAMES.index(name) for name in NO_CALENDAR_NAMES]
    return matrix[:, index]


# {
#   "責務": {"_day_and_tier": "前の日までの日の局面(荒さ3段階・流れか往復か)と、直前の変動の段階を作る"},
#   "処理": [
#     "1分足から60分の格子の終値を作り、等間隔の格子へ並べ直す部品に渡す",
#     "局面が不明の日と、段階が不明の時刻はnanにする"
#   ],
#   "引数": {"series": "1分足", "ts_ms": "予測の時刻", "cfg": "regime_partsの固定値"},
#   "戻り値": {"columns": "時刻×3(荒さの段階0〜2、流れ0か1、直前の変動の段階1〜3)"}
# }
def _day_and_tier(series: Series, ts_ms: np.ndarray, cfg: dict) -> np.ndarray:
    grid, close = hourly_closes([series])
    value = close[:, 0]
    end = int(grid[-1])
    days = build_regime(grid, value, _HOUR_MS, end, cfg["label_history"], cfg["label_min_days"])
    table = build_vol_table(
        grid,
        value,
        _HOUR_MS,
        end,
        cfg["vol_window"],
        cfg["vol_min_valid"],
        cfg["vol_history_days"],
        cfg["vol_hist_min"],
    )
    out = np.full((len(ts_ms), 3), np.nan)
    label = days.label_at(ts_ms)
    known = label > 0
    out[known, 0] = (label[known] - 1) // 2
    out[known, 1] = (label[known] - 1) % 2
    tier = np.array([cell[1] for cell in table.cell_at(ts_ms)], dtype=float)
    last = np.searchsorted(grid, ts_ms, side="right") - 1
    fresh = (last >= 0) & (ts_ms - grid[np.maximum(last, 0)] <= _STALE_MS)
    out[:, 2] = np.where((tier > 0) & fresh, tier, np.nan)
    return out


# {
#   "責務": {"_calendar": "事前に分かる暦(祝日の窓、年の中の位置、夏時間)の列を作る"},
#   "引数": {"ts_ms": "予測の時刻"},
#   "戻り値": {"columns": "時刻×19"}
# }
def _calendar(ts_ms: np.ndarray) -> np.ndarray:
    days = day_of(ts_ms)
    columns: list[np.ndarray] = []
    for name in _CALENDARS:
        columns.extend(holiday_features(days, name))
    sin, cos, _month, _week = annual_phase(days)
    columns += [sin, cos, dst_flag(days, "us"), dst_flag(days, "eu")]
    return np.column_stack(columns).astype(float)


# {
#   "責務": {"_asof_flag": "日足の印を、予測の時刻までに確定した最新の日の値にする"},
#   "処理": ["履歴が足りない先頭の日はnan", "確定が無い、または古すぎる時刻はnan"],
#   "引数": {"daily": "日足の系列", "flag": "日ごとの印", "warmup": "印が出ない先頭の日数", "ts_ms": "予測の時刻"},
#   "戻り値": {"column": "0か1、欠けはnan"}
# }
def _asof_flag(daily: DailySeries, flag: np.ndarray, warmup: int, ts_ms: np.ndarray) -> np.ndarray:
    value = flag.astype(float)
    value[:warmup] = np.nan
    last = np.searchsorted(daily.confirmed_ms, ts_ms, side="right") - 1
    found = last >= 0
    found[found] = ts_ms[found] - daily.confirmed_ms[last[found]] <= MAX_STALE_MS
    out = np.full(len(ts_ms), np.nan)
    out[found] = value[last[found]]
    return out


# {
#   "責務": {"regime_part_columns": "1銘柄の、局面の部品の列を予測の時刻ごとに作る"},
#   "処理": [
#     "自分の値動きから日の局面と直前の変動の段階を作る",
#     "暦の列を足す",
#     "VIXの急な上げの印と、S&P500が平均より下の印を、確定済みの日足だけで足す"
#   ],
#   "引数": {
#     "series": "1分足", "ts_ms": "予測の時刻(ms、昇順)", "daily": "^VIXと^GSPCの日足の系列",
#     "cfg": "regime_partsの固定値"
#   },
#   "戻り値": {"matrix": "時刻×COLUMN_NAMESの順の値(float32、欠けはnan)"}
# }
def regime_part_columns(series: Series, ts_ms: np.ndarray, daily: dict, cfg: dict) -> np.ndarray:
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    # 足の抜けで行が1つも作れない銘柄(SOLなど)は、空の表を返す
    if not len(ts_ms):
        return np.empty((0, len(COLUMN_NAMES)), dtype=np.float32)
    vix, spx = daily["^VIX"], daily["^GSPC"]
    jump = jump_top(vix.close, cfg["vix_change"], cfg["vix_window"], cfg["vix_quantile"], 0)
    below = below_mean(spx.close, cfg["spx_window"], 0)
    flags = np.column_stack(
        [
            _asof_flag(vix, jump, cfg["vix_change"] + cfg["vix_window"], ts_ms),
            _asof_flag(spx, below, cfg["spx_window"] - 1, ts_ms),
        ]
    )
    return np.column_stack([_day_and_tier(series, ts_ms, cfg), _calendar(ts_ms), flags]).astype(
        np.float32
    )
