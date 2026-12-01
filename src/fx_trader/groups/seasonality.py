# ruff: noqa: E501
# {
#   "責務": {
#     "seasonality": "季節・暦・祝日・サマータイムを、未来を使わない特徴にする部品(月・週・祝日までの距離・季節の位相・過去の同じ季節の平均で正規化した値)"
#   },
#   "補足": [
#     "日の番号は UTC の 1970-01-01 からの日数(整数)。時刻のミリ秒からは day_of() で作る",
#     "祝日・連休は、固定日・第n週の曜日・復活祭(計算)・春節(表)で作る。春節は旧暦で計算できないので 2006〜2030年の表(公表の暦)",
#     "祝日の窓・季節の窓・サマータイムの規則は、予定が事前に分かるので、その日の値を使ってよい(未来の価格は使わない)",
#     "seasonal_baseline は、同じ季節の『過去』の値だけの平均(拡大窓)。lag は、値が確定するまでの遅れ(予測の先の長さ)で、t-lag以前の値だけを使う"
#   ]
# }
from __future__ import annotations

import datetime as dt
from functools import lru_cache

import numpy as np

_EPOCH = dt.date(1970, 1, 1)

# 春節(旧正月の元日)。公表の暦
CNY = {
    2006: "01-29", 2007: "02-18", 2008: "02-07", 2009: "01-26", 2010: "02-14", 2011: "02-03", 2012: "01-23",
    2013: "02-10", 2014: "01-31", 2015: "02-19", 2016: "02-08", 2017: "01-28", 2018: "02-16", 2019: "02-05",
    2020: "01-25", 2021: "02-12", 2022: "02-01", 2023: "01-22", 2024: "02-10", 2025: "01-29", 2026: "02-17",
    2027: "02-06", 2028: "01-26", 2029: "02-13", 2030: "02-03",
}  # fmt: skip

# 季節の窓(開始の月日, 終了の月日)。終了が開始より前なら年をまたぐ
SEASON_WINDOWS = {
    "heating": ((11, 1), (3, 31)),
    "cooling": ((6, 1), (9, 15)),
    "driving": ((5, 25), (9, 7)),
    "harvest_wheat": ((6, 15), (8, 31)),
    "harvest_corn_soy": ((9, 15), (11, 15)),
    "planting_us": ((4, 15), (6, 10)),
    "india_festival": ((10, 1), (11, 30)),
    "monsoon": ((6, 1), (9, 30)),
    "hydro_wet": ((5, 1), (10, 31)),
    "texas_summer": ((6, 1), (9, 30)),
    "au_summer": ((12, 1), (2, 28)),
    "au_wheat": ((11, 1), (1, 31)),
    "nz_dairy": ((8, 1), (12, 31)),
    "tax_year_end": ((3, 1), (3, 31)),
}  # fmt: skip


# {
#   "責務": {"day_of": "UTCミリ秒を、1970-01-01からの日数(整数)にする。offset_h を足すと日の境をずらせる(日本時間なら9)"},
#   "引数": {"ts_ms": "ミリ秒の配列", "offset_h": "時間のずれ"}, "戻り値": {"days": "日数の整数配列"}
# }
def day_of(ts_ms, offset_h: float = 0.0) -> np.ndarray:
    return ((np.asarray(ts_ms, dtype=np.int64) + int(offset_h * 3600000)) // 86400000).astype(
        np.int64
    )


# {
#   "責務": {"_ord": "日付を、1970-01-01からの日数にする"},
#   "引数": {"d": "date"}, "戻り値": {"n": "日数"}
# }
def _ord(d: dt.date) -> int:
    return (d - _EPOCH).days


# {
#   "責務": {"_date": "1970-01-01からの日数を、日付にする"},
#   "引数": {"n": "日数"}, "戻り値": {"d": "date"}
# }
def _date(n: int) -> dt.date:
    return _EPOCH + dt.timedelta(days=int(n))


# {
#   "責務": {"easter": "その年の復活祭の日曜(グレゴリオ暦、Anonymous法)を返す"},
#   "引数": {"year": "西暦"}, "戻り値": {"d": "date"}
# }
def easter(year: int) -> dt.date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month = (h + el - 7 * m + 114) // 31
    day = (h + el - 7 * m + 114) % 31 + 1
    return dt.date(year, month, day)


# {
#   "責務": {"_nth_weekday": "ある月の第n回目の指定の曜日の日付を返す(月=0〜日=6)"},
#   "引数": {"year": "西暦", "month": "月", "weekday": "曜日", "n": "何回目か"}, "戻り値": {"d": "date"}
# }
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    return d + dt.timedelta(days=7 * (n - 1))


# {
#   "責務": {"_last_weekday": "ある月の最後の指定の曜日の日付を返す"},
#   "引数": {"year": "西暦", "month": "月", "weekday": "曜日"}, "戻り値": {"d": "date"}
# }
def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    d = dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


# {
#   "責務": {"holiday_windows": "暦ごとに、その年の祝日・連休の窓(名前, 開始日, 終了日)を返す"},
#   "引数": {"calendar": "jp/cn/hk/us/uk/eu/au", "year": "西暦"},
#   "戻り値": {"windows": "(名前, date, date)の一覧"},
#   "エラー": "未知の暦は ValueError"
# }
@lru_cache(maxsize=512)
def holiday_windows(calendar: str, year: int) -> tuple:
    y = year
    ea = easter(y)
    easter_w = ("easter", ea - dt.timedelta(days=2), ea + dt.timedelta(days=1))
    cny = None
    if y in CNY:
        m, d = map(int, CNY[y].split("-"))
        c0 = dt.date(y, m, d)
        cny = ("cny", c0 - dt.timedelta(days=1), c0 + dt.timedelta(days=6))
    if calendar == "jp":
        w = [("new_year", dt.date(y, 1, 1), dt.date(y, 1, 3)), ("golden_week", dt.date(y, 4, 29), dt.date(y, 5, 5)),
             ("obon", dt.date(y, 8, 13), dt.date(y, 8, 16)), ("year_end", dt.date(y, 12, 29), dt.date(y, 12, 31))]  # fmt: skip
    elif calendar in ("cn", "hk"):
        w = [
            ("new_year", dt.date(y, 1, 1), dt.date(y, 1, 1)),
            ("national_day", dt.date(y, 10, 1), dt.date(y, 10, 7)),
        ]
        if cny:
            w.append(cny)
        if calendar == "hk":
            w.append(easter_w)
    elif calendar == "us":
        tg = _nth_weekday(y, 11, 3, 4)
        w = [("new_year", dt.date(y, 1, 1), dt.date(y, 1, 1)), ("good_friday", ea - dt.timedelta(days=2), ea - dt.timedelta(days=2)),
             ("memorial", _last_weekday(y, 5, 0) - dt.timedelta(days=3), _last_weekday(y, 5, 0)), ("july4", dt.date(y, 7, 3), dt.date(y, 7, 5)),
             ("labor", _nth_weekday(y, 9, 0, 1) - dt.timedelta(days=3), _nth_weekday(y, 9, 0, 1)),
             ("thanksgiving", tg, tg + dt.timedelta(days=1)), ("christmas", dt.date(y, 12, 24), dt.date(y, 12, 26))]  # fmt: skip
    elif calendar == "uk":
        w = [("new_year", dt.date(y, 1, 1), dt.date(y, 1, 1)), easter_w,
             ("summer_bank", _last_weekday(y, 8, 0) - dt.timedelta(days=3), _last_weekday(y, 8, 0)),
             ("christmas", dt.date(y, 12, 24), dt.date(y, 12, 28))]  # fmt: skip
    elif calendar == "eu":
        w = [("new_year", dt.date(y, 1, 1), dt.date(y, 1, 1)), easter_w, ("labour", dt.date(y, 5, 1), dt.date(y, 5, 1)),
             ("christmas", dt.date(y, 12, 24), dt.date(y, 12, 26))]  # fmt: skip
    elif calendar == "au":
        w = [("new_year", dt.date(y, 1, 1), dt.date(y, 1, 1)), ("australia_day", dt.date(y, 1, 26), dt.date(y, 1, 26)), easter_w,
             ("anzac", dt.date(y, 4, 25), dt.date(y, 4, 25)), ("christmas", dt.date(y, 12, 24), dt.date(y, 12, 28))]  # fmt: skip
    else:
        raise ValueError(f"未知の暦: {calendar}")
    return tuple(w)


# {
#   "責務": {"holiday_features": "日ごとに、祝日の窓の中か・次の窓までの日数・直前の窓からの日数(上限cap)を返す"},
#   "引数": {"days": "日の番号(昇順でなくてもよい)", "calendar": "暦の名前", "cap": "距離の上限(日)"},
#   "戻り値": {"in_window": "窓の中(0/1)", "to_next": "次の窓の開始までの日数", "since_last": "直前の窓の終了からの日数"}
# }
def holiday_features(days, calendar: str, cap: int = 30):
    days = np.asarray(days, dtype=np.int64)
    ys = range(_date(days.min()).year - 1, _date(days.max()).year + 2)
    starts, ends = [], []
    for y in ys:
        for _, a, b in holiday_windows(calendar, y):
            starts.append(_ord(a))
            ends.append(_ord(b))
    o = np.argsort(starts)
    starts, ends = np.array(starts)[o], np.array(ends)[o]
    # 開始が days 以下の最後の窓
    i = np.searchsorted(starts, days, side="right") - 1
    i = np.clip(i, 0, len(starts) - 1)
    in_w = (days >= starts[i]) & (days <= ends[i])
    # 前の窓の終了(最大の終了のうち days より前)
    cm = np.maximum.accumulate(ends)
    last_end = cm[np.clip(np.searchsorted(starts, days, side="right") - 1, 0, len(starts) - 1)]
    since = np.where(in_w, 0, days - last_end)
    j = np.clip(np.searchsorted(starts, days, side="right"), 0, len(starts) - 1)
    to_next = np.where(in_w, 0, starts[j] - days)
    return (
        in_w.astype(float),
        np.clip(to_next, 0, cap).astype(float),
        np.clip(since, 0, cap).astype(float),
    )


# {
#   "責務": {"season_flag": "日ごとに、季節の窓の中なら1を返す(春節だけは表から:前30日〜後15日)"},
#   "引数": {"days": "日の番号", "name": "SEASON_WINDOWS の名前または 'cny'"}, "戻り値": {"flag": "0/1の配列"}
# }
def season_flag(days, name: str) -> np.ndarray:
    days = np.asarray(days, dtype=np.int64)
    if name == "cny":
        ds = [_ord(dt.date(y, *map(int, v.split("-")))) for y, v in CNY.items()]
        ds = np.array(ds)
        return np.array([np.any((d >= ds - 30) & (d <= ds + 15)) for d in days], dtype=float)
    (m0, d0), (m1, d1) = SEASON_WINDOWS[name]
    ud, inv = np.unique(days, return_inverse=True)
    md = np.array([(x.month, x.day) for x in (_date(n) for n in ud)])
    key = md[:, 0] * 100 + md[:, 1]
    a, b = m0 * 100 + d0, m1 * 100 + d1
    f = ((key >= a) & (key <= b)) if a <= b else ((key >= a) | (key <= b))
    return f.astype(float)[inv]


# {
#   "責務": {"annual_phase": "日の番号から、1年の位相のsin・cosと、月、年の何週目かを返す"},
#   "引数": {"days": "日の番号"}, "戻り値": {"sin, cos, month, week": "配列4つ"}
# }
def annual_phase(days):
    days = np.asarray(days, dtype=np.int64)
    ud, inv = np.unique(days, return_inverse=True)
    ds = [_date(n) for n in ud]
    doy = np.array([d.timetuple().tm_yday for d in ds], dtype=float)[inv]
    month = np.array([d.month for d in ds])[inv]
    ang = 2 * np.pi * doy / 365.25
    return np.sin(ang), np.cos(ang), month, ((doy - 1) // 7).astype(int)


# {
#   "責務": {"dst_flag": "日ごとに、サマータイム中なら1を返す(us=3月第2日曜〜11月第1日曜、eu=3月最終日曜〜10月最終日曜、au=10月第1日曜〜4月第1日曜、nz=9月最終日曜〜4月第1日曜、none=0)"},
#   "引数": {"days": "日の番号", "rule": "規則名"}, "戻り値": {"flag": "0/1"}
# }
def dst_flag(days, rule: str) -> np.ndarray:
    days = np.asarray(days, dtype=np.int64)
    if rule == "none":
        return np.zeros(len(days))
    ud, inv = np.unique(days, return_inverse=True)
    out = np.zeros(len(ud))
    for i, n in enumerate(ud):
        d = _date(n)
        y = d.year
        if rule == "us":
            a, b = _nth_weekday(y, 3, 6, 2), _nth_weekday(y, 11, 6, 1)
            out[i] = a <= d < b
        elif rule == "eu":
            a, b = _last_weekday(y, 3, 6), _last_weekday(y, 10, 6)
            out[i] = a <= d < b
        elif rule == "au":
            out[i] = d >= _nth_weekday(y, 10, 6, 1) or d < _nth_weekday(y, 4, 6, 1)
        elif rule == "nz":
            out[i] = d >= _last_weekday(y, 9, 6) or d < _nth_weekday(y, 4, 6, 1)
        else:
            raise ValueError(f"未知のサマータイム規則: {rule}")
    return out[inv]


# {
#   "責務": {"seasonal_baseline": "同じ季節(key)の『過去の値だけ』の平均と標準偏差を、時点ごとに返す(拡大窓)。t時点では、t-lag以前でkeyが同じ値だけを使う"},
#   "引数": {"y": "値の配列(時刻の順)", "key": "季節の整数(月、週、曜日×時間 など)", "lag": "値が確定するまでの遅れ(要素数)", "min_n": "必要な最小件数(足りなければnan)"},
#   "戻り値": {"mean": "過去の同じ季節の平均", "std": "同標準偏差", "n": "件数"}
# }
def seasonal_baseline(y, key, lag: int = 1, min_n: int = 5):
    y = np.asarray(y, dtype=float)
    key = np.asarray(key)
    n = len(y)
    mean = np.full(n, np.nan)
    std = np.full(n, np.nan)
    cnt = np.zeros(n, dtype=int)
    yy = np.where(np.isfinite(y), y, 0.0)
    ok = np.isfinite(y).astype(float)
    for k in np.unique(key):
        idx = np.nonzero(key == k)[0]
        c = np.cumsum(ok[idx])
        s1 = np.cumsum(yy[idx])
        s2 = np.cumsum(yy[idx] ** 2)
        j = np.searchsorted(idx, idx - lag, side="right")  # t-lag以前の件数
        has = j > 0
        jj = np.maximum(j - 1, 0)
        cn = np.where(has, c[jj], 0.0)
        m = np.where(cn >= min_n, np.where(has, s1[jj], 0.0) / np.maximum(cn, 1), np.nan)
        v = np.where(cn >= min_n, np.where(has, s2[jj], 0.0) / np.maximum(cn, 1) - m**2, np.nan)
        mean[idx] = m
        std[idx] = np.sqrt(np.maximum(v, 0.0))
        cnt[idx] = cn.astype(int)
    return mean, std, cnt


# {
#   "責務": {"season_features": "時刻と収益から、季節性の特徴の辞書を作る(未来を使わない)"},
#   "処理": [
#     "年の位相(sin・cos)、曜日×時間の位相、祝日の窓の中・次までの距離・直前からの距離、サマータイム、資産に結びつく季節の窓の数",
#     "過去の同じ季節(週・曜日×時間)の収益の平均、荒さ(|収益|)の平均を、全体の標準偏差で正規化"
#   ],
#   "引数": {"ts_ms": "各足の開始時刻(ミリ秒)", "ret": "各足の対数収益(その足の終わりに確定)", "calendar": "祝日の暦(任意)", "dst": "サマータイムの規則(任意)", "seasons": "季節の窓の名前の一覧(任意)", "lag": "予測の先の長さ(足の数)。この数だけ前の収益までを使う", "tz_offset_h": "曜日・時間を作る時刻のずれ(日本時間=9)"},
#   "戻り値": {"features": "名前→配列(長さ len(ts_ms))"}
# }
def season_features(
    ts_ms, ret, calendar=None, dst=None, seasons=(), lag: int = 1, tz_offset_h: float = 9.0
):
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    days = day_of(ts_ms)
    s, c, month, week = annual_phase(days)
    f = {"ann_sin": s, "ann_cos": c}
    local = ts_ms + int(tz_offset_h * 3600000)
    how = (((local // 86400000) + 3) % 7) * 24 + (local // 3600000) % 24
    if calendar:
        a, b, d = holiday_features(days, calendar)
        f.update(hol_in=a, hol_next=b, hol_prev=d)
    if dst:
        f["dst"] = dst_flag(days, dst)
    if seasons:
        f["n_season"] = np.sum([season_flag(days, k) for k in seasons], axis=0)
    ret = np.asarray(ret, dtype=float)
    sd = np.nanstd(ret[: max(1000, len(ret) // 10)]) + 1e-12
    for nm, key in (("how", how), ("week", week)):
        m, st, _ = seasonal_baseline(ret, key, lag=lag, min_n=5)
        f[f"seas_ret_{nm}"] = m / sd
    m, _, _ = seasonal_baseline(np.abs(ret), how, lag=lag, min_n=5)
    f["seas_abs_how"] = m / sd
    return f
