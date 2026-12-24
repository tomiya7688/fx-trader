# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
"""時間帯と直前の変動で手法を使う場面を絞る部品（版2）。

設計と事前登録: docs/verification/20261224-session-vol-gate.md、config/session_vol_gate.toml。
判断の足 t（建値の1時間前、閉じた足の時刻）の UTC の時で時間帯を決め、
t 以下の足だけで求めた直近の実現変動を、判断の日より前の履歴の三分位で段階に分ける（先読みなし）。
版1（regime_gate）の振り分け・帰無・選ぶ規則を再利用する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fx_trader.predict.regime_gate import select_cells, split_trades, to_grid

MS_PER_DAY = 86_400_000
MS_PER_HOUR = 3_600_000
# 日の境界は日本時間7:00（integration/regime.py と同じ）
_DAY_SHIFT_MS = 2 * MS_PER_HOUR
# 時間帯の境目（UTC の時）。0〜7未満=1, 7〜13未満=2, 13〜21未満=3, 21〜24=4
_SESSION_EDGES = np.array([7, 13, 21])


# {
#   "責務": {"session_of_ms": "判断の時刻（UTC、ms）から時間帯（1〜4）を返す"},
#   "処理": [
#     "UTC の時（0〜23）を求める",
#     "境目 7・13・21 と比べて時間帯の番号にする（境目の時刻は次の時間帯に入る）"
#   ],
#   "引数": {"ms": "判断の足の時刻（UTC、ms）"},
#   "戻り値": {"session": "時間帯（1: 0〜7時未満、2: 7〜13時未満、3: 13〜21時未満、4: 21時以上）"}
# }
def session_of_ms(ms: int) -> int:
    hour = (int(ms) // MS_PER_HOUR) % 24
    return int(np.searchsorted(_SESSION_EDGES, hour, side="right")) + 1


# {
#   "責務": {"realized_vol": "格子の各足について、直近 window 本の対数リターンの二乗和の平方根（実現変動）を求める。先読みなし"},
#   "処理": [
#     "隣り合う格子の終値の対数リターンを作る（欠けは NaN のまま）",
#     "各足について、その足を含む直近 window 本の有効なリターンの二乗和を求める（累積和で一括計算）",
#     "有効なリターンが min_valid 本未満の足は NaN（不明）にする"
#   ],
#   "引数": {"grid": "等間隔の格子の終値（欠けは NaN）", "window": "窓の本数", "min_valid": "窓の中で必要な有効なリターンの本数"},
#   "戻り値": {"rv": "格子と同じ長さの実現変動（不明は NaN）"}
# }
def realized_vol(grid, window: int, min_valid: int) -> np.ndarray:
    g = np.asarray(grid, dtype=float)
    r = np.full(len(g), np.nan)
    if len(g) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            r[1:] = np.log(g[1:] / g[:-1])
    ok = np.isfinite(r)
    sq = np.where(ok, r * r, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    cn = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    i = np.arange(len(g))
    lo = np.maximum(i - window + 1, 0)
    s = cs[i + 1] - cs[lo]
    n = cn[i + 1] - cn[lo]
    return np.where(n >= min_valid, np.sqrt(np.maximum(s, 0.0)), np.nan)


# {
#   "責務": {"VolTable": "1つの銘柄の、格子上の実現変動と、日ごとの段階の閾値（三分位）を持ち、判断の時刻から時間帯と段階を引く"},
#   "フィールド": {
#     "t0": "格子の起点（ms）",
#     "step_ms": "格子の間隔（ms）",
#     "rv": "格子ごとの実現変動（不明は NaN）",
#     "days": "閾値を持つ日の番号（日本時間7時で区切る、昇順）",
#     "q1": "日ごとの第1三分位（不明は NaN）",
#     "q2": "日ごとの第2三分位（不明は NaN）"
#   }
# }
@dataclass(frozen=True)
class VolTable:
    t0: int
    step_ms: int
    rv: np.ndarray
    days: np.ndarray
    q1: np.ndarray
    q2: np.ndarray

    # {
    #   "責務": {"thresholds_for_day": "日の番号から、その日の第1・第2三分位を返す"},
    #   "処理": ["日の番号を表から探す", "表に無い日、または閾値が不明な日は NaN の組を返す"],
    #   "引数": {"day": "日の番号（日本時間7時で区切る）"},
    #   "戻り値": {"thresholds": "(第1三分位, 第2三分位)。不明は NaN"}
    # }
    def thresholds_for_day(self, day: int) -> tuple[float, float]:
        idx = int(np.searchsorted(self.days, day))
        if idx >= len(self.days) or int(self.days[idx]) != int(day):
            return (float("nan"), float("nan"))
        return (float(self.q1[idx]), float(self.q2[idx]))

    # {
    #   "責務": {"cell_at": "判断の時刻ごとに、時間帯と直前の変動の段階を返す"},
    #   "処理": [
    #     "時刻から時間帯を求める",
    #     "格子の位置の実現変動を引き、その時刻の日の閾値と比べて段階（1〜3）にする",
    #     "格子に無い・実現変動が不明・閾値が不明の時は段階0（不明）"
    #   ],
    #   "引数": {"ms": "判断の時刻の配列（ms、閉じた足の時刻）"},
    #   "戻り値": {"cells": "(時間帯, 段階) の列。段階0は不明（選ばない）"}
    # }
    def cell_at(self, ms) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for m in np.asarray(ms, dtype=np.int64):
            m = int(m)
            session = session_of_ms(m)
            tier = 0
            idx = (m - self.t0) // self.step_ms
            if 0 <= idx < len(self.rv) and np.isfinite(self.rv[idx]):
                day = (m + _DAY_SHIFT_MS) // MS_PER_DAY
                q1, q2 = self.thresholds_for_day(day)
                if np.isfinite(q1) and np.isfinite(q2):
                    x = float(self.rv[idx])
                    tier = 1 if x < q1 else (2 if x < q2 else 3)
            out.append((session, tier))
        return out


# {
#   "責務": {"build_vol_table": "1つの銘柄の1時間足の終値から、実現変動と日ごとの段階の閾値の表を作る（先読みなし）"},
#   "処理": [
#     "終値を等間隔の格子へ並べ直す（to_grid）",
#     "格子の実現変動を求める（realized_vol。窓は判断の足以下だけ）",
#     "各日 d について、d の開始時刻より前の hist_days 日の有効な実現変動の値だけから三分位を求める（有効な値が hist_min 個未満なら不明）"
#   ],
#   "引数": {
#     "t_ms": "時刻(ms、昇順)", "close": "終値", "step_ms": "格子の間隔(ms)", "end_ms": "格子の最後の時刻(ms)",
#     "window": "実現変動の窓の本数", "min_valid": "窓の中で必要な有効なリターンの本数",
#     "hist_days": "閾値の履歴の日数", "hist_min": "閾値を出すための有効な値の最低の個数"
#   },
#   "戻り値": {"table": "VolTable"},
#   "エラー": ["時刻が空の時は ValueError（to_grid から）"]
# }
def build_vol_table(
    t_ms,
    close,
    step_ms: int,
    end_ms: int,
    window: int,
    min_valid: int,
    hist_days: int,
    hist_min: int,
) -> VolTable:
    t0, grid = to_grid(t_ms, close, step_ms, end_ms)
    rv = realized_vol(grid, window, min_valid)
    times = t0 + step_ms * np.arange(len(grid), dtype=np.int64)
    first_day = (t0 + _DAY_SHIFT_MS) // MS_PER_DAY
    last_day = (int(times[-1]) + _DAY_SHIFT_MS) // MS_PER_DAY
    days = np.arange(first_day, last_day + 1, dtype=np.int64)
    starts = days * MS_PER_DAY - _DAY_SHIFT_MS
    # 日 d の履歴 = [開始 − hist_days 日, 開始) の足（開始の時刻の足は含めない）
    lo = np.searchsorted(times, starts - hist_days * MS_PER_DAY, side="left")
    hi = np.searchsorted(times, starts, side="left")
    q1 = np.full(len(days), np.nan)
    q2 = np.full(len(days), np.nan)
    for k in range(len(days)):
        vals = rv[lo[k] : hi[k]]
        vals = vals[np.isfinite(vals)]
        if len(vals) >= hist_min:
            q1[k], q2[k] = np.quantile(vals, [1.0 / 3.0, 2.0 / 3.0])
    return VolTable(t0=int(t0), step_ms=int(step_ms), rv=rv, days=days, q1=q1, q2=q2)


# {
#   "責務": {"select_session_vol_cells": "取引を市場と区画（時間帯・段階）に付け、前半で区画を選び、後半の取引を返す"},
#   "処理": [
#     "市場ごとに、決済が境目より前の取引を前半、建値が境目以後の取引を後半にする（またぐ取引は数える）",
#     "前半の取引から、区画（市場, 時間帯, 段階）ごとの件数と費用の後の円を集計する",
#     "段階0を除き、件数が min_n_pre 以上かつ費用の後の円が0より大きい区画を選ぶ（後半の値は使わない）",
#     "後半の取引を (区画, 取引) の列として返す（選ぶかどうかは呼び出し側で行う）"
#   ],
#   "引数": {
#     "rows": "(市場, (時間帯, 段階), 取引) の列",
#     "split_ms": "市場 → 境目の時刻(ms)",
#     "min_n_pre": "区画を選ぶ最低の前半の件数"
#   },
#   "戻り値": {
#     "pre": "区画 → {n, net}（前半）",
#     "selected": "選んだ区画 (市場, 時間帯, 段階) の集合",
#     "post": "後半の (区画, 取引) の列（全区画）",
#     "straddle": "市場 → またぐ取引の件数"
#   }
# }
def select_session_vol_cells(rows, split_ms: dict, min_n_pre: int) -> dict:
    keyed = [((mkt, cell[0], cell[1]), tr) for mkt, cell, tr in rows]
    pre: list = []
    post: list = []
    straddle: dict = {}
    for mkt, split in split_ms.items():
        mine = [(k, t) for k, t in keyed if k[0] == mkt]
        p, q, n_str = split_trades([t for _, t in mine], split)
        straddle[mkt] = n_str
        pre_ids = {id(t) for t in p}
        post_ids = {id(t) for t in q}
        pre += [(k, t) for k, t in mine if id(t) in pre_ids]
        post += [(k, t) for k, t in mine if id(t) in post_ids]
    stats: dict = {}
    for k, t in pre:
        cur = stats.setdefault(k, {"n": 0, "net": 0.0})
        cur["n"] += 1
        cur["net"] += float(t.net_jpy)
    selected = select_cells({k: v for k, v in stats.items() if k[2] != 0}, min_n_pre)
    return {"pre": stats, "selected": selected, "post": post, "straddle": straddle}
