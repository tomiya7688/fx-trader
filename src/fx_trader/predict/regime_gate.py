# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
"""局面で手法を使う場面を絞る部品（版1）。

設計: docs/verification/20261224-regime-gate.md。事前登録: config/regime_gate.toml。
既存の局面の部品（integration/regime.py の daily_features と causal_labels）を使い、
等間隔の格子へ並べ直した1時間足から、判断の時刻ごとの局面を先読みなしで作る。
取引の振り分け（前半で選び、後半で確かめる）と、帰無（同じ件数の無作為抽出）も作る。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fx_trader.integration.regime import causal_labels, daily_features

MS_PER_DAY = 86_400_000
# 日の境界は日本時間7:00（integration/regime.py と同じ）
_DAY_SHIFT_MS = 2 * 3_600_000


# {
#   "責務": {"to_grid": "時刻が等間隔とは限らない系列を、等間隔の格子へ並べ直す（欠けは NaN）"},
#   "処理": [
#     "格子の起点は最初の時刻、格子の間隔は step_ms",
#     "各時刻の格子の位置を四捨五入で求め、同じ位置に複数あれば最後の値を使う",
#     "格子に当たらない位置は NaN のまま"
#   ],
#   "引数": {
#     "t_ms": "時刻(ms、昇順)", "values": "時刻と同じ長さの値", "step_ms": "格子の間隔(ms)",
#     "end_ms": "格子の最後の時刻(ms、この時刻を含む)"
#   },
#   "戻り値": {"t0_ms": "格子の起点(ms)", "grid": "格子の値（長さ=(end_ms−t0_ms)//step_ms+1）"},
#   "エラー": ["時刻が空の時は ValueError"]
# }
def to_grid(t_ms, values, step_ms: int, end_ms: int) -> tuple[int, np.ndarray]:
    t = np.asarray(t_ms, dtype=np.int64)
    if t.size == 0:
        raise ValueError("時刻が空です")
    v = np.asarray(values, dtype=float)
    t0 = int(t[0])
    n = int((end_ms - t0) // step_ms) + 1
    grid = np.full(n, np.nan)
    pos = np.round((t - t0) / step_ms).astype(np.int64)
    keep = (pos >= 0) & (pos < n)
    grid[pos[keep]] = v[keep]
    return t0, grid


# {
#   "責務": {"RegimeTable": "1つの銘柄の、日ごとの局面（1〜6、0は不明）を持ち、判断の時刻から局面を引く"},
#   "フィールド": {
#     "days": "日の番号（UTCの日付をJST7時で区切った番号、昇順）",
#     "labels": "days と同じ長さの局面（0=不明、1〜6）。d の局面は d−1 日までの値だけで決まる"
#   }
# }
@dataclass(frozen=True)
class RegimeTable:
    days: np.ndarray
    labels: np.ndarray

    # {
    #   "責務": {"label_at": "判断の時刻ms（閉じた足の時刻）の日の局面を返す"},
    #   "処理": ["時刻から日の番号を作り、表の中の位置を引く", "表に無い日は 0（不明）"],
    #   "引数": {"ms": "判断の時刻の配列(ms)"},
    #   "戻り値": {"labels": "局面の配列（0=不明、1〜6）"}
    # }
    def label_at(self, ms) -> np.ndarray:
        ms = np.asarray(ms, dtype=np.int64)
        day = (ms + _DAY_SHIFT_MS) // MS_PER_DAY
        idx = np.searchsorted(self.days, day)
        ok = (idx < len(self.days)) & (self.days[np.minimum(idx, len(self.days) - 1)] == day)
        out = np.zeros(len(ms), dtype=int)
        out[ok] = self.labels[idx[ok]]
        return out


# {
#   "責務": {"build_regime": "1つの銘柄の1時間足の終値から、日ごとの局面の表を作る（先読みなし）"},
#   "処理": [
#     "終値を1時間の格子へ並べ直す（to_grid）",
#     "既存の daily_features で日ごとの実現変動・向きの強さを求める（欠けの閾値は causal_min_count=True で、その日までの日だけから）",
#     "既存の causal_labels で、各日の局面を d−1 日までの値だけで決める"
#   ],
#   "引数": {
#     "t_ms": "時刻(ms、昇順)", "close": "終値", "step_ms": "格子の間隔(ms)", "end_ms": "格子の最後の時刻(ms)",
#     "history": "分位を求める過去の日数", "min_days": "局面を出すための最低の過去の日数"
#   },
#   "戻り値": {"table": "RegimeTable"}
# }
def build_regime(
    t_ms, close, step_ms: int, end_ms: int, history: int, min_days: int
) -> RegimeTable:
    t0, grid = to_grid(t_ms, close, step_ms, end_ms)
    # 欠けの閾値を、判断の日までの日だけで決める（全期間の中央値だと将来の欠けで過去の局面が変わる）
    ud, rv, _vol, eff = daily_features(t0, step_ms, grid, causal_min_count=True)
    labels, _rough = causal_labels(rv, eff, history=history, min_days=min_days)
    return RegimeTable(days=np.asarray(ud, dtype=np.int64), labels=np.asarray(labels, dtype=int))


# {
#   "責務": {"split_trades": "取引を、前半（選ぶ）・後半（確かめる）・またぐ取引に振り分ける"},
#   "処理": [
#     "決済の時刻が境目より前の取引を前半にする（選ぶ）",
#     "建値の時刻が境目以後の取引を後半にする（確かめる）",
#     "どちらにも当てはまらない（建値が前半、決済が後半）取引は、またぐ取引として数える"
#   ],
#   "引数": {"trades": "取引の列（entry_ms と exit_ms を持つ）", "split_ms": "境目の時刻(ms)"},
#   "戻り値": {"pre": "前半の取引の列", "post": "後半の取引の列", "straddle": "またぐ取引の件数"}
# }
def split_trades(trades, split_ms: int):
    pre = [t for t in trades if t.exit_ms < split_ms]
    post = [t for t in trades if t.entry_ms >= split_ms]
    straddle = len(trades) - len(pre) - len(post)
    return pre, post, straddle


# {
#   "責務": {"select_cells": "前半の区画（市場×局面）のうち、件数と費用の後の円の条件を満たすものを選ぶ"},
#   "処理": ["区画の件数が min_n 以上、かつ費用の後の円の合計が0より大きい区画だけを選ぶ"],
#   "引数": {"stats": "区画 → {n: 件数, net: 費用の後の円の合計}", "min_n": "区画の最低の件数"},
#   "戻り値": {"selected": "選んだ区画のキーの集合"}
# }
def select_cells(stats: dict, min_n: int) -> set:
    return {k for k, v in stats.items() if v["n"] >= min_n and v["net"] > 0.0}


# {
#   "責務": {"null_sums": "同じ件数を無作為に残した時の合計の分布を作る（非復元、種ごとに固定）"},
#   "処理": ["種ごとに乱数を作り、件数 k の非復元抽出の合計を draws 回出す"],
#   "引数": {"values": "比べる相手の取引の円（費用の後）", "k": "残す件数", "seeds": "乱数の種の列", "draws": "1種あたりの回数"},
#   "戻り値": {"sums": "帰無の合計の配列（長さ = 種の数 × draws）"},
#   "エラー": ["k が values の件数を超える時は ValueError"]
# }
def null_sums(values, k: int, seeds, draws: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if k > len(v):
        raise ValueError("残す件数が取引の件数を超えています")
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for _ in range(draws):
            idx = rng.choice(len(v), size=k, replace=False)
            out.append(float(v[idx].sum()))
    return np.asarray(out, dtype=float)
