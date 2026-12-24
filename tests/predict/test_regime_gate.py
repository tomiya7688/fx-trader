# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
"""局面で手法を使う場面を絞る部品（版1）のテスト。

確かめること:
- 判断の日の局面は、その日より後の価格を書き換えても変わらない（先読みなし）
- 欠けた足は格子の NaN になり、後ろの足の位置がずれない
- 表に無い日の局面は 0（不明）になる
- 取引の振り分けは、決済が前半・建値が後半で、またぐ取引はどちらにも入らない
- 区画の選びは件数と費用の後の円の両方を見る
- 帰無は件数を保ち、種が同じなら結果が同じ
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fx_trader.predict.regime_gate import (
    MS_PER_DAY,
    build_regime,
    null_sums,
    select_cells,
    split_trades,
    to_grid,
)

HOUR = 3_600_000
STEP = HOUR


def _series(seed: int, days: int = 100) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = days * 24
    t = np.arange(n, dtype=np.int64) * HOUR
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, n)))
    return t, close


# {
#   "責務": {"test_label_ignores_later_days": "判断の日より後の価格を変えても、その日までの局面は変わらない"},
#   "処理": [
#     "元の系列から局面の表を作る",
#     "途中の日より後の終値だけを乱数で書き換えて、もう一度作る",
#     "書き換えた日より前（その日を含む）の局面が同じことを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_label_ignores_later_days() -> None:
    t, close = _series(1)
    end = int(t[-1])
    base = build_regime(t, close, STEP, end, history=60, min_days=20)
    cut_day = 60
    changed = close.copy()
    rng = np.random.default_rng(99)
    cut_idx = cut_day * 24
    changed[cut_idx:] = changed[cut_idx:] * np.exp(rng.normal(0.0, 0.05, len(changed) - cut_idx))
    again = build_regime(t, changed, STEP, end, history=60, min_days=20)
    keep = base.days <= base.days[cut_day]
    assert np.array_equal(base.days[keep], again.days[keep])
    assert np.array_equal(base.labels[keep], again.labels[keep])
    # 判断の時刻 cut_day の日の局面は、その日の中のどの時刻でも同じ
    ms = np.array([t[cut_idx], t[cut_idx + 5]])
    assert np.array_equal(base.label_at(ms), again.label_at(ms))


# {
#   "責務": {"test_to_grid_places_gaps": "欠けた足は NaN になり、後ろの足は正しい位置に入る"},
#   "処理": ["3本目が欠けた時刻の列を格子にする", "欠けの位置が NaN で、後ろの値が正しい位置にあることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_to_grid_places_gaps() -> None:
    t = np.array([0, HOUR, 3 * HOUR], dtype=np.int64)
    v = np.array([1.0, 2.0, 4.0])
    t0, grid = to_grid(t, v, HOUR, 3 * HOUR)
    assert t0 == 0
    assert grid[0] == 1.0 and grid[1] == 2.0
    assert np.isnan(grid[2])
    assert grid[3] == 4.0


# {
#   "責務": {"test_label_ignores_later_missing_bars": "判断の日より後の日の足が欠けても、その日までの局面は変わらない（欠測の閾値を先読みしない）"},
#   "処理": [
#     "10日目の足を半分欠けさせた系列を基準にする（その日だけ欠けの閾値に掛かる）",
#     "30日目より後は、1日に6本だけ続けて残す（連続する足の変化が取れるので、有効な戻りは日に5件。後の日が多数派になり、全期間の中央値が変わる）",
#     "30日目までの局面（表の日と局面）が両方で同じことを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_label_ignores_later_missing_bars() -> None:
    t, close = _series(3, days=100)
    keep_base = np.ones(len(t), dtype=bool)
    keep_base[10 * 24 : 10 * 24 + 16] = False
    keep_later = keep_base.copy()
    later = np.arange(len(t)) >= 30 * 24
    keep_later[later] = (np.arange(len(t))[later] % 24) < 6
    end = int(t[-1])
    base = build_regime(t[keep_base], close[keep_base], STEP, end, history=60, min_days=5)
    later_sparse = build_regime(t[keep_later], close[keep_later], STEP, end, history=60, min_days=5)
    keep = base.days <= base.days[30]
    assert np.array_equal(base.days[keep], later_sparse.days[keep])
    assert np.array_equal(base.labels[keep], later_sparse.labels[keep])


# {
#   "責務": {"test_label_at_unknown_day": "表に無い日の局面は 0（不明）になる"},
#   "処理": ["表の範囲より後の時刻を引き、0 になることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_label_at_unknown_day() -> None:
    t, close = _series(2, days=30)
    table = build_regime(t, close, STEP, int(t[-1]), history=10, min_days=5)
    late = np.array([int(t[-1]) + 400 * MS_PER_DAY], dtype=np.int64)
    assert table.label_at(late).tolist() == [0]


# {
#   "責務": {"test_split_trades": "取引を前半・後半・またぐ取引に振り分ける"},
#   "処理": ["境目をまたぐ取引、前半だけの取引、後半だけの取引を作る", "振り分けの件数と中身を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_split_trades() -> None:
    split = 100
    pre_t = SimpleNamespace(entry_ms=10, exit_ms=50)
    post_t = SimpleNamespace(entry_ms=120, exit_ms=150)
    straddle = SimpleNamespace(entry_ms=90, exit_ms=130)
    pre, post, n_straddle = split_trades([pre_t, post_t, straddle], split)
    assert pre == [pre_t]
    assert post == [post_t]
    assert n_straddle == 1


# {
#   "責務": {"test_select_cells": "区画は件数と費用の後の円の両方で選ばれる"},
#   "処理": ["件数が足りるが負の区画、件数が足りず正の区画、両方満たす区画を作る", "選ばれる区画だけを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_select_cells() -> None:
    stats = {
        ("fx", 1): {"n": 300, "net": -5.0},
        ("fx", 2): {"n": 100, "net": 50.0},
        ("crypto", 3): {"n": 300, "net": 10.0},
    }
    assert select_cells(stats, min_n=200) == {("crypto", 3)}


# {
#   "責務": {"test_null_sums": "帰無は件数を保ち、種が同じなら同じ結果になる"},
#   "処理": ["同じ種で2回作って一致を確かめる", "全件を残す時は合計が元の合計と一致することを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_null_sums() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    a = null_sums(values, 2, [7, 8], 5)
    b = null_sums(values, 2, [7, 8], 5)
    assert a.shape == (10,)
    assert np.array_equal(a, b)
    # 2件の非復元抽出の合計は 1+2〜3+4 の範囲。全件合計（10）を返す誤実装はここで落ちる
    assert set(a.tolist()) <= {3.0, 4.0, 5.0, 6.0, 7.0}
    full = null_sums(values, 4, [7], 3)
    assert np.allclose(full, 10.0)
    with pytest.raises(ValueError):
        null_sums(values, 5, [7], 1)
