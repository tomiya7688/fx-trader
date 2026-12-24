# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
"""時間帯と直前の変動で絞る部品（版2）のテスト。

確かめること:
- 時間帯の境界（UTC の 6:59、7:00、12:59、13:00、20:59、21:00、23:59）が正しい区画に入る
- 直前の変動（rv）と段階の閾値は、判断の時刻より後の価格を書き換えても、判断の日の開始より後の足を足しても削っても変わらない（先読みなし）
- 履歴が足りない日、欠けの多い時の段階は 0（不明）になる
- 区画の選びは前半だけで決まり、後半の費用の後の円を変えても選ばれる区画の集合が変わらない
- 取引の振り分けは版1と同じく、決済が前半・建値が後半で、またぐ取引はどちらにも入らない
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from fx_trader.predict.session_vol_gate import (
    MS_PER_DAY,
    build_vol_table,
    realized_vol,
    select_session_vol_cells,
    session_of_ms,
)

HOUR = 3_600_000
DAY_SHIFT = 2 * HOUR


# {
#   "責務": {"_hourly": "テスト用の1時間足（終値）を作る（乱数は種で固定）"},
#   "引数": {"n": "足の本数", "start_ms": "最初の足の時刻(ms)", "seed": "乱数の種"},
#   "戻り値": {"t": "時刻の配列(ms)", "close": "終値の配列"}
# }
def _hourly(n: int, start_ms: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    t = start_ms + HOUR * np.arange(n, dtype=np.int64)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    return t, close


# {
#   "責務": {"_trade": "取引の代わりの最小の値（建値・決済の時刻と円）を作る"},
#   "引数": {"symbol": "銘柄", "entry_ms": "建値の時刻(ms)", "exit_ms": "決済の時刻(ms)", "net": "費用の後の円"},
#   "戻り値": {"trade": "SimpleNamespace"}
# }
def _trade(symbol: str, entry_ms: int, exit_ms: int, net: float):
    return SimpleNamespace(symbol=symbol, entry_ms=entry_ms, exit_ms=exit_ms, net_jpy=net)


def test_時間帯の境界はUTCの時で区切られる():
    base = 10 * MS_PER_DAY  # UTC 0時
    cases = {
        (6, 59): 1,
        (7, 0): 2,
        (12, 59): 2,
        (13, 0): 3,
        (20, 59): 3,
        (21, 0): 4,
        (23, 59): 4,
        (0, 0): 1,
    }
    for (h, m), want in cases.items():
        ms = base + h * HOUR + m * 60_000
        assert session_of_ms(ms) == want, (h, m)


def test_realized_vol_は窓の有効な足が足りない時は不明になる():
    grid = np.full(60, np.nan)
    grid[:30] = 100.0 * np.exp(np.linspace(0, 0.3, 30))
    rv = realized_vol(grid, window=24, min_valid=20)
    # 窓に有効なリターンが20本以上ある位置だけ値を持つ
    assert np.isfinite(rv[25])
    assert np.isnan(rv[40])


def test_判断の時刻の段階は後の価格を書き換えても変わらない():
    start = 20 * MS_PER_DAY - DAY_SHIFT  # 判断の日の開始（UTC 22時）の前の足まで履歴にする
    t, close = _hourly(24 * 40, start - 24 * 30 * HOUR, seed=7)
    end = int(t[-1])
    kw = dict(window=24, min_valid=20, hist_days=30, hist_min=24 * 10)
    tbl = build_vol_table(t, close, HOUR, end, **kw)
    decide = start + 5 * HOUR  # 判断の日の途中
    before = tbl.cell_at(np.array([decide]))
    # 判断の時刻より後の終値を大きく書き換える
    close2 = close.copy()
    idx = int((decide - t[0]) // HOUR)
    close2[idx + 1 :] *= 3.0
    tbl2 = build_vol_table(t, close2, HOUR, end, **kw)
    after = tbl2.cell_at(np.array([decide]))
    assert before == after


def test_閾値は判断の日の開始より後の足を使わない():
    start = 20 * MS_PER_DAY - DAY_SHIFT
    t, close = _hourly(24 * 40, start - 24 * 30 * HOUR, seed=9)
    end = int(t[-1])
    kw = dict(window=24, min_valid=20, hist_days=30, hist_min=24 * 10)
    tbl = build_vol_table(t, close, HOUR, end, **kw)
    day = int((start + DAY_SHIFT) // MS_PER_DAY)
    q1_before = tbl.thresholds_for_day(day)
    # 判断の日の開始以後の価格（履歴より後）だけを大きく変える
    close2 = close.copy()
    close2[t >= start] *= 5.0
    tbl2 = build_vol_table(t, close2, HOUR, end, **kw)
    q1_after = tbl2.thresholds_for_day(day)
    assert q1_before == q1_after


def test_将来の足を足しても削っても判断の区画は変わらない():
    start = 20 * MS_PER_DAY - DAY_SHIFT
    t, close = _hourly(24 * 40, start - 24 * 30 * HOUR, seed=11)
    decide = start + 9 * HOUR
    kw = dict(window=24, min_valid=20, hist_days=30, hist_min=24 * 10)
    full = build_vol_table(t, close, HOUR, int(t[-1]), **kw).cell_at(np.array([decide]))
    cut_idx = int((decide - t[0]) // HOUR) + 1
    short = build_vol_table(t[:cut_idx], close[:cut_idx], HOUR, int(t[cut_idx - 1]), **kw).cell_at(
        np.array([decide])
    )
    assert full == short


def test_履歴が足りない日は段階0になる():
    start = 5 * MS_PER_DAY - DAY_SHIFT
    t, close = _hourly(24 * 6, start, seed=3)  # 履歴が無い
    tbl = build_vol_table(
        t, close, HOUR, int(t[-1]), window=24, min_valid=20, hist_days=30, hist_min=24 * 10
    )
    _session, tier = tbl.cell_at(np.array([start + 12 * HOUR]))[0]
    assert tier == 0


def test_区画の選びは後半の値を変えても変わらない():
    split = {"fx": 100 * HOUR, "crypto": 100 * HOUR}
    pre = [_trade("USD_JPY", 10 * HOUR + 60, 20 * HOUR, 50.0) for _ in range(120)]
    pre2 = [_trade("BTC", 10 * HOUR + 60, 20 * HOUR, -5.0) for _ in range(120)]
    post = [_trade("USD_JPY", 200 * HOUR, 210 * HOUR, 1.0) for _ in range(30)]
    post_b = [_trade("BTC", 200 * HOUR, 210 * HOUR, -1.0) for _ in range(30)]

    def _rows(post_net: float):
        rows = []
        for tr in pre:
            rows.append(("fx", (1, 2), tr))
        for tr in pre2:
            rows.append(("crypto", (2, 3), tr))
        for tr in post:
            rows.append(("fx", (1, 2), _trade(tr.symbol, tr.entry_ms, tr.exit_ms, post_net)))
        for tr in post_b:
            rows.append(("crypto", (2, 3), _trade(tr.symbol, tr.entry_ms, tr.exit_ms, -post_net)))
        return rows

    a = select_session_vol_cells(_rows(1.0), split, min_n_pre=100)
    b = select_session_vol_cells(_rows(-999.0), split, min_n_pre=100)
    assert a["selected"] == b["selected"] == {("fx", 1, 2)}


def test_区画の選びは件数と費用の後の円の両方を見る():
    split = {"fx": 100 * HOUR, "crypto": 100 * HOUR}
    rows = [("fx", (1, 1), _trade("USD_JPY", 10 * HOUR, 20 * HOUR, -3.0)) for _ in range(150)]
    rows += [
        ("fx", (1, 2), _trade("USD_JPY", 10 * HOUR, 20 * HOUR, 3.0)) for _ in range(50)
    ]  # 件数不足
    rows += [
        ("fx", (1, 0), _trade("USD_JPY", 10 * HOUR, 20 * HOUR, 3.0)) for _ in range(150)
    ]  # 段階0は選ばない
    out = select_session_vol_cells(rows, split, min_n_pre=100)
    assert out["selected"] == set()


def test_取引の振り分けは版1と同じく決済が前半建値が後半でまたぐ取引は数える():
    split = {"fx": 100 * HOUR, "crypto": 100 * HOUR}
    rows = [
        ("fx", (1, 1), _trade("USD_JPY", 10 * HOUR, 50 * HOUR, 1.0)),  # 前半
        ("fx", (1, 1), _trade("USD_JPY", 150 * HOUR, 160 * HOUR, 1.0)),  # 後半
        ("fx", (1, 1), _trade("USD_JPY", 90 * HOUR, 110 * HOUR, 1.0)),  # またぐ
    ]
    out = select_session_vol_cells(rows, split, min_n_pre=1)
    assert out["straddle"]["fx"] == 1
    assert len(out["post"]) == 1
