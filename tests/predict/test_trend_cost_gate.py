"""費用の門（版2）の部品のテスト。

確かめること:
- 判断時点 t の期待の値幅は、t より後の足（open[t+1] 以降、close[t+1] 以降）を書き換えても変わらない
- 期待の値幅の参照が min_ref 件未満の時は見積もりが無く、建てない
- 門の余白が 0 以下（費用以上の期待）の時は建てない。余白が正の時は門なしと同じ取引になる
- 帰無（ずらした取引）は件数を保ち、向きと保有を元の取引と同じにする
"""

from __future__ import annotations

import numpy as np

from fx_trader.predict.trend_duration import TrendConfig, direction_and_age
from fx_trader.predict.trend_trade import (
    expected_bp_table,
    shifted_trades,
    simulate_symbol,
)

CFG = TrendConfig(lag=3, scale_window=10, horizon=5, rho=0.5, band=0.25, min_ref=2, cap=100)
HOUR = 3_600_000


def _series(seed: int, n: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.002, n) + np.sin(np.arange(n) / 25.0) * 0.003
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1])) * np.exp(rng.normal(0, 0.0005, n))
    t_ms = np.arange(n, dtype=np.int64) * HOUR
    return open_, close, t_ms


# {
#   "責務": {"test_expected_ignores_future_bars": "t より後を変えても期待は変わらない"},
#   "処理": ["元の系列で期待を出す", "t0 より後を書き換えて、t0 までが同じか確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_expected_ignores_future_bars() -> None:
    open_a, close_a, t_a = _series(1)
    open_b, close_b, t_b = _series(1)
    t0 = 200
    # open[t0+1] から後、close[t0+1] から後を全く別の値に書き換える
    open_b[t0 + 1 :] = open_b[t0 + 1 :] * 3.0 + 7.0
    close_b[t0 + 1 :] = close_b[t0 + 1 :] * 0.5 + 11.0

    dir_a, age_a = direction_and_age(close_a, CFG)
    dir_b, age_b = direction_and_age(close_b, CFG)
    a = expected_bp_table(
        {"S": close_a}, {"S": open_a}, {"S": t_a}, {"S": dir_a}, {"S": age_a}, CFG
    )
    b = expected_bp_table(
        {"S": close_b}, {"S": open_b}, {"S": t_b}, {"S": dir_b}, {"S": age_b}, CFG
    )

    assert np.array_equal(dir_a[: t0 + 1], dir_b[: t0 + 1])
    assert np.array_equal(age_a[: t0 + 1], age_b[: t0 + 1])
    np.testing.assert_array_equal(a["S"][: t0 + 1], b["S"][: t0 + 1])


# {
#   "責務": {"test_expected_nan_below_min_ref": "参照が min_ref 件未満なら見積もりを NaN にする"},
#   "処理": ["min_ref を非常に大きくした設定で見積もりを出し、有限の値が無いことを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_expected_nan_below_min_ref() -> None:
    open_, close, t_ms = _series(2)
    d, age = direction_and_age(close, CFG)
    big = TrendConfig(lag=3, scale_window=10, horizon=5, rho=0.5, band=0.25, min_ref=10**9, cap=100)
    out = expected_bp_table({"S": close}, {"S": open_}, {"S": t_ms}, {"S": d}, {"S": age}, big)
    assert not np.isfinite(out["S"]).any()


# {
#   "責務": {"test_gate_blocks_when_margin_not_positive": "余白が0以下なら建てない"},
#   "処理": [
#     "余白を全て0にすると取引が無い",
#     "余白を全て正にすると、門なしの取引と同じ列になる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_gate_blocks_when_margin_not_positive() -> None:
    open_, close, t_ms = _series(3)
    d, age = direction_and_age(close, CFG)
    hold = np.where(d != 0, np.maximum(age, 1).astype(float), np.nan)
    limit = len(close)
    plain = simulate_symbol("S", open_, t_ms, d, hold, limit=limit, notional=1000.0)
    assert plain  # 比較の前提: 門なしで取引がある

    zero = np.zeros(len(close))
    assert (
        simulate_symbol("S", open_, t_ms, d, hold, limit=limit, notional=1000.0, margin_bp=zero)
        == []
    )

    pos = np.ones(len(close))
    gated = simulate_symbol("S", open_, t_ms, d, hold, limit=limit, notional=1000.0, margin_bp=pos)
    assert [(x.entry, x.exit) for x in gated] == [(x.entry, x.exit) for x in plain]


# {
#   "責務": {"test_shifted_trades_keep_count_and_shape": "ずらしても件数と向き・保有を保つ"},
#   "処理": ["期間内のずらし幅で件数・向き・保有を確かめる", "期間外は落ちた数を数える"],
#   "引数": [],
#   "戻り値": []
# }
def test_shifted_trades_keep_count_and_shape() -> None:
    open_, close, t_ms = _series(4, n=600)
    d, age = direction_and_age(close, CFG)
    hold = np.where(d != 0, np.maximum(age, 1).astype(float), np.nan)
    limit = 300
    base = simulate_symbol("S", open_, t_ms, d, hold, limit=limit, notional=1000.0)
    assert base
    moved, dropped = shifted_trades(base, open_, t_ms, shift=10, limit=limit + 10)
    assert len(moved) + dropped == len(base)
    assert dropped == 0
    for a, b in zip(base, moved, strict=True):
        assert (a.side, a.hold) == (b.side, b.hold)
        assert b.entry == a.entry + 10 and b.exit == a.exit + 10
    moved2, dropped2 = shifted_trades(base, open_, t_ms, shift=10, limit=base[-1].exit + 5)
    assert dropped2 >= 1 and len(moved2) + dropped2 == len(base)
