# ruff: noqa: E501
# 新しい手法の測定部品のテスト: 合成データで既知の答えと一致することを確かめる
import numpy as np
import pandas as pd

from fx_trader.analysis.new_methods import (
    bh_fdr,
    compare_with,
    daily_stream,
    hold_trades,
    stream_metrics,
    walkforward_sign,
)


def test_hold_trades_non_overlap_and_delay():
    close = np.array([100, 100, 101, 102, 103, 104, 105, 106, 107.0])
    e, r = hold_trades(close, [0, 1, 3], [1, 1, -1], hold=2, delay=1)
    assert list(e) == [
        1,
        4,
    ]  # 位置1で入り3で出る。位置1の合図は建玉中なので捨て、位置3の合図で4に入る
    assert r[0] > 0 and r[1] < 0  # 買いは上昇で得、売りは上昇で損


def test_daily_stream_cost():
    ts = np.array([0, 3_600_000, 90_000_000], dtype=np.int64)
    df = daily_stream(ts, [10.0, 10.0, 5.0], 2.0, "s", "g")
    assert df["pnl_bp"].sum() == 10 + 10 + 5 - 6
    assert df["trades"].sum() == 3


def test_walkforward_sign_uses_only_past():
    day = np.repeat(np.arange(400), 2)
    grp = np.tile([0, 1], 400)
    rng = np.random.default_rng(0)
    ret = np.where(grp == 0, 5.0, -5.0) + rng.normal(0, 1, 800)
    s = walkforward_sign(grp, ret, day, lookback=100, t_min=2.0, retrain=50)
    assert (s[day < 100] == 0).all()  # 学習が足りない間は見送り
    assert (s[(day >= 100) & (grp == 0)] == 1).all() and (s[(day >= 100) & (grp == 1)] == -1).all()


def test_metrics_and_fdr_and_compare():
    d = np.arange(100)
    p = np.where(d % 4 == 0, -1.0, 1.0)
    m = stream_metrics(d, p)
    assert abs(m["win"] - 0.75) < 1e-9 and m["sharpe"] > 0
    q = bh_fdr([0.001, 0.5, 0.9])
    assert q[0] < 0.01 and q[2] <= 1.0
    a = pd.Series(p, index=d)
    c = compare_with(a, -a)
    assert abs(c["corr"] + 1) < 1e-9 and c["win_when_base_loses"] == 1.0
