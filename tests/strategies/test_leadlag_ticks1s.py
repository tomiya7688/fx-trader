# 1秒集計の先行遅行の部品のテスト: 読み込み、合図、入り・出の再現、費用、日の集計
import numpy as np
import pytest

from fx_trader.strategies.leadlag_ticks1s import (
    apply_cost,
    daily_pnl,
    equal_weight,
    leader_series,
    load_grid,
    month_range,
    next_index,
    simulate_grid,
    trading_day_of,
    win_stats,
    window_signal,
)

N = 6000


def _gmo(n=N, follow_at=None, jump=0.002, base=100.0):
    """GMOの1秒集計を作る。followの秒から価格がjump分上がる。毎秒、買いと売りの約定がある"""
    px = np.full(n, base)
    if follow_at is not None:
        px[follow_at:] = base * (1 + jump)
    return {
        "buy_first": px * 1.0001, "buy_n": np.ones(n), "sell_first": px * 0.9999, "sell_n": np.ones(n),
    }  # fmt: skip


def _leader(n=N, jump_at=4000, jump=0.002, seed=0):
    rng = np.random.default_rng(seed)
    lp = np.cumsum(rng.normal(0, 1e-5, n))
    lp[jump_at:] += jump
    return {
        "last": 100.0 * np.exp(lp),
        "buy_qty": np.ones(n),
        "sell_qty": np.ones(n),
        "n": np.ones(n),
    }


def test_month_range_and_trading_day():
    a, b = month_range("2025-02")
    assert b - a == 28 * 86400
    assert month_range("2025-12")[1] - month_range("2025-12")[0] == 31 * 86400
    # 日本時間7:00(UTC 22:00)で取引日が変わる
    t = month_range("2025-06")[0]
    assert trading_day_of(t + 22 * 3600 - 1) + 1 == trading_day_of(t + 22 * 3600)


def test_load_grid_places_seconds_and_marks_missing(tmp_path):
    d = tmp_path / "bn_X"
    d.mkdir()
    a, b = month_range("2025-03")
    t = np.array([a + 5, a + 7])
    np.savez(d / "2025-03.npz", t=t, last=np.array([1.0, 2.0]), buy_qty=np.array([3.0, 4.0]),
             sell_qty=np.array([0.0, 1.0]), n=np.array([1, 2], dtype=np.int32))  # fmt: skip
    g = load_grid(tmp_path, "bn_X", a, a + 10, ("last", "buy_qty", "n"))
    assert g["last"][5] == 1.0 and g["last"][7] == 2.0 and np.isnan(g["last"][6])
    assert g["buy_qty"][6] == 0 and g["n"][7] == 2
    assert load_grid(tmp_path, "bn_none", a, a + 10, ("last",)) is None


def test_window_signal_fires_on_jump_only_after_warmup():
    lead = _leader()
    sig, z, sd = window_signal(leader_series(lead, "jump"), 10, 3.0)
    assert sig[:3000].sum() == 0  # 標準偏差が測れる前は合図なし
    assert (sig[4000:4012] == 1).any()  # 上への急な動き
    assert np.all(z[np.flatnonzero(sig)] > 3.0)


def test_flow_series_is_cumulative_net_quantity():
    g = {"buy_qty": np.array([2.0, 0.0, 1.0]), "sell_qty": np.array([0.0, 1.0, 0.0])}
    assert leader_series(g, "flow").tolist() == [2.0, 1.0, 2.0]


def test_next_index():
    n = np.array([0, 0, 1, 0, 1])
    nxt = next_index(n)
    assert nxt[:5].tolist()[:3] == [2, 2, 2] and nxt[3] == 4 and nxt[4] == 4


def test_simulate_buys_at_buy_side_and_exits_at_sell_side_after_hold():
    n = N
    sig = np.zeros(n, np.int8)
    sig[4000] = 1
    gmo = _gmo(n, follow_at=4003)  # 3秒遅れてGMOが上がる
    tr = simulate_grid(sig, gmo, lag=3, hold=30, i0=0, i1=n)
    assert len(tr["gross"]) == 1
    assert tr["entry"][0] == 4003 and tr["exit"][0] == 4033
    expect = (
        np.log(100.2 * 0.9999 / (100.2 * 1.0001)) * 1e4
    )  # 入りは買い側、出は売り側(スプレッドを払う)
    assert tr["gross"][0] == pytest.approx(expect, rel=1e-6)
    # 遅れ1秒だと、まだ上がる前の価格で入る
    tr1 = simulate_grid(sig, gmo, lag=1, hold=30, i0=0, i1=n)
    assert tr1["entry"][0] == 4001 and tr1["gross"][0] > 0


def test_simulate_sell_signal_and_overlap_and_missing_fill():
    n = N
    sig = np.zeros(n, np.int8)
    sig[1000] = -1
    sig[1010] = -1  # hold+lag+5 の間なので無視
    sig[1100] = -1
    gmo = _gmo(n)
    tr = simulate_grid(sig, gmo, lag=1, hold=30, i0=0, i1=n)
    assert tr["sig"].tolist() == [1000, 1100] and (tr["dir"] == -1).all()
    # 入りたい側の約定が5秒以内に無ければ見送る
    gmo2 = _gmo(n)
    gmo2["sell_n"][1001:1010] = 0
    # 見送った合図は『前の取引』にならないので、次の合図(1010)が入れる
    assert simulate_grid(sig, gmo2, 1, 30, 0, n)["sig"].tolist() == [1010, 1100]
    # 合図を受ける範囲の外は使わない
    assert len(simulate_grid(sig, gmo, 1, 30, 1050, n)["gross"]) == 1


def test_apply_cost_fee_and_spread_share():
    g = np.array([10.0, 2.0])
    assert apply_cost(g, 3.0, 5.0, 0.0).tolist() == [4.0, -4.0]  # 往復手数料6bp
    assert apply_cost(g, 0.0, 5.0, 0.5).tolist() == [7.5, -0.5]
    assert apply_cost(g, 0.0, 5.0, 1.0).tolist() == [5.0, -3.0]


def test_daily_pnl_groups_by_day():
    d, p, n = daily_pnl(np.array([5, 5, 7]), np.array([1.0, 2.0, -1.0]))
    assert d.tolist() == [5, 7] and p.tolist() == [3.0, -1.0] and n.tolist() == [2, 1]
    assert daily_pnl(np.array([], dtype=int), np.array([]))[0].size == 0


def test_win_stats_active_and_calendar_denominators():
    m = win_stats([1.0, 2.0, -1.0, 3.0], n_cal=8)
    assert m["days"] == 4 and m["wins"] == 3 and m["win"] == 0.75
    assert m["cal_win"] == 3 / 8 and m["cal_lo"] < m["lo"]  # 欠けを分母に入れると下限は下がる
    assert win_stats([], 5) == {"days": 0}


def test_equal_weight_ignores_inactive_streams():
    panel = np.array([[1.0, np.nan], [np.nan, np.nan], [2.0, 4.0]])
    ew = equal_weight(panel)
    assert ew[0] == 1.0 and np.isnan(ew[1]) and ew[2] == 3.0
