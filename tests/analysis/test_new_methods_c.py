# ruff: noqa: E501
# 第2弾の測定部品のテスト: 合成データで既知の答えと一致することを確かめる
import numpy as np
import pytest

from fx_trader.analysis.new_methods_c import (
    cross_events,
    deflated_sharpe,
    dense_from_sparse,
    ffill,
    maker_trades,
    next_valid,
    rolling_mean,
    rolling_sum,
    sided_trades,
)


def test_dense_and_next_valid():
    a = dense_from_sparse([2, 5], [10.0, 20.0], 0, 8)
    assert np.isnan(a[0]) and a[2] == 10 and a[5] == 20
    idx, px = next_valid(a)
    assert idx[0] == 2 and px[0] == 10 and idx[3] == 5 and px[3] == 20
    assert px[6] != px[6]  # 以後に約定が無ければNaN


def test_sided_trades_pays_spread_and_no_overlap():
    n = 40
    buy = np.full(n, np.nan)
    sell = np.full(n, np.nan)
    buy[:] = 100.02  # 買い手主導の価格(売値)
    sell[:] = 99.98  # 売り手主導の価格(買値)
    bi, bp = next_valid(buy)
    si, sp = next_valid(sell)
    ent, pnl = sided_trades(
        np.array([1, 2, 20]), np.array([1.0, 1.0, -1.0]), bi, bp, si, sp, 5, 1, 3
    )
    # 買い: 売値100.02で入り、買値99.98で出る = スプレッド分だけ負(約-4bp)。位置2は建玉中で捨てる
    assert list(ent) == [2, 21]
    assert abs(pnl[0] - (99.98 / 100.02 - 1) * 1e4) < 1e-9
    # 売り: 買値99.98で売り、売値100.02で買い戻す = やはりスプレッド分の損
    assert pnl[1] < 0


def test_sided_trades_skips_when_no_trade_in_wait():
    buy = np.full(30, np.nan)
    sell = np.full(30, 100.0)
    bi, bp = next_valid(buy)
    si, sp = next_valid(sell)
    ent, _ = sided_trades(np.array([1]), np.array([1.0]), bi, bp, si, sp, 5, 1, 3)
    assert len(ent) == 0  # 買いの約定が無い


def test_maker_fills_only_when_price_trades_through():
    n = 60
    bid = np.full(n, 100.0)
    ask = np.full(n, 100.1)
    sell_min = np.full(n, np.nan)
    buy_max = np.full(n, np.nan)
    sell = np.full(n, 99.9)
    buy = np.full(n, 100.1)
    bi, bp = next_valid(buy)
    si, sp = next_valid(sell)
    # 指値100.0を割る約定(99.9)が3秒後に出る → 約定。出は売り手主導の99.9付近(指値より安い)
    sell_min[4] = 99.9
    ent, pnl = maker_trades(
        np.array([1]), np.array([1.0]), bid, ask, sell_min, buy_max, bi, bp, si, sp, 10, 10, 5
    )
    assert list(ent) == [4] and abs(pnl[0] - (99.9 / 100.0 - 1) * 1e4) < 1e-9
    # 指値ちょうどの約定(100.0)は、列の先頭でないので約定扱いにしない
    sell_min[:] = np.nan
    sell_min[4] = 100.0
    ent2, _ = maker_trades(
        np.array([1]), np.array([1.0]), bid, ask, sell_min, buy_max, bi, bp, si, sp, 10, 10, 5
    )
    assert len(ent2) == 0


def test_rolling_and_ffill_and_cross():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(rolling_mean(x, 2), [1, 1.5, 2.5, 3.5])
    assert np.allclose(rolling_sum(np.array([1, np.nan, 3.0]), 2), [1, 1, 3])
    y = ffill(np.array([np.nan, 1.0, np.nan, 2.0]))
    assert np.isnan(y[0]) and y[2] == 1.0 and y[3] == 2.0
    assert list(cross_events(np.array([0, 1, 1, 0, 1, 1, 1], dtype=bool))) == [1, 4]
    assert list(cross_events(np.array([0, 1, 1, 0, 1, 1, 1], dtype=bool), gap=5)) == [1]


def test_deflated_sharpe_decreases_with_trials():
    rng = np.random.default_rng(1)
    x = rng.normal(0.3, 1.0, 400)
    a = deflated_sharpe(x, 2, 0.001)
    b = deflated_sharpe(x, 1000, 0.001)
    assert b < a
    assert deflated_sharpe(np.zeros(3), 10, 0.01) != deflated_sharpe(
        np.zeros(3), 10, 0.01
    )  # 標本不足はNaN


def test_deflated_sharpe_single_trial_equals_psr_against_zero():
    # 試行が1つなら選択による割引は無い。基準のシャープは0なので、PSR(0)と一致するはず
    from fx_trader.analysis.inference_overfit import psr_from_returns

    rng = np.random.default_rng(2)
    x = rng.normal(0.3, 1.0, 300)
    assert deflated_sharpe(x, 1, 0.001) == pytest.approx(psr_from_returns(x, 0.0), rel=1e-9)
