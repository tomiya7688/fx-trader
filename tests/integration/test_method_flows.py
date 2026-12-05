# ruff: noqa: E501
# method_flows(未流れ化の手法を日損益の流れにする部品)のテスト
import sqlite3

import numpy as np

from fx_trader.integration.method_flows import (
    bucket_forecast,
    cost_rt,
    forward_ret_bp,
    hourly_to_stream,
    hysteresis_position,
    load_hourly,
    position_pnl,
    ridge_walk_forward,
    tech_positions,
    trailing_top_mask,
)

HOUR = 3_600_000


def test_cost_rt_known_symbols():
    assert cost_rt("BTC") == 2.7
    assert cost_rt("SOL") == 11.1  # スプレッド5.1+片道3bp×2
    assert cost_rt("USD_JPY") == 1.0


def test_position_pnl_charges_half_cost_per_change():
    pos = np.array([0.0, 1.0, 1.0, -1.0])
    ret = np.array([10.0, 10.0, 10.0, 10.0])
    pnl, ntr = position_pnl(pos, ret, 2.0)
    # 建て(0->1)で1bp、持ち越しは費用なし、反転(1->-1)で2bp
    assert np.allclose(pnl, [0.0, 10.0 - 1.0, 10.0, -10.0 - 2.0])
    assert ntr.tolist() == [0.0, 1.0, 0.0, 1.0]


def test_position_pnl_nan_return_forces_flat():
    pnl, ntr = position_pnl([1.0, 1.0], [np.nan, 5.0], 2.0)
    assert np.isfinite(pnl).all()
    assert ntr[1] == 1.0  # nanの時刻は持てず、次の時刻で建て直す


def test_forward_ret_bp_uses_next_price_only():
    r = forward_ret_bp(np.array([100.0, 101.0, 99.99]))
    assert np.isclose(r[0], 100.0)
    assert np.isnan(r[-1])


def test_tech_positions_are_causal():
    rng = np.random.default_rng(0)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 600)))
    for kind, w in (
        ("mom", 6),
        ("rev", 6),
        ("donchian", 24),
        ("rsi", 14),
        ("boll", 24),
        ("macross", 6),
        ("lowvol_rev", 6),
    ):
        full = tech_positions(p, kind, w)
        cut = tech_positions(p[:400], kind, w)
        assert np.allclose(full[:400], cut, equal_nan=True), (
            kind
        )  # 後ろの価格を足しても過去のポジションは変わらない


def test_hysteresis_enters_and_exits():
    z = np.array([0.0, 2.5, 1.0, 0.2, -2.5, -1.0, 0.1])
    assert hysteresis_position(z, 2.0, 0.5).tolist() == [0.0, -1.0, -1.0, 0.0, 1.0, 1.0, 0.0]


def test_bucket_forecast_excludes_current_value():
    ret = np.array([5.0] * 40 + [1000.0])
    b = np.zeros(41, dtype=int)
    f = bucket_forecast(ret, b, 10.0)
    assert np.isclose(f[40], 5.0)  # 最後の1000は予想に入らない


def test_ridge_walk_forward_does_not_use_future_quarter():
    n = 24 * 400
    ts = 1_640_995_200_000 + np.arange(n) * HOUR
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2))
    y = 3.0 * X[:, 0] + rng.normal(size=n)
    p1 = ridge_walk_forward(X, y, ts, 1, 24 * 90, min_train=500)
    y2 = y.copy()
    y2[-24 * 30 :] = 1e6  # 最後の30日の答えを壊しても、それより前の予想は変わらない
    p2 = ridge_walk_forward(X, y2, ts, 1, 24 * 90, min_train=500)
    k = n - 24 * 120
    assert np.allclose(p1[:k], p2[:k], equal_nan=True)
    ok = np.isfinite(p1)
    assert ok.any()
    assert np.corrcoef(p1[ok], y[ok])[0, 1] > 0.5


def test_trailing_top_mask_uses_past_only():
    pred = np.concatenate([np.ones(400), [1e9]])
    m = trailing_top_mask(pred, 0.2, window=300)
    assert m[-1]  # 直前の窓より大きいので上位
    assert not np.isnan(m).any()


def test_hourly_to_stream_groups_by_jst_7am_day():
    # 2025-01-01 22:00 UTC(=1/2 7:00 JST)から翌日の取引日に入る
    t0 = 1_735_768_800_000  # 2025-01-01 22:00 UTC
    ts = np.array([t0 - HOUR, t0, t0 + HOUR])
    s = hourly_to_stream(
        "a",
        "g",
        ts,
        np.array([1.0, 2.0, 4.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([True, True, False]),
    )
    assert s.pnl_bp.tolist() == [1.0, 2.0]
    assert s.days[1] - s.days[0] == 1
    assert hourly_to_stream("a", "g", ts, np.zeros(3), np.zeros(3), np.zeros(3, dtype=bool)) is None


# {
#   "責務": {"test_load_hourly_without_bars_returns_empty": "足のない銘柄は空の格子を返す検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_load_hourly_without_bars_returns_empty():
    con = sqlite3.connect(":memory:")
    con.execute("create table bars(source, symbol, timeframe, price_type, start_ms, close)")
    out = load_hourly(con, "fxcm", "NZD_JPY", ("bid", "ask"), 0)
    assert out.empty and list(out.columns) == ["sig", "ent"]


# {
#   "責務": {"test_load_hourly_ignores_bars_from_upper_bound":
#     "上限の時刻以後の足を読まないことの検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_load_hourly_ignores_bars_from_upper_bound():
    con = sqlite3.connect(":memory:")
    con.execute("create table bars(source, symbol, timeframe, price_type, start_ms, close)")
    for k in range(5):
        con.execute(
            "insert into bars values ('gmo_crypto', 'BTC_JPY', '1m', 'trade', ?, ?)",
            (k * HOUR, 100.0 + k),
        )
    out = load_hourly(con, "gmo_crypto", "BTC_JPY", ("trade",), 0, until_ms=2 * HOUR + 60_000)
    assert out.index.max() == 2 * HOUR
    assert out.ent.iloc[-1] == 102.0
