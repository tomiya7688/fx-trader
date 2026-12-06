"""先物の指標の特徴のテスト。判断の時刻より後の行を使わないこと、仕込んだ関係を見つけること、置き換えで見つからないことを確かめる。"""

import numpy as np
import pandas as pd

from fx_trader.integration import metrics_features as mf

HOUR = 3_600_000
T0 = 1_767_225_600_000  # 2026-01-01 00:00 UTC


# {
#   "責務": {"synthetic_raw": "5分ごとの指標と8時間ごとの資金調達率の合成データを作る"},
#   "引数": {"hours": "時間の長さ", "seed": "乱数の種"},
#   "戻り値": ["(5分の指標の表, 資金調達率の表)"]
# }
def synthetic_raw(hours: int = 900, seed: int = 3):
    rng = np.random.default_rng(seed)
    n = hours * 12
    ms = T0 + np.arange(n) * 300_000
    oi = 1000 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    metrics = pd.DataFrame(
        {
            "create_ms": ms,
            "sum_open_interest": oi,
            "sum_toptrader_long_short_ratio": np.exp(rng.normal(0.3, 0.1, n)),
            "sum_taker_long_short_vol_ratio": np.exp(rng.normal(0, 0.2, n)),
        }
    )
    fund_ms = T0 + np.arange(hours // 8) * 8 * HOUR + 1
    funding = pd.DataFrame({"calc_ms": fund_ms, "rate": rng.normal(5e-5, 2e-5, len(fund_ms))})
    return metrics, funding


CFG = {"oi_hours": [1, 4, 24], "z_window": 720, "z_min": 300}


def test_features_ignore_rows_after_decision_time():
    metrics, funding = synthetic_raw()
    ts = np.array([T0 + 600 * HOUR + 17 * 60_000, T0 + 700 * HOUR + 5 * 60_000])
    base = mf.features_at(mf.feature_table(metrics, funding, CFG), ts)
    cut = ts[0]
    later = metrics["create_ms"].to_numpy() >= cut
    changed = metrics.copy()
    for c in changed.columns[1:]:
        changed.loc[later, c] = changed.loc[later, c] * 7.0
    moved = funding.copy()
    moved.loc[moved["calc_ms"] >= cut, "rate"] = 0.5
    got = mf.features_at(mf.feature_table(changed, moved, CFG), ts[:1])
    for name in base:
        assert np.isfinite(base[name][0])
        assert got[name][0] == base[name][0]


def test_missing_metrics_give_nan_not_filled():
    metrics, funding = synthetic_raw()
    # 判断の時刻の直前に3時間の欠け: 2時間より古い値は使わない
    gap = (metrics["create_ms"] >= T0 + 600 * HOUR) & (metrics["create_ms"] < T0 + 603 * HOUR)
    table = mf.feature_table(metrics[~gap], funding, CFG)
    got = mf.features_at(table, np.array([T0 + 603 * HOUR - 60_000, T0 + 610 * HOUR]))
    assert np.isnan(got["oi_1h"][0])
    assert np.isfinite(got["oi_1h"][1])


def test_symbol_map_covers_all_traded_symbols():
    traded = {"ADA", "ATOM", "BCH", "BTC", "DOGE", "DOT", "ETH", "LINK", "LTC", "SOL", "XRP"}
    assert {s: mf.binance_symbol(s) for s in traded} == {s: s + "USDT" for s in traded}


def test_cluster_slope_hand_calculation():
    x = np.array([-1.0, 1.0, -1.0, 1.0])
    y = np.array([0.0, 2.0, 0.0, 2.0])
    day = np.array([0, 0, 1, 1])
    out = mf.cluster_slope(y, x, day)
    assert out["slope"] == 1.0
    assert out["n"] == 4
    assert out["days"] == 2


def test_planted_signal_found_and_shift_placebo_finds_nothing():
    rng = np.random.default_rng(5)
    hours = 900
    metrics, funding = synthetic_raw(hours)
    table = mf.feature_table(metrics, funding, CFG)
    n = 4000
    ts = T0 + 400 * HOUR + np.sort(rng.integers(0, 450 * HOUR, n))
    ts = ts // HOUR * HOUR + HOUR + 60_000
    direction = rng.choice([-1.0, 1.0], n)
    feats = mf.features_at(table, ts)
    ok = np.isfinite(feats["taker_ratio"])
    gross = 6.0 * direction * np.nan_to_num(feats["taker_ratio"]) + rng.normal(0, 30, n)
    day = ts // (24 * HOUR)
    found = mf.cluster_slope(gross[ok], (direction * feats["taker_ratio"])[ok], day[ok])
    assert abs(found["slope"] - 6.0) < 2.0 and abs(found["t"]) > 4
    ts_stats = []
    for lag in (31, 47, 63, 80, 101):
        shifted = mf.shift_table(table, lag * 24)
        f = mf.features_at(shifted, ts)
        ok2 = np.isfinite(f["taker_ratio"])
        ts_stats.append(
            mf.cluster_slope(gross[ok2], (direction * f["taker_ratio"])[ok2], day[ok2])["t"]
        )
    assert max(abs(t) for t in ts_stats) < 3.5


def test_quantile_pick_follows_slope_sign():
    x = np.arange(10, dtype=float)
    assert mf.pick_extreme(x, x, 0.8, 1.0).tolist() == [False] * 8 + [True] * 2
    assert mf.pick_extreme(x, x, 0.8, -1.0).tolist() == [True] * 2 + [False] * 8
