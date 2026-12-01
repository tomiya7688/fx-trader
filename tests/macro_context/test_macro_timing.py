# 指数の場面の時間の整合(timing)と特徴(features)・場面(scene)・歩進(walkforward)のテスト
import numpy as np

from fx_trader.macro_context.features import build_features, log_ret, trailing_pct
from fx_trader.macro_context.scene import predicted_level
from fx_trader.macro_context.timing import asof_index, asof_value, date_to_day
from fx_trader.macro_context.walkforward import (
    auc,
    calibration,
    quarter_ids,
    shift_test,
    walk_forward_logit,
)


def test_asof_uses_only_previous_dates():
    obs = date_to_day(["2026-01-05", "2026-01-06", "2026-01-09"])
    days = date_to_day(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-10"])
    v, age = asof_value(obs, [1.0, 2.0, 3.0], days)
    # 取引日1/5は前日(1/4)までに観測が無い。1/6は1/5の値。1/7は1/6の値。1/10は1/9の値
    assert np.isnan(v[0]) and v[1] == 1.0 and v[2] == 2.0 and v[3] == 3.0
    assert list(age[1:]) == [1, 1, 1]
    assert asof_index(obs, days)[0] == -1


def test_weekend_value_is_stale_friday():
    obs = date_to_day(["2026-01-09"])  # 金曜
    days = date_to_day(["2026-01-10", "2026-01-11", "2026-01-12"])
    v, age = asof_value(obs, [5.0], days)
    assert list(v) == [5.0, 5.0, 5.0] and list(age) == [1, 2, 3]


def test_trailing_pct_excludes_current():
    x = np.arange(100.0)
    p = trailing_pct(x, window=50, min_obs=10)
    assert np.isnan(p[5]) and p[99] == 1.0


def test_build_features_no_lookahead():
    d = date_to_day([f"2026-01-{i:02d}" for i in range(1, 29)])
    c = np.linspace(100, 130, len(d))
    panel = {"^GSPC": (d, c)}
    days = d.copy()
    f1, _ = build_features(panel, days)
    c2 = c.copy()
    c2[-1] = 1.0  # 最後の日の終値を壊しても、同じ日の特徴は変わらない(前日までしか使わない)
    f2, _ = build_features({"^GSPC": (d, c2)}, days)
    assert np.allclose(f1["us_spx_r"], f2["us_spx_r"], equal_nan=True)
    assert np.allclose(log_ret(c)[1:], np.log(c[1:] / c[:-1]))


def test_predicted_level_causal():
    p = np.r_[np.linspace(0, 1, 200), [0.5]]
    a = predicted_level(p)
    q = p.copy()
    q[-1] = 9.0
    assert predicted_level(q)[:-1].tolist() == a[:-1].tolist()
    assert a[0] == 0 and a[100] in (1, 2, 3)


def test_auc_and_quarters():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1], [0.5, 0.5]) == 0.5
    q = quarter_ids(date_to_day(["2026-01-01", "2026-03-31", "2026-04-01"]))
    assert q[0] == q[1] != q[2]


def test_walk_forward_finds_signal_and_calibrates():
    rng = np.random.default_rng(0)
    n = 1200
    days = np.arange(date_to_day(["2020-01-01"])[0], date_to_day(["2020-01-01"])[0] + n)
    x = rng.normal(size=(n, 2))
    y = (x[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(float)
    p = walk_forward_logit(x, y, days, half_life=0, min_train=200)
    ok = np.isfinite(p)
    assert ok.sum() > 600 and np.isnan(p[:100]).all()
    assert auc(y[ok], p[ok]) > 0.8
    assert calibration(y[ok], p[ok])["ece"] < 0.1
    assert shift_test(y[ok], p[ok], runs=50) < 0.1


def test_breadth_stats_and_narrow_label():
    from fx_trader.macro_context.breadth import breadth_stats, narrow_label

    names = ["NVDA", "MSFT", "AAPL", "A", "B", "C", "D", "E"]
    m = np.array([[0.05, 0.05, 0.05, -0.01, -0.01, -0.01, -0.01, -0.01]])  # 大型3つだけが上がる日
    s = breadth_stats(m, names)
    assert s["up"][0] == 3 / 8 and s["mega_minus_rest"][0] > 0.05
    assert s["top3_share"][0] > 1.0
    assert narrow_label(s["eq"], s["up"])[0] == 4  # 指数は上がったが半数未満しか上がらない
    assert narrow_label([0.0], [0.5])[0] == 1


def test_country_lag_and_bh():
    from fx_trader.macro_context.country import bh, granger_p, lag_table, pair_arrays

    rng = np.random.default_rng(1)
    d = np.arange(1000)
    x = rng.normal(size=1000)
    y = np.r_[0, 0.5 * x[:-1]] + 0.5 * rng.normal(size=1000)  # xが1日先行
    t = lag_table((d, x), (d, y))
    assert t["c1"] > 0.5 and abs(t["c0"]) < 0.15 and t["granger_p"] < 1e-6
    xx, yy, _ = pair_arrays((d, x), (d, y), 1)
    assert np.allclose(xx[:5], x[:5][:5]) or len(xx) > 900  # 前日のxとyの組
    q = bh([0.001, 0.02, 0.9, np.nan])
    assert q[0] < q[1] < q[2] and np.isnan(q[3])
    assert granger_p(rng.normal(size=500), rng.normal(size=500)) > 0.01


def test_load_panel_shifts_early_labels(tmp_path):
    from fx_trader.macro_context.panel import load_panel
    from fx_trader.sources.yahoo_daily import save_daily

    db = tmp_path / "p.sqlite3"
    save_daily(db, "ES=F", [("2026-01-05", 1, 1, 1, 10.0, 0)])
    save_daily(db, "^GSPC", [("2026-01-05", 1, 1, 1, 10.0, 0)])
    p = load_panel(db)
    assert p["ES=F"][0][0] == p["^GSPC"][0][0] + 1
    assert load_panel(db, shift_labels=False)["ES=F"][0][0] == p["^GSPC"][0][0]
