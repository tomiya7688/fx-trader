# ruff: noqa: E501
import numpy as np
import pytest

from fx_trader.analysis import leadlag_estimators as ll


def simulate(rho=0.6, lag=0.0, t_end=3600.0, rate_x=5.0, rate_y=2.0, seed=0, noise=0.0):
    """細かい格子(0.01秒)で2つのブラウン運動を作り、ポアソンの時刻で別々に標本化する。Yは X を lag 秒遅らせたもの"""
    rng = np.random.default_rng(seed)
    dt = 0.01
    n = int((t_end + 120) / dt)
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    wx = np.cumsum(z1) * np.sqrt(dt)
    wy_idx = np.cumsum(rho * z1 + np.sqrt(1 - rho**2) * z2) * np.sqrt(dt)
    shift = int(round(lag / dt))
    wy = np.r_[np.zeros(shift), wx[: n - shift]] if lag else wy_idx
    if lag and rho < 1:
        wy = wy + (np.cumsum(z2) * np.sqrt(dt) * np.sqrt(1 - rho**2) * 0.3 if rho < 1 else 0)
    tx = np.sort(rng.uniform(60, t_end + 60, int(rate_x * t_end)))
    ty = np.sort(rng.uniform(60, t_end + 60, int(rate_y * t_end)))
    px = wx[(tx / dt).astype(int)]
    py = wy[(ty / dt).astype(int)] + rng.normal(0, noise, len(ty))
    return tx, px, ty, py, wx, wy_idx


def test_hy_unbiased_while_previous_tick_attenuates():
    tx, x, ty, y, *_ = simulate(rho=0.6, seed=1)
    hy = ll.hy_correlation(tx, x, ty, y)
    assert hy == pytest.approx(0.6, abs=0.06)
    e = ll.epps_curve(tx, x, ty, y, (1, 5, 60))
    assert e["corr"][0] < hy - 0.1  # 短い間隔ほど相関が下がる(Epps効果)
    assert e["corr"][2] == pytest.approx(0.6, abs=0.1)
    assert e["hy"] == pytest.approx(hy)


def test_hy_matches_bruteforce():
    rng = np.random.default_rng(2)
    tx, ty = np.sort(rng.uniform(0, 50, 40)), np.sort(rng.uniform(0, 50, 25))
    x, y = np.cumsum(rng.normal(size=40)), np.cumsum(rng.normal(size=25))
    for lag in (0.0, 1.5, -2.0):
        tt, xx = ll.dedupe_ticks(tx, x)
        ss, yy = ll.dedupe_ticks(ty - lag, y)
        bf = 0.0
        for i in range(len(tt) - 1):
            for j in range(len(ss) - 1):
                if tt[i] < ss[j + 1] and ss[j] < tt[i + 1]:
                    bf += (xx[i + 1] - xx[i]) * (yy[j + 1] - yy[j])
        assert ll.hy_covariance(tx, x, ty, y, lag) == pytest.approx(bf)
    # 外側の系列を入れ替えても同じ値
    assert ll.hy_covariance(ty, y, tx, x, 0.0) == pytest.approx(ll.hy_covariance(tx, x, ty, y, 0.0))


def test_estimate_lead_lag_recovers_delay():
    tx, x, ty, y, *_ = simulate(rho=1.0, lag=1.3, seed=3, noise=0.0, t_end=7200)
    r = ll.estimate_lead_lag(tx, x, ty, y, n_boot=100)
    assert r["best_lag"] == pytest.approx(1.3, abs=0.25)
    assert r["lag_ci"][0] <= 1.3 <= r["lag_ci"][1] + 0.3
    assert r["best_corr"] > r["corr0"] + 0.2
    assert r["cum_share"][-1] == pytest.approx(1.0)
    # 逆向き(YがXに先行)は、遅れが負に出る
    r2 = ll.estimate_lead_lag(ty, y, tx, x, n_boot=50)
    assert r2["best_lag"] < -0.5
