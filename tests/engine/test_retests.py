# 再検定の部品のテスト: 未来を使わないこと、約定の探索、指標、選択の逐次性
import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from fx_trader.engine import retests as X  # noqa: E402


# Wilson下限は点推定より小さく、標本が増えると近づく
def test_wilson_lower():
    assert X.wilson_lower(80, 100) < 0.8 < 0.9
    assert X.wilson_lower(800, 1000) > X.wilson_lower(80, 100)


# 約定の探索は、指定時刻以降の最初の約定を返し、待ちが長ければ無効にする
def test_fill_waits_and_limits():
    tt, pp = np.array([10, 20, 100]), np.array([1.0, 2.0, 3.0])
    px, tf, ok = X._fill(tt, pp, np.array([5, 15, 21, 500]), maxwait=10)
    assert list(px[:2]) == [1.0, 2.0] and list(ok) == [True, True, False, False]


# 直近の標準偏差は当日を含めない(未来・当日を使わない)
def test_roll_std_excludes_current():
    a = np.zeros(20)
    a[10] = 100.0
    sd = X._roll_std(a, 5)
    assert sd[10] == 0.0 and sd[11] > 0


# 合図は、将来の価格を変えても過去の合図が変わらない
def test_signals_do_not_use_future():
    rng = np.random.default_rng(0)
    lead = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, 8000)))
    fol = lead * (1 + rng.normal(0, 1e-5, 8000))
    z1, _ = X.signals(lead, fol, 10)
    lead2 = lead.copy()
    lead2[6000:] *= 1.5
    z2, _ = X.signals(lead2, fol, 10)
    assert np.allclose(z1[:6000], z2[:6000], equal_nan=True)


# 流れの逐次選択は、評価日より後の損益を変えても、その日までの結果が変わらない
def test_walk_forward_is_causal():
    rng = np.random.default_rng(1)
    Xm = rng.normal(0.2, 1, (900, 12))
    choose = lambda st, W: X._equal(X._top(st["m0"], X._eligible(st), 3))  # noqa: E731
    a, _ = X.walk_forward(Xm, choose, 300)
    Y = Xm.copy()
    Y[700:] = rng.normal(5, 1, (200, 12))
    b, _ = X.walk_forward(Y, choose, 300)
    assert np.allclose(a[300:700], b[300:700])


# 反転した流れは費用を払う: cを増やすと、反転後の損益が減る
def test_flip_cost_applied():
    rng = np.random.default_rng(2)
    Xm = rng.normal(-1.0, 1, (900, 6))
    N = np.ones((900, 6)) * 2
    flip = lambda st, W: X._equal(X._eligible(st), np.where(st["t"] < -2, -1.0, 1.0))  # noqa: E731
    a, _ = X.walk_forward(Xm, flip, 300, N=N, c=0.0)
    b, _ = X.walk_forward(Xm, flip, 300, N=N, c=5.0)
    assert b[300:].mean() < a[300:].mean()


# メタラベルは、その日より前の取引だけで学習する(未来の損益を変えても過去の選択が変わらない)
def test_meta_label_causal():
    rng = np.random.default_rng(3)
    n = 3000
    t = 1_735_700_000 + np.sort(rng.integers(0, 60 * 86400, n))
    df = pd.DataFrame(
        {
            "t_in": t,
            "pnl": rng.normal(0.5, 5, n),
            "z": rng.uniform(3, 8, n),
            "r_bp": rng.uniform(1, 9, n),
            "vol10": rng.uniform(1, 50, n),
            "nt": rng.integers(0, 30, n),
            "hour": rng.integers(0, 24, n),
        }
    )
    k1 = X.meta_label(df)
    df2 = df.copy()
    cut = t[2000]
    df2.loc[df2.t_in >= cut, "pnl"] += 100
    k2 = X.meta_label(df2)
    assert set(k1.t_in[k1.t_in < cut - 86400]) == set(k2.t_in[k2.t_in < cut - 86400])


# 日指標は、日勝率・下限・最悪の日などを複数返す
def test_day_metrics_has_multiple_metrics():
    m = X.day_metrics(pd.Series([1.0, -2.0, 3.0, 4.0]), 8)
    for k in ("win", "win_lo", "sharpe", "sortino", "worst", "cvar5", "maxdd", "p"):
        assert k in m
    assert m["win"] == 0.75 and m["worst"] == -2.0
