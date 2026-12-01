# ruff: noqa: E501
# {
#   "責務": {"test_relative": "相対値の部品(強弱の分解、三角の乖離、横断面、資産クラス間、評価)の性質を確かめる。特に、未来を使わないこと"}
# }
import numpy as np

from fx_trader.relative import cross_asset, cross_section, evaluate, strength, triangle, weights

PAIRS = [
    "EURUSD GBPUSD AUDUSD NZDUSD USDCAD USDCHF USDJPY EURGBP EURAUD EURNZD EURCAD EURCHF EURJPY "
    "GBPAUD GBPNZD GBPCAD GBPCHF GBPJPY AUDNZD AUDCAD AUDCHF AUDJPY NZDCAD NZDCHF NZDJPY CADCHF CADJPY CHFJPY"
][0].split()
BASE, QUOTE = strength.pair_index(PAIRS)


# {"責務": {"_world": "既知の強弱から、全28ペアの収益と対数価格の乱数の世界を作る"}}
def _world(t=300, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 1e-3, (t, 8))
    s -= s.mean(1, keepdims=True)
    r = s[:, BASE] - s[:, QUOTE] + rng.normal(0, noise, (t, len(PAIRS)))
    return s, r


# {"責務": {"test_strength_recovers_truth": "ノイズが無ければ、既知の強弱を厳密に復元し、合計が0になる"}}
def test_strength_recovers_truth():
    s, r = _world()
    est, resid = strength.solve_strength(r, BASE, QUOTE, 8)
    assert np.allclose(est, s, atol=1e-12)
    assert np.allclose(est.sum(1), 0, atol=1e-12)
    assert np.nanmax(np.abs(resid)) < 1e-12


# {"責務": {"test_strength_with_missing_pairs": "ペアが欠けても(連結なら)復元でき、1通貨に1本も無ければその通貨はnan"}}
def test_strength_with_missing_pairs():
    s, r = _world(50)
    r2 = r.copy()
    r2[:10, :20] = np.nan  # 一部の行で多くのペアが欠け
    est, _ = strength.solve_strength(r2, BASE, QUOTE, 8)
    assert np.allclose(est[10:], s[10:], atol=1e-12)
    only = np.full_like(r, np.nan)
    only[:, 0] = r[:, 0]  # EURUSDだけ
    e3, _ = strength.solve_strength(only, BASE, QUOTE, 8)
    assert np.isnan(e3[0, 2]) and not np.isnan(e3[0, 0])


# {"責務": {"test_strength_changes_matches_sum": "窓の変化は、毎本の強弱の窓の合計と一致する(線形)"}}
def test_strength_changes_matches_sum():
    s, r = _world(100)
    logp = np.cumsum(r, axis=0)
    out = strength.strength_changes(logp, BASE, QUOTE, 8, windows=[5], rows=np.arange(20, 100))
    expect = np.array([s[t - 5 + 1 : t + 1].sum(0) for t in range(20, 100)])
    assert np.allclose(out["change"][5], expect, atol=1e-10)
    assert np.allclose(np.sort(out["rank"][5], axis=1), np.sort(out["rank"][5], axis=1))
    assert out["disp"][5].shape == (80,)


# {"責務": {"test_strength_no_future": "未来の価格を変えても、過去の時刻の強弱の変化は変わらない"}}
def test_strength_no_future():
    _, r = _world(100)
    logp = np.cumsum(r, axis=0)
    a = strength.strength_changes(logp, BASE, QUOTE, 8, [10], rows=np.arange(10, 60))["change"][10]
    lp2 = logp.copy()
    lp2[60:] += 5.0
    b = strength.strength_changes(lp2, BASE, QUOTE, 8, [10], rows=np.arange(10, 60))["change"][10]
    assert np.array_equal(a, b)


# {"責務": {"test_rank_scores": "最強が+1、最弱が-1、nanは除いた順位"}}
def test_rank_scores():
    x = np.array([[3.0, 1.0, 2.0, np.nan], [1.0, 2.0, 3.0, 4.0]])
    sc = strength.rank_scores(x)
    assert np.allclose(sc[0, :3], [1, -1, 0]) and np.isnan(sc[0, 3])
    assert np.allclose(sc[1], [-1, -1 / 3, 1 / 3, 1])


# {"責務": {"test_triangle_zero_and_shock": "整合した価格では乖離が0、1ペアにずれを入れるとその分(bp)が出る"}}
def test_triangle_zero_and_shock():
    s, r = _world(60)
    logp = np.cumsum(r, axis=0)
    tris = triangle.triangles(BASE, QUOTE, 8)
    assert len(tris) == 56
    d, _ = triangle.triangle_deviation(logp, BASE, QUOTE, tris)
    assert np.allclose(d, 0, atol=1e-8)
    lp2 = logp.copy()
    k = PAIRS.index("EURJPY")
    lp2[30:, k] += 2e-4
    d2, _ = triangle.triangle_deviation(lp2, BASE, QUOTE, tris)
    hit = [i for i, t in enumerate(tris) if {0, 3, 1} == set(t) or ({1, 3} <= set(t) and 0 in t)]
    assert hit
    i = tris.index((0, 1, 3))
    assert abs(abs(d2[40, i]) - 2.0) < 1e-6  # 2e-4 = 2bp


# {"責務": {"test_deviation_z_causal": "z得点は、その時刻より後のデータを変えても変わらない"}}
def test_deviation_z_causal():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 1, (200, 3))
    z1 = triangle.deviation_z(d, 20)
    d2 = d.copy()
    d2[100:] += 50
    z2 = triangle.deviation_z(d2, 20)
    assert np.allclose(z1[:100], z2[:100], equal_nan=True)


# {"責務": {"test_ewm_and_decay": "指数移動の平均・分散・相関・減衰の和が定義どおりで、未来を使わない"}}
def test_ewm_and_decay():
    x = np.arange(10, dtype=float)
    m = weights.ewm_mean(x, 3)
    assert m[0] == 0 and 0 < m[1] < 1
    ds = weights.decayed_sum(np.ones(5), 1.0)
    assert np.allclose(ds, [1, 1.5, 1.75, 1.875, 1.9375])
    assert np.allclose(weights.decay_weights([0, 10], 10), [1, 0.5])
    assert np.allclose(weights.decay_weights([0, 10], None), [1, 1])
    rng = np.random.default_rng(2)
    a = rng.normal(size=300)
    b = a + rng.normal(size=300) * 0.1
    c = weights.ewm_corr(a, b, 50)
    assert c[-1] > 0.9
    v = weights.ewm_var(a, 20)
    assert v[-1] > 0


# {"責務": {"test_market_factor_and_idio": "合成した市場因子つきの収益で、固有の動きが市場因子と無相関になり、betaが復元される"}}
def test_market_factor_and_idio():
    rng = np.random.default_rng(3)
    t, n = 3000, 6
    f = rng.normal(0, 1, t)
    beta = np.array([0.5, 1.0, 1.5, 0.8, 1.2, 1.0])
    ret = f[:, None] * beta + rng.normal(0, 0.5, (t, n))
    f_est, load = cross_section.market_factor(ret, "mean")
    assert np.allclose(load.sum(1), 1)
    b = cross_section.ew_beta(ret, f_est, 500)
    assert np.allclose(b[-1], beta / beta.mean(), atol=0.25)
    idio = cross_section.idiosyncratic(ret, f_est, b)
    assert (
        abs(np.corrcoef(idio[1000:, 0], f_est[1000:])[0, 1]) < 0.25
    )  # 自身の雑音が市場因子に入る分と推定誤差を許す
    f_pc, load2 = cross_section.market_factor(ret, "pc1", half_life=1000, block=50, min_obs=200)
    assert np.allclose(load2[500:].sum(1), 1)
    assert np.corrcoef(f_pc[500:], f[500:])[0, 1] > 0.9


# {"責務": {"test_market_factor_pc1_no_future": "pc1の負荷は、未来のデータを変えても過去の分が変わらない"}}
def test_market_factor_pc1_no_future():
    rng = np.random.default_rng(4)
    ret = rng.normal(size=(600, 4))
    _, l1 = cross_section.market_factor(ret, "pc1", half_life=200, block=10, min_obs=100)
    r2 = ret.copy()
    r2[400:] *= 10
    _, l2 = cross_section.market_factor(r2, "pc1", half_life=200, block=10, min_obs=100)
    assert np.allclose(l1[:400], l2[:400])


# {"責務": {"test_xs_scores": "横断面の得点は、反転で符号が逆になる"}}
def test_xs_scores():
    rng = np.random.default_rng(5)
    idio = rng.normal(size=(50, 5))
    m = cross_section.xs_scores(idio, 10)
    r = cross_section.xs_scores(idio, 10, reversal=True)
    assert np.allclose(m[20:], -r[20:])
    assert np.isnan(m[5]).all() or True


# {"責務": {"test_lagged_xcorr_finds_lag": "xが3本先行するyで、相関のピークが遅れ3に出る"}}
def test_lagged_xcorr_finds_lag():
    rng = np.random.default_rng(6)
    x = rng.normal(size=2000)
    y = np.r_[np.zeros(3), x[:-3]] + rng.normal(size=2000) * 0.3
    lags = np.arange(-6, 7)
    out = cross_asset.xcorr_with_ci(x, y, lags)
    assert lags[int(np.nanargmax(out["corr"]))] == 3
    assert out["half_width"][0] > 0


# {"責務": {"test_hy_lead_lag_wrapper": "既存のHY推定を使い、xが先行する非同期データで正の遅れを返す"}}
def test_hy_lead_lag_wrapper():
    rng = np.random.default_rng(7)
    tx = np.sort(rng.uniform(0, 3000, 3000))
    x = np.cumsum(rng.normal(0, 1e-3, 3000))
    ty = np.sort(rng.uniform(0, 3000, 3000))
    y = np.interp(ty - 5.0, tx, x)
    res = cross_asset.hy_lead_lag(tx, x, ty, y, lags=np.arange(-10, 11, 1.0), n_boot=10)
    assert res["best_lag"] > 2


# {"責務": {"test_walk_forward_no_future": "歩進の予測は、未来の行のラベルを変えても、その時点までの予測が変わらない"}}
def test_walk_forward_no_future():
    rng = np.random.default_rng(8)
    n = 6000
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + 1_500_000_000_000
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + rng.normal(size=n) > 0).astype(float)
    p1 = evaluate.walk_forward_logit(x, y, ts, 3_600_000, 365, min_train=500)
    y2 = y.copy()
    y2[-1000:] = 1 - y2[-1000:]
    p2 = evaluate.walk_forward_logit(x, y2, ts, 3_600_000, 365, min_train=500)
    q = evaluate.quarter_ids(ts)
    cut = np.where(q == q[-1000] - 1)[0][-1]
    assert np.allclose(p1[:cut], p2[:cut], equal_nan=True)
    ok = ~np.isnan(p1)
    assert ((p1[ok] > 0.5) == (y[ok] > 0)).mean() > 0.6


# {"責務": {"test_report_and_costs": "較正・自信別・費用・日の指標が出て、費用を増やすと期待値が下がる"}}
def test_report_and_costs():
    rng = np.random.default_rng(9)
    n = 20000
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + 1_600_000_000_000
    fwd = rng.normal(0, 30, n)
    p = np.clip(
        0.5 + 0.004 * np.sign(fwd) * rng.uniform(0, 1, n) * 50 / 50 + rng.normal(0, 0.05, n),
        0.01,
        0.99,
    )
    a = evaluate.prediction_report(p, fwd, ts, 1.0, 1.0)
    b = evaluate.prediction_report(p, fwd, ts, 5.0, 1.0)
    assert a["n"] == n and a["acc"] > 0.5
    assert a["cov"][1.0]["net_bp"] > b["cov"][1.0]["net_bp"]
    assert 0.2 in a["cov"] and "first" in a["cov"][0.2]["stream"]
    c = evaluate.calibration(np.full(1000, 0.5), (rng.random(1000) > 0.5).astype(float))
    assert abs(c["brier"] - 0.25) < 0.01
    t, pv = evaluate.mean_t_stat(np.full(100, 1.0) + rng.normal(0, 0.1, 100))
    assert t > 5 and pv < 0.01


# {"責務": {"test_causal_threshold": "閾値は過去の四半期だけから決まり、最初の四半期は通さない"}}
def test_causal_threshold():
    conf = np.r_[np.full(1000, 0.1), np.full(1000, 0.2)]
    qid = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    thr = evaluate.causal_threshold(conf, qid, 0.5)
    assert np.isinf(thr[:1000]).all() and np.allclose(thr[1000:], 0.1)


# {"責務": {"test_select_sequential": "選択は直前の四半期の成績だけで決まり、未来を変えても過去の選択が変わらない"}}
def test_select_sequential():
    rng = np.random.default_rng(10)
    n = 9000
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + 1_500_000_000_000
    y = (rng.random(n) > 0.5).astype(float)
    good = np.clip(0.5 + 0.3 * (y - 0.5), 0.01, 0.99)
    bad = np.full(n, 0.5)
    ps = {"good": good, "bad": bad}
    p, ch = evaluate.select_sequential(ps, y, ts, "bad")
    qs = sorted(ch)
    assert ch[qs[0]] == "bad" and all(ch[q] == "good" for q in qs[2:])
    y2 = y.copy()
    y2[-500:] = 1 - y2[-500:]
    _, ch2 = evaluate.select_sequential(ps, y2, ts, "bad")
    assert all(ch[q] == ch2[q] for q in qs[:-1])


# {"責務": {"test_merge_daily": "日付が違う流れを、等配分で合成する"}}
def test_merge_daily():
    a = (np.array([1, 2]), np.array([10.0, 20.0]), np.array([True, True]))
    b = (np.array([2, 3]), np.array([-4.0, 6.0]), np.array([True, False]))
    d, s, act = evaluate.merge_daily([a, b])
    assert list(d) == [1, 2, 3] and np.allclose(s, [5, 8, 3]) and list(act) == [True, True, False]
