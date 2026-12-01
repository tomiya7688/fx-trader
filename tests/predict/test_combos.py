# 組み合わせ部品のテスト: 合意・条件・直列・順位平均・メタラベル・日の統計・未来を使わない選択
import numpy as np

from fx_trader.predict import combos as C


def test_agree_requires_same_nonzero_direction():
    a = np.array([1, 1, -1, 0, 1], dtype=np.int8)
    b = np.array([1, -1, -1, 1, 0], dtype=np.int8)
    assert C.agree([a, b]).tolist() == [1, 0, -1, 0, 0]
    c = np.array([1, 1, 1, 1, 1], dtype=np.int8)
    assert C.agree([a, b, c]).tolist() == [1, 0, 0, 0, 0]


def test_direction_from_score_and_conditional():
    d = C.direction_from_score([2.0, -2.0, 0.5, np.nan], 1.0)
    assert d.tolist() == [1, -1, 0, 0]
    assert C.conditional(d, [True, False, True, True]).tolist() == [1, 0, 0, 0]


def test_serial_pullback_trades_trend_on_counter_move():
    trend = np.array([1, 1, -1, 0], dtype=np.int8)
    pull = np.array([-1, 1, 1, -1], dtype=np.int8)
    assert C.serial_pullback(trend, pull).tolist() == [1, 0, -1, 0]


def test_rank_average_in_range_and_symmetric():
    ref = np.arange(100.0)
    r = C.rank_average([np.array([0.0, 99.0]), np.array([0.0, 99.0])], [ref, ref])
    assert r[0] < -0.9 and r[1] > 0.9


def test_cross_symbol_lead_aligns_on_time():
    out = C.cross_symbol_lead([10, 20, 30], [1.0, 2.0, 3.0], [20, 25, 30])
    assert out[0] == 2.0 and np.isnan(out[1]) and out[2] == 3.0


def test_error_correlation_negative_for_opposite_errors():
    rng = np.random.default_rng(0)
    y = rng.normal(size=4000)
    a = np.where(rng.random(4000) < 0.5, np.sign(y), -np.sign(y)).astype(np.int8)
    # aが当たる時は外れ、外れる時は当たる
    b = np.where(a * y > 0, -np.sign(y), np.sign(y)).astype(np.int8)
    assert C.error_correlation(a, b, y) < -0.9


def test_net_pnl_and_day_stats():
    p = C.net_pnl(np.array([1, -1, 0]), [0.001, 0.001, 0.5], 2.0)
    assert np.allclose(p, [8.0, -12.0, 0.0])
    st = C.day_stats([5.0, -1.0, 3.0, 0.0], [1, 1, 1, 0])
    assert st["days"] == 3 and abs(st["win"] - 2 / 3) < 1e-9 and st["worst"] == -1.0


def test_bonferroni_p_scales_with_trials():
    assert C.bonferroni_p(3.0, 1000) > C.bonferroni_p(3.0, 1)
    assert C.bonferroni_p(float("nan"), 10) == 1.0


def test_meta_labeler_learns_a_conditional_hit():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 3))
    hit = (x[:, 0] + 0.3 * rng.normal(size=3000) > 0).astype(int)
    m = C.MetaLabeler().fit(x[:2000], hit[:2000], c=1.0)
    p = m.predict_hit(x[2000:])
    assert p[x[2000:, 0] > 1].mean() > 0.7
    assert p[x[2000:, 0] < -1].mean() < 0.3
    d = C.meta_direction(np.ones(len(p), dtype=np.int8), p, 0.6)
    assert set(np.unique(d)) <= {0, 1}


def test_walk_forward_pick_does_not_use_future():
    rng = np.random.default_rng(2)
    n = 400
    period = np.repeat(np.arange(8), 50)
    daily = rng.normal(0, 1, (3, n))
    cnt = np.ones((3, n))
    base, _, _ = C.walk_forward_pick(daily, cnt, period, min_days=20, warm=2)
    d2 = daily.copy()
    d2[:, 300:] += 100.0  # 後半の値を変えても、前半の選択と損益は変わらない
    out2, _, picks2 = C.walk_forward_pick(d2, cnt, period, min_days=20, warm=2)
    assert np.allclose(base[:300], out2[:300])
    assert picks2[7] != -1


def test_forward_select_prefers_streams_that_win_on_complementary_days():
    rng = np.random.default_rng(3)
    n = 300
    good = rng.normal(1.0, 1.0, n)
    noise = rng.normal(0.0, 1.0, n)
    daily = np.vstack([noise, good, rng.normal(0.0, 1.0, n)])
    cnt = np.ones_like(daily)
    chosen, scores = C.forward_select(daily, cnt, kmax=3)
    assert chosen[0] == 1 and len(chosen) >= 1 and scores[0] > 0.6


def test_wilson_lower_is_below_point_estimate():
    assert C.wilson_lower(60, 100) < 0.6
    assert C.wilson_lower(0, 0) == 0.0
