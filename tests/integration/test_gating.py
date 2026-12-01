# ゲート(integration/gating.py)のテスト: 条件で勝つ流れはゲートで改善し、
# ランダムな流れは改善せず、未来を使わない
import numpy as np

from fx_trader.integration.gating import (
    GateConfig,
    bh_fdr,
    calendar_features,
    gate_stats,
    meta_label_gate,
    own_features,
    random_gate,
    shift_placebo,
    shifted_gate,
    walk_forward_gate,
)

N = 1400
DAYS = np.arange(19000, 19000 + N)
CFG = GateConfig(refit_days=126, models=("logit", "stump"), open_qs=(0.3,))


def _features(pnl, active):
    return np.column_stack([own_features(pnl, active), calendar_features(DAYS)])


def _conditional_stream(seed):
    # 月・火(曜日0,1)は平均+4bpで勝ち、他の曜日は-3bp。全体の平均は+0.9bpで小さい
    rng = np.random.default_rng(seed)
    wd = (DAYS + 3) % 7
    mu = np.where(wd <= 1, 4.0, -3.0)
    return mu + rng.normal(0, 5.0, N)


def test_gate_improves_condition_stream_out_of_sample():
    pnl = _conditional_stream(1)
    act = np.ones(N, dtype=bool)
    res = walk_forward_gate(_features(pnl, act), pnl, act, CFG)
    st = gate_stats(pnl, res.size, res.oos, act)
    assert res.oos.sum() > 500
    assert st["uplift"] > 0.5 and st["skill"] > 0.5
    assert st["first_skill"] > 0 and st["second_skill"] > 0
    assert shift_placebo(pnl, res.size, res.oos, 200)["z"] > 2.5
    # ランダムなゲート(同じ開く割合)は技量が無い
    rnd = random_gate(res.size, res.oos, seed=3)
    assert gate_stats(pnl, rnd, res.oos, act)["skill"] < st["skill"] / 2


def test_gate_does_not_help_random_stream():
    zs, sk = [], []
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        pnl = rng.normal(0.0, 5.0, N)
        act = np.ones(N, dtype=bool)
        res = walk_forward_gate(_features(pnl, act), pnl, act, CFG)
        zs.append(shift_placebo(pnl, res.size, res.oos, 200)["z"])
        sk.append(gate_stats(pnl, res.size, res.oos, act).get("skill", 0.0))
    # 5本の平均のzが大きくならない。ゲートの『見かけの技量』は0付近
    assert np.mean(zs) < 1.5
    assert abs(np.mean(sk)) < 0.5


def test_negative_stream_apparent_uplift_has_no_skill():
    # 常に負の流れは、ゲートが多く閉じるだけで上積み(見かけ)は出るが、
    # 技量(ランダムなゲートとの差)は無い
    rng = np.random.default_rng(5)
    pnl = rng.normal(-1.0, 5.0, N)
    act = np.ones(N, dtype=bool)
    res = walk_forward_gate(_features(pnl, act), pnl, act, CFG)
    st = gate_stats(pnl, res.size, res.oos, act)
    assert shift_placebo(pnl, res.size, res.oos, 200)["z"] < 2.5
    assert st["skill"] < 1.0


def test_features_and_gate_use_no_future():
    pnl = _conditional_stream(2)
    act = np.ones(N, dtype=bool)
    t = 900
    base = own_features(pnl, act)
    changed = pnl.copy()
    changed[t:] += 1000.0
    assert np.allclose(base[: t + 1], own_features(changed, act)[: t + 1])
    r0 = walk_forward_gate(_features(pnl, act), pnl, act, CFG)
    r1 = walk_forward_gate(_features(changed, act), changed, act, CFG)
    assert np.array_equal(r0.size[:t], r1.size[:t])


def test_placebo_gates_keep_open_rate_and_bh():
    rng = np.random.default_rng(0)
    size = (rng.random(500) < 0.6).astype(float)
    oos = np.arange(500) >= 100
    sh = shifted_gate(size, oos, 37)
    assert sh[oos].sum() == size[oos].sum() and np.array_equal(sh[~oos], size[~oos])
    rg = random_gate(size, oos, seed=1)
    assert abs(rg[oos].mean() - size[oos].mean()) < 0.1
    rej, adj = bh_fdr([0.001, 0.2, 0.9, 0.004], 0.05)
    assert list(rej) == [True, False, False, True] and (adj >= 0).all()


def test_meta_label_gate_learns_strength_and_not_noise():
    rng = np.random.default_rng(7)
    n = 3000
    day = np.sort(rng.integers(0, 200, n))
    z = rng.uniform(3, 10, n)
    cfg = GateConfig(refit_days=20, halflife=60.0, models=("logit", "stump"), open_qs=(0.3, 0.45))
    # 強い合図ほど勝つ
    pnl = (z - 6.0) * 1.5 + rng.normal(0, 4.0, n)
    take, oos, trials = meta_label_gate(z[:, None], pnl, day, cfg, min_rows=300)
    assert trials > 0 and oos.sum() > 1000
    assert pnl[oos & take].mean() > pnl[oos].mean() + 0.5
    # 合図の強さと無関係な損益では、採用しても平均は上がらない
    noise = rng.normal(0, 4.0, n)
    take2, oos2, _ = meta_label_gate(z[:, None], noise, day, cfg, min_rows=300)
    assert noise[oos2 & take2].mean() < noise[oos2].mean() + 0.6


def _panel(effect, seed=0, m=6, n=500):
    # 日×流れの損益。特徴(1列)が大きい日は平均が上がる(effect倍)。特徴は前日までに分かる想定
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, m))
    pnl = 3.0 + effect * 6.0 * f + rng.normal(0, 8.0, (n, m))
    return (
        [np.column_stack([f[:, j], np.ones(n)]) for j in range(m)],
        pnl,
        np.ones((n, m), dtype=bool),
    )


def test_pooled_expected_is_calibrated_and_finds_condition():
    from fx_trader.integration.gating import calibration_table, pooled_expected

    Xs, pnl, act = _panel(1.0)
    ex = pooled_expected(Xs, pnl, act, refit_days=21, min_rows=60)
    m = ex["oos"]
    t = calibration_table(ex["E"][m], pnl[m])
    assert t["rho"] > 0.2 and 0.6 < t["slope"] < 1.6
    # 条件の無い損益では、順位相関は0付近
    Xn, pn, an = _panel(0.0, seed=1)
    exn = pooled_expected(Xn, pn, an, refit_days=21, min_rows=60)
    tn = calibration_table(exn["E"][exn["oos"]], pn[exn["oos"]])
    assert abs(tn["rho"]) < 0.1


def test_pooled_expected_uses_no_future():
    from fx_trader.integration.gating import pooled_expected

    Xs, pnl, act = _panel(1.0, seed=3)
    t = 300
    a = pooled_expected(Xs, pnl, act, refit_days=21, min_rows=60)
    p2 = pnl.copy()
    p2[t:] += 500.0
    b = pooled_expected(Xs, p2, act, refit_days=21, min_rows=60)
    # 第t日より前に当てた予測は、それ以降の損益に依らない(再学習の窓の頭がtより前のもの)
    r = 60 + 21 * ((t - 61) // 21)
    assert np.allclose(a["E"][:r], b["E"][:r], equal_nan=True)
