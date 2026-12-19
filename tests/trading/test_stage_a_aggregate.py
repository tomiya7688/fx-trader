"""段階Aの3層の集約のテスト。手計算の小さな例と、未来を使わないことを確かめる。実データは使わない。"""
# ruff: noqa: E501

import numpy as np
import pytest

from fx_trader.trading.stage_a_aggregate import (
    LookAheadError,
    MethodSpec,
    Opinion,
    aggregate,
    candidate_specs,
    fit_clusters,
    fit_ivw_weights,
    fit_logistic,
    fit_ridge,
    n_combinations,
    select_topk,
    walk_forward_coefs,
)

T = 100


def ops(xs, conf=None, t=T):
    names = "abcdefghij"
    conf = conf or [0.5] * len(xs)
    return [Opinion(pid=names[i], x=x, conf=conf[i], t_avail=t) for i, x in enumerate(xs)]


BASE = [4, 2, -1, 0, 3]


def run(name, xs=BASE, gated=True, fit=None, conf=None, **params):
    return aggregate(ops(xs, conf), MethodSpec(name, params, gated), T, fit or {})


def test_vote():
    d = run("vote")
    assert d.side == 1 and d.ev == pytest.approx(1.6) and d.enter


def test_mean_median_trimmed():
    assert run("mean").ev == pytest.approx(1.6)
    assert run("median").ev == pytest.approx(2.0)
    assert run("trimmed", frac=0.2).ev == pytest.approx(5 / 3)


def test_ivw():
    w = {"a": 1, "b": 1, "c": 2, "d": 1, "e": 0.5}
    assert run("ivw", fit={"weights": w}).ev == pytest.approx(1.0)


def test_agree_sum_and_top_conf():
    assert run("agree_sum").ev == pytest.approx(9.0)
    d = run("top_conf", conf=[0.6, 0.9, 0.5, 0.5, 0.7])
    assert d.side == 1 and d.ev == pytest.approx(2.0)


def test_agreement_threshold():
    assert run("agreement", thr=0.6).ev == pytest.approx(1.6)
    d = run("agreement", thr=0.75)
    assert d.side == 0 and not d.enter
    assert run("agreement", xs=[1, 2, 3], thr=1.0).ev == pytest.approx(2.0)


def test_shrink():
    assert run("shrink", k0=5).ev == pytest.approx(0.8)


def test_topk_and_dedupe_and_ridge_weights():
    assert run("topk", fit={"topk": ["a", "b", "c"]}, k=2).ev == pytest.approx(3.0)
    cl = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2}
    assert run("dedupe", fit={"clusters": {0.5: cl}}, corr=0.5).ev == pytest.approx(5.5 / 3)
    assert run("ridge", fit={"coef": {1.0: {"a": 0.5, "b": 1.0}}}, lam=1.0).ev == pytest.approx(4.0)


def test_logistic_score_uses_sign_of_linear_score():
    d = run("logistic", fit={"coef": {1.0: {"a": 1.0, "e": 1.0}}}, lam=1.0)
    assert d.side == 1 and d.ev > 0


def test_gate_difference():
    xs = [1, 1, 1, -9, -9]  # 件数は買いが多いが、平均は負
    g = run("vote", xs=xs, gated=True)
    u = run("vote", xs=xs, gated=False)
    assert g.side == 1 and g.ev == pytest.approx(-3.0) and not g.enter
    assert u.enter


def test_fit_ridge_hand():
    w = fit_ridge(np.array([[1.0], [2.0]]), np.array([2.0, 4.0]), lam=1.0)
    assert w[0] == pytest.approx(10 / 6)


def test_fit_logistic_positive_weight():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([-1.0, -1.0, 1.0, 1.0])
    assert fit_logistic(X, y, lam=1.0)[0] > 0


def test_fit_ivw_and_clusters_and_topk():
    t = [10, 20, 30, 40]
    e = {"a": [1, -1, 1, -1], "b": [2, -2, 2, -2], "c": [1, 1, -1, -1]}
    w = fit_ivw_weights({k: (t, v) for k, v in e.items()}, discovery_end=50)
    assert w["a"] == pytest.approx(1.0) and w["b"] == pytest.approx(0.25)
    cl = fit_clusters({k: (t, v) for k, v in e.items()}, thr=0.8, discovery_end=50)
    assert cl["a"] == cl["b"] != cl["c"]
    yen = {"a": (t, [5, 5, 5, 5]), "b": (t, [-1] * 4), "c": (t, [1] * 4)}
    assert select_topk(yen, k=2, discovery_end=50) == ["a", "c"]


def test_fit_rejects_rows_beyond_discovery():
    with pytest.raises(ValueError):
        fit_ivw_weights({"a": ([10, 60], [1, 2])}, discovery_end=50)
    with pytest.raises(ValueError):
        select_topk({"a": ([10, 60], [1, 2])}, k=1, discovery_end=50)


def test_no_lookahead_in_aggregate():
    late = ops(BASE)
    late[2] = Opinion(pid="c", x=-1, conf=0.5, t_avail=T + 1)
    with pytest.raises(LookAheadError):
        aggregate(late, MethodSpec("mean", {}, True), T, {})


def test_walk_forward_uses_only_settled_rows():
    t_dec = [10, 20, 30, 40, 50]
    t_exit = [20, 30, 40, 50, 60]
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    base = walk_forward_coefs(t_dec, t_exit, X, y, lambda a, b: fit_ridge(a, b, 1.0), min_rows=2)
    y2 = y.copy()
    y2[3:] = [-99.0, 99.0]  # 行3(t_exit=50)と4(t_exit=60)の答えを壊す
    alt = walk_forward_coefs(t_dec, t_exit, X, y2, lambda a, b: fit_ridge(a, b, 1.0), min_rows=2)
    # 行3(判断40)は t_exit<=40 の行0,1,2だけで学ぶので、行3以降の答えに影響されない
    assert base[0] is None and base[1] is None
    assert base[3] is not None and alt[3] is not None
    assert base[3][0] == pytest.approx(alt[3][0])
    # 行0〜2は変わらない。行4は行3(t_exit=50<=50)を使うので変わる
    assert base[4][0] != pytest.approx(alt[4][0])


def test_candidate_counts():
    specs = candidate_specs()
    assert len(specs) == 48
    assert len({s.key for s in specs}) == 48
    assert n_combinations() == 2304


def test_topk_uses_only_first_k_of_ranking():
    # 順位 a..e、意見 [1,1,1,-10,-10]: k=3 は買い、k=5 は売り(候補ごとに結果が違う)
    xs = [1, 1, 1, -10, -10]
    rank = ["a", "b", "c", "d", "e"]
    assert run("topk", xs=xs, fit={"topk": rank}, k=3).side == 1
    assert run("topk", xs=xs, fit={"topk": rank}, k=5).side == -1


def test_dedupe_and_ridge_use_candidate_specific_fit():
    cl = {0.5: {p: 0 for p in "abcde"}, 0.9: {p: i for i, p in enumerate("abcde")}}
    assert run("dedupe", fit={"clusters": cl}, corr=0.5).ev == pytest.approx(1.6)
    assert run("dedupe", fit={"clusters": cl}, corr=0.9).ev == pytest.approx(1.6)
    assert run(
        "dedupe",
        fit={"clusters": {0.5: cl[0.5], 0.9: {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2}}},
        corr=0.9,
    ).ev == pytest.approx(5.5 / 3)
    coef = {1.0: {"a": 1.0}, 10.0: {"a": 0.1}}
    assert run("ridge", fit={"coef": coef}, lam=1.0).ev == pytest.approx(4.0)
    assert run("ridge", fit={"coef": coef}, lam=10.0).ev == pytest.approx(0.4)


def test_fit_available_requires_param_specific_value():
    from fx_trader.trading.stage_a_aggregate import fit_available

    assert not fit_available(MethodSpec("ridge", {"lam": 1.0}), {"coef": {10.0: {}}})
    assert fit_available(MethodSpec("ridge", {"lam": 10.0}), {"coef": {10.0: {}}})
    assert fit_available(MethodSpec("mean", {}), {})


def test_logistic_does_not_overflow_on_large_negative_score():
    d = run("logistic", fit={"coef": {1.0: {"a": -1000.0}}}, lam=1.0)
    assert d.side in (-1, 0, 1)  # OverflowError にならない


def test_two_layers_aggregate_per_rep_first():
    from fx_trader.trading.stage_a_aggregate import aggregate_layers

    # 持ち方3つの意見 [1,1,-1],[1,1,-1],[-1,-1,-1]: median の2段は買い、全部まとめると売り
    vals = {"r1": [1, 1, -1], "r2": [1, 1, -1], "r3": [-1, -1, -1]}
    ops_ = [Opinion(f"{r}/g{i}", x, 0.5, T) for r, xs in vals.items() for i, x in enumerate(xs)]
    spec = MethodSpec("median", {}, False)
    assert aggregate_layers(ops_, spec, T, {}).side == 1
    assert aggregate(ops_, spec, T, {}).side == -1


def test_layered_candidates_enumerate_2304_distinct_pairs():
    from fx_trader.trading.stage_a_aggregate import layered_candidate_specs

    specs = layered_candidate_specs()
    assert len(specs) == 2304 == n_combinations()
    assert len({s.key for s in specs}) == 2304
    base = candidate_specs()
    assert {(s.l2.key, s.l3.key) for s in specs} == {(a.key, b.key) for a in base for b in base}


def test_layered_spec_uses_different_methods_per_layer():
    from fx_trader.trading.stage_a_aggregate import LayeredSpec, aggregate_layers

    vals = {"r1": [1, 1, -1], "r2": [1, 1, -1], "r3": [-1, -1, -1]}
    ops_ = [Opinion(f"{r}/g{i}", x, 0.5, T) for r, xs in vals.items() for i, x in enumerate(xs)]
    med = MethodSpec("median", {}, False)
    mean = MethodSpec("mean", {}, False)
    # 層2は median(r1=+1, r2=+1, r3=-1)。層3は mean なら買い、vote でも買い
    assert aggregate_layers(ops_, LayeredSpec(med, mean), T, {}).side == 1
    # 層2を mean(r1,r2は+1/3、r3は-1)にすると、層3の mean は売り
    assert aggregate_layers(ops_, LayeredSpec(mean, mean), T, {}).side == -1
    # MethodSpec は両層に同じ方法(LayeredSpec(s, s) と同じ)
    assert aggregate_layers(ops_, med, T, {}) == aggregate_layers(
        ops_, LayeredSpec(med, med), T, {}
    )


def test_cached_scoring_matches_uncached_for_all_layered_pairs():
    from fx_trader.trading.stage_a_aggregate import (
        aggregate_layers,
        aggregate_layers_cached,
        layered_candidate_specs,
    )

    ops_ = [
        Opinion(f"{r}/g{i}", x, 0.5, T)
        for r, xs in {"r1": [2, 1, -1], "r2": [-3, 1, -1]}.items()
        for i, x in enumerate(xs)
    ]
    fit = {
        "weights": {o.pid: 1.0 for o in ops_},
        "clusters": {0.5: {}, 0.8: {}},
        "coef": {1.0: {}, 10.0: {}},
        "topk": [o.pid for o in ops_],
        "layer3": {
            "weights": {"r1": 1.0, "r2": 2.0},
            "clusters": {0.5: {}, 0.8: {}},
            "coef": {1.0: {}, 10.0: {}},
            "topk": ["r1", "r2"],
        },
    }
    cache: dict = {}
    for s in layered_candidate_specs():
        assert aggregate_layers_cached(ops_, s, T, fit, cache) == aggregate_layers(ops_, s, T, fit)
