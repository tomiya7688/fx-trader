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
    assert run("topk", fit={"topk": ["a", "b"]}).ev == pytest.approx(3.0)
    cl = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 2}
    assert run("dedupe", fit={"clusters": cl}).ev == pytest.approx(5.5 / 3)
    assert run("ridge", fit={"coef": {"a": 0.5, "b": 1.0}}).ev == pytest.approx(4.0)


def test_logistic_score_uses_sign_of_linear_score():
    d = run("logistic", fit={"coef": {"a": 1.0, "e": 1.0}})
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
