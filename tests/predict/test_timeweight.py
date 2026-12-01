"""時間減衰の標本重み(predict/timeweight.py)のテスト。新しい標本ほど重い、未来を使わない、半減期の選択が効く。"""

import numpy as np
import pytest

from fx_trader.predict import timeweight as tw

DAY = tw.DAY_MS


# {
#   "責務": {"test_weights_increase_with_recency": "新しい標本ほど重みが大きく、半減期ごとに半分になる"},
#   "引数": {}, "戻り値": []
# }
def test_weights_increase_with_recency():
    ts = np.arange(0, 1000) * DAY
    w = tw.decay_weights(ts, ts[-1], 90.0)
    assert np.all(np.diff(w) > 0)
    assert w.mean() == pytest.approx(1.0)
    # 90日前の重みは、基準の重みの半分
    assert w[-91] / w[-1] == pytest.approx(0.5, rel=1e-9)


# {
#   "責務": {"test_none_halflife_is_uniform": "半減期なしは全部同じ重み(従来)。0以下は断る"},
#   "引数": {}, "戻り値": []
# }
def test_none_halflife_is_uniform():
    ts = np.arange(10) * DAY
    assert np.all(tw.decay_weights(ts, ts[-1], None) == 1.0)
    with pytest.raises(ValueError):
        tw.decay_weights(ts, ts[-1], 0.0)
    with pytest.raises(ValueError):
        tw.set_default_halflife(-1.0)


# {
#   "責務": {"test_future_rows_not_heavier": "基準より後の標本は、基準の標本より重くならない(未来を使わない)"},
#   "引数": {}, "戻り値": []
# }
def test_future_rows_not_heavier():
    ts = np.array([0.0, 10.0, 20.0, 30.0]) * DAY
    w = tw.decay_weights(ts, 20 * DAY, 30.0)
    assert w[3] == pytest.approx(w[2])
    assert w[0] < w[1] < w[2]


# {
#   "責務": {"test_effective_n_shrinks_with_decay": "減衰が強いほど有効な標本数が減る"},
#   "引数": {}, "戻り値": []
# }
def test_effective_n_shrinks_with_decay():
    ts = np.arange(1000) * DAY
    assert tw.effective_n(tw.decay_weights(ts, ts[-1], None)) == pytest.approx(1000)
    assert tw.effective_n(tw.decay_weights(ts, ts[-1], 90.0)) < tw.effective_n(
        tw.decay_weights(ts, ts[-1], 365.0)
    )


# 規則が途中で反転する人工データ。古い標本の規則は今と逆
def _flipping_data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    ts = (np.arange(n) * DAY / 6).astype(np.float64)
    x = rng.normal(size=(n, 3))
    sign = np.where(ts < ts[-1] * 0.6, -1.0, 1.0)
    y = sign * x[:, 0] + rng.normal(scale=1.5, size=n)
    return ts, x, (y > 0).astype(int), y


# {
#   "責務": {"test_select_halflife_prefers_decay_when_regime_changes": "規則が変わるデータでは、減衰なしより短い半減期を選ぶ"},
#   "引数": {}, "戻り値": []
# }
def test_select_halflife_prefers_decay_when_regime_changes():
    from sklearn.linear_model import LogisticRegression

    ts, x, up, _ = _flipping_data()

    def fit_score(train, w, val):
        return (
            LogisticRegression().fit(x[train], up[train], sample_weight=w).decision_function(x[val])
        )

    best, table = tw.select_halflife(
        ts,
        up,
        fit_score,
        ref_ms=float(ts[-1]),
        gap_ms=0.0,
        fold_days=100.0,
        min_train=500,
        min_val=100,
    )
    assert best is not None and best <= 365.0
    assert table[best] > table[None]


# {
#   "責務": {"test_select_halflife_ignores_future": "基準より後の標本を書き換えても、選択は変わらない(選択も未来を使わない)"},
#   "引数": {}, "戻り値": []
# }
def test_select_halflife_ignores_future():
    from sklearn.linear_model import LogisticRegression

    ts, x, up, _ = _flipping_data()
    ref = float(ts[4500])

    def run(xx, uu):
        def fit_score(train, w, val):
            return (
                LogisticRegression()
                .fit(xx[train], uu[train], sample_weight=w)
                .decision_function(xx[val])
            )

        return tw.select_halflife(
            ts, uu, fit_score, ref, 0.0, fold_days=100.0, min_train=500, min_val=100
        )

    base = run(x, up)
    x2, up2 = x.copy(), up.copy()
    x2[ts >= ref] = 99.0
    up2[ts >= ref] = 1 - up2[ts >= ref]
    assert run(x2, up2) == base


# {
#   "責務": {"test_weighted_conformal_margin": "新しい標本の誤差が大きい時、重みつきの広げ幅は重みなしより大きい"},
#   "引数": {}, "戻り値": []
# }
def test_weighted_conformal_margin():
    n = 1000
    ts = np.arange(n) * DAY
    low, high = np.full(n, -1.0), np.full(n, 1.0)
    change = np.where(np.arange(n) < 850, 0.0, 3.0)  # 最近の150件だけ範囲を外れる
    flat = tw.weighted_conformal_margin(low, high, change, 0.8, np.ones(n))
    decayed = tw.weighted_conformal_margin(
        low, high, change, 0.8, tw.decay_weights(ts, ts[-1], 90.0)
    )
    assert decayed > flat
    assert tw.weighted_conformal_margin(low, high, change, 0.8, np.zeros(n)) is None


# {
#   "責務": {"test_weighted_calibrator_follows_recent": "直近で当てはめた較正は、直近の上げ率に寄る"},
#   "引数": {}, "戻り値": []
# }
def test_weighted_calibrator_follows_recent():
    rng = np.random.default_rng(1)
    n = 4000
    ts = np.arange(n) * DAY
    p = rng.uniform(0.3, 0.7, n)
    up = (rng.uniform(size=n) < np.where(np.arange(n) < 3000, 0.3, p)).astype(
        int
    )  # 古い期間は上がりにくい
    flat = tw.fit_calibrator_weighted("platt", p, up, None).apply(np.array([0.6]))[0]
    recent = tw.fit_calibrator_weighted("platt", p, up, tw.decay_weights(ts, ts[-1], 60.0)).apply(
        np.array([0.6])
    )[0]
    assert recent > flat


# {
#   "責務": {"test_change_point_and_recency_report": "途中で日勝率が下がるデータで、変化点を検出し、直近と全期間の差が負になる"},
#   "引数": {}, "戻り値": []
# }
def test_change_point_and_recency_report():
    rng = np.random.default_rng(2)
    days = 600
    win = np.r_[rng.uniform(size=400) < 0.75, rng.uniform(size=200) < 0.40]
    pnl = np.where(win, 1.0, -1.0) * rng.uniform(0.5, 1.5, days)
    ts = (np.arange(days) * DAY + 10 * 3_600_000).astype(np.int64)
    rep = tw.recency_report(ts, pnl)
    assert rep["win_change"]["changed"]
    assert 330 <= rep["win_change"]["index"] <= 470
    assert rep["win_gap"][90] < -0.1
    assert rep["decayed"]["win_rate"] < rep["full"]["win_rate"]
    assert rep["windows"][365]["days"] == 365
    assert set(rep["windows"]) == {90, 180, 365}


# {
#   "責務": {"test_diagnose_methods_use_weights": "診断の手法は、半減期を設定すると重みつきで学び、予測が変わる。なしなら従来と同じ"},
#   "引数": {}, "戻り値": []
# }
def test_diagnose_methods_use_weights():
    from diagnose_data import walk

    from fx_trader.predict.backtest import Costs
    from fx_trader.predict.diagnose_frame import build_frame
    from fx_trader.predict.diagnose_methods import default_registry

    frame = build_frame(
        walk(30, seed=3), horizon_min=60, step_min=15, costs=Costs(0.00002, 0.5),
        groups=("trend", "levels"),
    )  # fmt: skip
    rows = np.flatnonzero(np.isfinite(frame.ret_bp))
    train, test = rows[: len(rows) * 3 // 4], rows[len(rows) * 3 // 4 :]
    names = ["ridge_few", "logit_rank", "ridge_sign", "ev_rank"]
    registry = default_registry()

    def predict(halflife):
        tw.set_default_halflife(halflife)
        try:
            fits, _ = registry.build(frame, names)
            return {n: fits[n](frame, train)(test) for n in fits}
        finally:
            tw.set_default_halflife(None)

    plain, again, decayed, auto = predict(None), predict(None), predict(2.0), predict("auto")
    for name in plain:
        assert np.array_equal(plain[name], again[name])
        assert not np.allclose(plain[name], decayed[name])
        assert np.isfinite(auto[name]).all()
