"""判断単位の統合器のテスト。確定していない行と後の行を使わないことを中心に確かめる。"""

import numpy as np
import pandas as pd
import pytest

from fx_trader.integration import judge_integrator as ji

HOUR = 3_600_000
DAY = 24 * HOUR


# {
#   "責務": {"sample": "2年分の合成の判断の表を作る。自信が高いほど費用の前の値が大きい"},
#   "引数": {"n": "件数", "slope": "自信の効き(bp)", "seed": "乱数の種"},
#   "戻り値": ["表(ts, end, rule, sym, dir, 荒さ, 時間帯, 曜日, 強さ, gross, cost)"]
# }
def sample(n: int = 6000, slope: float = 40.0, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.integers(0, 730 * DAY, n)) + 1_640_995_200_000
    strength = rng.random(n)
    return pd.DataFrame(
        {
            "ts": ts,
            "end": ts + HOUR,
            "rule": rng.choice(["a", "b"], n),
            "sym": rng.choice(["X", "Y"], n),
            "dir": rng.choice([-1, 1], n),
            "荒さ": rng.choice(["静か", "中", "荒れ"], n),
            "JST時間帯": rng.choice([0, 6, 12, 18], n),
            "曜日": rng.integers(0, 7, n),
            "強さ": strength,
            "gross": slope * (strength - 0.5) + rng.normal(0, 20, n),
            "cost": np.full(n, 10.0),
        }
    )


def test_axes_hand_calculation():
    key = np.array(["k"] * 4)
    ts = np.array([0, 10, 20, 30])
    end = ts + 5
    gross = np.array([4.0, -2.0, 6.0, 100.0])
    net = gross - 1.0
    a = ji.axes_table(key, ts, end, gross, net, window=600, min_n=2, recent=1)
    assert np.isnan(a["mean_net"][:2]).all()
    assert a["count"][3] == 3
    assert a["mean_gross"][3] == pytest.approx(8 / 3)
    assert a["mean_net"][3] == pytest.approx(5 / 3)
    assert a["hit"][3] == pytest.approx(2 / 3)
    assert a["tail"][3] == pytest.approx(-3.0)
    assert a["drift"][3] == pytest.approx(5.0 - 5 / 3)


def test_axes_ignore_rows_not_yet_decided():
    t = sample(600)
    key = (t["rule"] + "|" + t["sym"]).to_numpy()
    net = (t["gross"] - t["cost"]).to_numpy()
    base = ji.axes_table(key, t["ts"], t["end"], t["gross"], net, 100, 5)
    at = 400
    undecided = t["end"].to_numpy() > t["ts"].iloc[at]
    gross = np.where(undecided, 1e6, t["gross"])
    changed = ji.axes_table(key, t["ts"], t["end"], gross, gross - t["cost"], 100, 5)
    for name in base:
        np.testing.assert_allclose(changed[name][: at + 1], base[name][: at + 1])


@pytest.mark.parametrize("kind", ["ridge", "gbm"])
def test_predictions_do_not_use_later_rows(kind):
    t = sample()
    X = ji.design_matrix(t, ji.axes_for(t, 600, 30))
    edges = ji.halfyear_starts(t["ts"])
    cut = np.unique(edges)[2]
    base = ji.walk_forward_predict(X, t["gross"], t["ts"], t["end"], kind, min_train=500)
    later = t["end"].to_numpy() >= cut
    gross = np.where(later, 1e6, t["gross"])
    changed = ji.walk_forward_predict(X, gross, t["ts"], t["end"], kind, min_train=500)
    # 区切りより後に確定する値を書き換えても、その区切りの半年までの予想は変わらない
    upto = edges <= cut
    np.testing.assert_allclose(changed[upto], base[upto])
    assert np.isnan(base[edges == edges.min()]).all()
    assert np.isfinite(base[edges >= cut]).all()


@pytest.mark.parametrize("kind", ["ridge", "gbm"])
def test_planted_confidence_signal_is_found(kind):
    t = sample()
    X = ji.design_matrix(t, ji.axes_for(t, 600, 30))
    pred = ji.walk_forward_predict(X, t["gross"], t["ts"], t["end"], kind, min_train=500)
    use = ji.take(pred, t["cost"], 0.0)
    seen = np.isfinite(pred)
    net = (t["gross"] - t["cost"]).to_numpy()
    assert net[use].mean() > 0 > net[seen].mean()


def test_take_needs_prediction_above_cost():
    pred = np.array([np.nan, 9.0, 11.0])
    assert ji.take(pred, np.array([10.0, 10.0, 10.0]), 0.0).tolist() == [False, False, True]


def test_design_matrix_without_axes_drops_axis_columns():
    t = sample(200)
    axes = ji.axes_for(t, 600, 30)
    full = ji.design_matrix(t, axes)
    bare = ji.design_matrix(t, None)
    assert {c for c in full.columns if c.startswith("axis_")}
    assert set(full.columns) - set(bare.columns) == {
        c for c in full.columns if c.startswith("axis_")
    }
