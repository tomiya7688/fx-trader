"""手法の信頼の軸(integration/reliability_axes.py)のテスト。"""

import numpy as np

from fx_trader.integration import reliability_axes as ra


# {
#   "責務": {"_table": "テスト用の判断の表(時刻順)を作る"},
#   "引数": {"n": "件数", "seed": "乱数の種", "edge": "自信が高いほど当たる強さ"},
#   "戻り値": ["判断の表(辞書)"]
# }
def _table(n=2000, seed=0, edge=2.0):
    r = np.random.default_rng(seed)
    conf = r.uniform(0.0, 1.0, n)
    net = r.normal(0, 10, n) + edge * 10 * (conf - 0.5)
    return {
        "ts": np.arange(n, dtype=float),
        "dir": np.where(r.random(n) < 0.5, 1.0, -1.0),
        "conf": conf,
        "net": net,
        "decided": np.arange(n, dtype=float) + 5.0,
    }


def test_axes_use_only_decided_rows():
    t = _table()
    a = ra.axes_at(t, now=1000.0)
    t2 = {k: v.copy() for k, v in t.items()}
    t2["net"][1100:] = 1e6  # 確定がnowより後の行を書き換える
    b = ra.axes_at(t2, now=1000.0)
    assert a == b


def test_basic_axes_hand_example():
    t = {
        "ts": np.arange(6, dtype=float),
        "dir": np.ones(6),
        "conf": np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1]),
        "net": np.array([10.0, 10.0, -5.0, -5.0, 10.0, -100.0]),
        "decided": np.arange(6, dtype=float),
    }
    a = ra.axes_at(t, now=10.0, big_q=0.2)
    assert a["n"] == 6
    assert abs(a["hit"] - 3 / 6) < 1e-9  # net>0 が3件
    assert abs(a["misjudge"] - 3 / 6) < 1e-9
    assert a["big_fail_mean"] == -100.0  # 下位20%(1件)の平均
    assert a["worst"] == -100.0
    assert abs(a["payoff"] - (10.0 / (110.0 / 3))) < 1e-9


def test_calibration_slope_is_high_when_confidence_predicts_wins():
    r = np.random.default_rng(1)
    n = 6000
    conf = r.uniform(0, 1, n)
    win = r.random(n) < conf  # 自信がそのまま当たる確率
    t = {
        "ts": np.arange(n, dtype=float),
        "dir": np.ones(n),
        "conf": conf,
        "net": np.where(win, 5.0, -5.0),
        "decided": np.arange(n, dtype=float),
    }
    a = ra.axes_at(t, now=1e9)
    assert 0.8 < a["calib_slope"] < 1.2
    assert a["conf_rank_corr"] > 0.4
    flat = dict(t, conf=np.full(n, 0.5))
    assert ra.axes_at(flat, now=1e9)["conf_spread"] == 0.0


def test_overconfidence_detects_high_conf_failures():
    n = 1000
    conf = np.linspace(0, 1, n)
    net = np.where(conf > 0.8, -5.0, 5.0)  # 自信が高いほど外す
    t = {
        "ts": np.arange(n, dtype=float),
        "dir": np.ones(n),
        "conf": conf,
        "net": net,
        "decided": np.arange(n, dtype=float),
    }
    a = ra.axes_at(t, now=1e9)
    assert a["overconf"] > 0.4  # 上位の誤判定率が全体より高い
    assert a["conf_rank_corr"] < 0


def test_marginal_contribution_matches_manual():
    r = np.random.default_rng(2)
    x = r.normal(1.0, 5.0, (300, 3))
    full = ra.portfolio_stats(x, np.array([1.0, 1.0, 1.0]) / 3)
    without0 = ra.portfolio_stats(x[:, 1:], np.array([1.0, 1.0]) / 2)
    m = ra.marginal_contribution(x, np.array([1.0, 1.0, 1.0]) / 3)
    assert abs(m[0] - (full["mean"] - without0["mean"])) < 1e-12
    assert m.shape == (3,)


def test_error_correlation_and_agreement():
    n = 2000
    r = np.random.default_rng(3)
    d1 = np.where(r.random(n) < 0.5, 1.0, -1.0)
    d2 = d1.copy()
    net1 = r.normal(0, 1, n)
    out = ra.pair_axes(d1, d2, net1, net1)
    assert out["agree"] == 1.0
    assert out["err_corr"] > 0.99
    opp = ra.pair_axes(d1, -d1, net1, net1)
    assert opp["agree"] == 0.0


def test_drift_negative_when_recent_worse():
    n = 400
    net = np.r_[np.full(300, 5.0), np.full(100, -5.0)]
    t = {
        "ts": np.arange(n, dtype=float),
        "dir": np.ones(n),
        "conf": np.full(n, 0.5),
        "net": net,
        "decided": np.arange(n, dtype=float),
    }
    a = ra.axes_at(t, now=1e9, recent=100)
    assert a["drift"] < 0
    assert a["half_sign_agree"] == 0.0 or a["half_sign_agree"] == 1.0
