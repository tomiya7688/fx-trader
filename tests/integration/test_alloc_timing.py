"""配分の重み、時期の帰無、固定の偏りと時期の分解が、仕込んだ性質を正しく見分けることを確かめます。"""

import numpy as np
import pandas as pd

from fx_trader.integration import alloc_timing as at


def _noise(t=900, n=20, seed=0, common=0.0, drift=0.0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(t, 1))
    x = np.sqrt(1 - common) * rng.normal(size=(t, n)) + np.sqrt(common) * c + drift
    return pd.DataFrame(x * 100.0)


def _regime(t=1500, n=10, block=400, seed=1):
    """良い時期と悪い時期が長く続く流れ(直近の平均が当日を当てる)。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=100.0, size=(t, n))
    for j in range(n):
        sign = np.repeat(rng.choice([-1.0, 1.0], size=t // block + 2), block)
        off = rng.integers(block)
        x[:, j] += 60.0 * sign[off : off + t]
    return pd.DataFrame(x)


# {
#   "責務": {
#     "test_weights_do_not_use_today_or_later":
#     "後の行を書き換えても前の重みが変わらない"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_weights_do_not_use_today_or_later():
    m = _noise()
    changed = m.copy()
    changed.iloc[600:] = 12345.0
    a, b = at.allocator_scores(m), at.allocator_scores(changed)
    for key in a:
        pd.testing.assert_frame_equal(a[key].iloc[:601], b[key].iloc[:601])


# {
#   "責務": {
#     "test_decomposition_adds_up":
#     "固定の偏りと時期の和が平均の損益に一致する(稼働しない日も含む)"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_decomposition_adds_up():
    m = _noise(common=0.3, drift=0.02)
    m.iloc[:400, 3] = np.nan
    w = at.normalized_weights(m, at.allocator_scores(m)["F"], first=300)
    x = m.loc[w.index]
    parts = at.decompose(w, x)
    pnl = at.portfolio(w, x)
    assert np.isclose(parts["static"].mean() + parts["timing"].mean(), pnl.mean())
    assert np.allclose(parts["static"] + parts["timing"], pnl)


# {
#   "責務": {
#     "test_constant_weights_have_no_timing":
#     "重みが一定なら時期の成分は0"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_constant_weights_have_no_timing():
    x = _noise(t=400, n=5)
    w = pd.DataFrame(0.2, index=x.index, columns=x.columns)
    assert np.allclose(at.decompose(w, x)["timing"], 0.0)


# {
#   "責務": {
#     "test_planted_persistence_is_found":
#     "良い時期が続く流れを仕込むと、時期の帰無を超える"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_planted_persistence_is_found():
    m = _regime()
    w = at.normalized_weights(m, at.allocator_scores(m)["F"], first=300)
    r = at.shift_null(w, m.loc[w.index], min_shift=250)
    assert r["p_sharpe"] < 0.05
    assert at.decompose(w, m.loc[w.index])["timing"].mean() > 0


# {
#   "責務": {
#     "test_noise_is_rarely_found":
#     "持続のない相関した乱数では、有意になる割合が低い"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_noise_is_rarely_found():
    hits = 0
    for seed in range(20):
        m = _noise(t=900, n=15, seed=seed, common=0.4, drift=0.03)
        w = at.normalized_weights(m, at.allocator_scores(m)["F"], first=300)
        hits += at.shift_null(w, m.loc[w.index], min_shift=250)["p_sharpe"] < 0.05
    assert hits <= 4


# {
#   "責務": {
#     "test_independent_roll_inflates_equal_weight":
#     "相関した流れを独立にずらすと、配分の力のない等配分の日シャープが上がる"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_independent_roll_inflates_equal_weight():
    m = _noise(t=800, n=30, common=0.5, drift=0.05)
    real = at.sharpe(at.equal_weight(m))
    rolled = [at.sharpe(at.equal_weight(at.roll_each(m, seed))) for seed in range(20)]
    assert np.median(rolled) > 1.5 * real


# {
#   "責務": {
#     "test_score_shift_keeps_activity":
#     "点が一定なら点をずらしても実際と同じになり、重みをずらすと稼働の違いだけで別の持ち方になる"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_score_shift_keeps_activity():
    m = _noise(t=700, n=6)
    m.iloc[:, :3] += 80.0
    m.iloc[:, 3:] -= 80.0
    m.iloc[m.index % 7 >= 5, :3] = np.nan
    score = pd.DataFrame(1.0, index=m.index, columns=m.columns)
    w = at.normalized_weights(m, score, first=0)
    r = at.score_shift_null(score, m, min_shift=250)
    assert np.isclose(r["null_mean"][0], r["mean"]) and np.isclose(r["null_mean"][2], r["mean"])
    assert at.shift_null(w, m, min_shift=250)["null_mean"][1] < r["mean"] - 5.0
    assert at.lost_mass(w, m, min_shift=250) > 0.05
    x = _noise(t=400, n=5)
    even = pd.DataFrame(0.2, index=x.index, columns=x.columns)
    assert np.allclose(at.fixed_portfolio(even, x), at.portfolio(even, x))


# {
#   "責務": {
#     "test_score_shift_finds_persistence_and_independent_roll_does_not":
#     "持続を仕込むと点をずらす帰無は見つけ、独立にずらす帰無では成績がほぼ残る"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_score_shift_finds_persistence_and_independent_roll_does_not():
    m = _regime()
    x = m.loc[300:]
    score = at.allocator_scores(m)["F"].loc[300:]
    assert at.score_shift_null(score, x, min_shift=250)["p_sharpe"] < 0.05
    real = at.sharpe(at.portfolio(at.normalized_weights(m, at.allocator_scores(m)["F"], 300), x))
    rolled = []
    for seed in range(20):
        r = at.roll_each(m, seed)
        w = at.normalized_weights(r, at.allocator_scores(r)["F"], 300)
        rolled.append(at.sharpe(at.portfolio(w, r.loc[300:])))
    assert np.median(rolled) > 0.75 * real


# {
#   "責務": {
#     "test_fixed_weights_are_biased_upward_on_noise":
#     "持続のない乱数でも、期間の平均の重みは後知恵で良く見え、実際との差は負に偏る"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_fixed_weights_are_biased_upward_on_noise():
    diff = []
    for seed in range(10):
        m = _noise(t=1100, n=40, seed=seed)
        x = m.loc[250:]
        w = at.normalized_weights(m, at.allocator_scores(m)["F"], 250)
        diff.append((at.portfolio(w, x) - at.fixed_portfolio(w, x)).mean())
    assert np.mean(diff) < 0 and np.mean(np.array(diff) < 0) >= 0.8
