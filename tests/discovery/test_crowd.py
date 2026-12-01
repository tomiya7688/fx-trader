import numpy as np

from fx_trader.strategies.discovered_crowd import CrowdFade, crowd_fade_position, crowd_z


def test_position_fades_the_crowd():
    assert crowd_fade_position(1.5) == -1
    assert crowd_fade_position(-1.5) == 1
    assert crowd_fade_position(0.2) == 0
    assert crowd_fade_position(float("nan")) == 0


def test_z_needs_history_and_excludes_current():
    assert np.isnan(crowd_z([1.0, 2.0], 3.0, min_periods=5))
    h = list(np.linspace(1.0, 2.0, 400))
    z = crowd_z(h, 3.0, min_periods=300)
    assert z > 3  # 基準に今の値が入っていないので、外れ値が大きく出る


def test_crowd_fade_does_not_use_future():
    rng = np.random.default_rng(1)
    v = rng.normal(1.0, 0.1, 800)
    a, b = CrowdFade(), CrowdFade()
    pa = [a.update(x) for x in v]
    v2 = v.copy()
    v2[600:] += 5  # 後半だけ変える
    pb = [b.update(x) for x in v2]
    assert pa[:600] == pb[:600]


def test_window_is_bounded():
    c = CrowdFade(window=50)
    for x in np.arange(200.0):
        c.update(x)
    assert len(c.hist) == 50
