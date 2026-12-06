import numpy as np

from fx_trader.flows import currency_resid as cr

CUR = ["USD", "EUR", "JPY", "AUD"]
PAIRS = [("USD", "JPY"), ("EUR", "JPY"), ("EUR", "USD"), ("AUD", "USD"), ("AUD", "JPY")]


def _strength_returns(rng, n):
    s = rng.normal(size=(n, len(CUR)))
    a = cr.design_matrix(PAIRS, CUR)
    return s @ a.T, a


def test_design_matrix_signs():
    """基軸が正、決済が負で、各行の合計は0です。"""
    a = cr.design_matrix(PAIRS, CUR)
    assert a[0].tolist() == [1, 0, -1, 0]
    assert a.sum(axis=1).tolist() == [0] * len(PAIRS)


def test_zero_residual_when_only_strengths_move():
    """通貨の強さだけで動くなら、残りは0です。"""
    rng = np.random.default_rng(0)
    r, a = _strength_returns(rng, 50)
    assert np.allclose(cr.residuals(r, a), 0.0, atol=1e-9)


def test_idiosyncratic_move_shows_in_that_pair():
    """1つの組だけの固有の動きは、その組の残りに同じ符号で出ます。"""
    rng = np.random.default_rng(1)
    r, a = _strength_returns(rng, 50)
    r[:, 3] += 5.0
    e = cr.residuals(r, a)
    assert (e[:, 3] > 0).all()
    # 自由度は5組-3(通貨4-合計0)=2。残りは 5×(1-ハット)=1.875 になる
    assert abs(e[:, 3].mean() - 1.875) < 1e-9


def test_strength_part_cancels():
    """強さの分を足しても、残りは変わりません。"""
    rng = np.random.default_rng(2)
    r, a = _strength_returns(rng, 20)
    noise = rng.normal(size=r.shape)
    shift = rng.normal(size=(20, len(CUR))) @ a.T
    assert np.allclose(cr.residuals(r + noise + shift, a), cr.residuals(noise, a), atol=1e-9)


def test_missing_pair_gives_nan():
    """欠けた組の残りはNaNで、強さが決まらない行はすべてNaNです。"""
    rng = np.random.default_rng(3)
    r, a = _strength_returns(rng, 6)
    r[0, 2] = np.nan
    r[1, :4] = np.nan
    e = cr.residuals(r, a)
    assert np.isnan(e[0, 2]) and np.isfinite(e[0, [0, 1, 3, 4]]).all()
    assert np.isnan(e[1]).all()


def test_no_lookahead_in_residuals():
    """先の行を書き換えても、過去の行の残りは変わりません。"""
    rng = np.random.default_rng(4)
    r, a = _strength_returns(rng, 40)
    r += rng.normal(size=r.shape)
    base = cr.residuals(r, a)
    r2 = r.copy()
    r2[30:] = rng.normal(size=r2[30:].shape) * 100
    assert np.array_equal(cr.residuals(r2, a)[:30], base[:30], equal_nan=True)


def test_trailing_std_excludes_current_row():
    """標準偏差はその行を含めず、先を変えても過去は変わりません。"""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(60, 3))
    base = cr.trailing_std(x, 10, 5)
    x2 = x.copy()
    x2[40:] = 1e6
    assert np.array_equal(cr.trailing_std(x2, 10, 5)[:40], base[:40], equal_nan=True)
    assert np.isnan(base[:5]).all() and np.isfinite(base[5:]).all()


def test_pick_largest_and_fade():
    """絶対値が最大の組を選び、正なら売り、負なら買いです。"""
    z = np.array([[0.5, -3.0, 2.0], [1.0, 2.0, 2.5], [np.nan, np.nan, np.nan]])
    pair, side = cr.pick(z, 0.0)
    assert pair.tolist() == [1, 2, -1]
    assert side.tolist() == [1.0, -1.0, 0.0]


def test_pick_threshold():
    """閾値に届かない行は建てません。"""
    z = np.array([[0.5, -1.9], [0.1, 2.0]])
    pair, side = cr.pick(z, 2.0)
    assert pair.tolist() == [-1, 1] and side.tolist() == [0.0, -1.0]
