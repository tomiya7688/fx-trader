import numpy as np

from fx_trader.integration.residual_scale import abdi_ranaldo_bp, residual_sd


# {
#   "責務": {"test_residual_sd_removes_explained_part": "説明の列で作った列は残りがほぼ0になる"},
#   "引数": [],
#   "戻り値": []
# }
def test_residual_sd_removes_explained_part():
    x = np.arange(20.0).reshape(-1, 1)
    assert residual_sd(3.0 - 2.0 * x[:, 0], x) < 1e-9


# {
#   "責務": {"test_abdi_ranaldo_recovers_bounce": "価格差の分だけ約定が往復する系列で幅を復元する"},
#   "引数": [],
#   "戻り値": []
# }
def test_abdi_ranaldo_recovers_bounce():
    rng = np.random.default_rng(1)
    half = 0.001  # 対数の半値幅(往復で20bp)
    side = rng.choice([-1.0, 1.0], size=(5000, 30))
    price = side * half  # 中値は一定で、約定は買値か売値
    high, low = np.exp(price.max(axis=1)), np.exp(price.min(axis=1))
    close = np.exp(price[:, -1])
    assert abs(abdi_ranaldo_bp(high, low, close) - 20.0) < 1.0
    assert np.isnan(abdi_ranaldo_bp(high[:1], low[:1], close[:1]))
