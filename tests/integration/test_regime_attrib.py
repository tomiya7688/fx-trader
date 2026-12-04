"""配分の差の円を、束と局面へ分ける部品の検査。"""

import numpy as np

from fx_trader.integration import regime_alloc as ra
from fx_trader.integration import regime_attrib as at


# {
#   "責務": {"_data": "乱数の損益、局面、束の名前を作る"},
#   "引数": [],
#   "戻り値": {"m": "日×流れの損益", "label": "日ごとの局面", "bundles": "流れごとの束"}
# }
def _data():
    rng = np.random.default_rng(7)
    m = rng.normal(0.5, 10.0, (700, 5))
    m[rng.random(m.shape) < 0.2] = np.nan
    return m, rng.integers(0, 3, 700), np.array(["fx", "fx", "crypto", "crypto", "stock"])


def test_contributions_add_up_to_portfolio():
    m, label, bundles = _data()
    for kind in ("Fu", *ra.VARIANTS):
        w, denom = ra.weights(kind, m, label)
        names, part = at.bundle_pnl(m, w, denom, bundles)
        assert list(names) == ["crypto", "fx", "stock"]
        assert np.allclose(part.sum(axis=1), ra.portfolio(m, w, denom)), kind


def test_difference_table_splits_by_regime_and_bundle():
    m, label, bundles = _data()
    base = ra.weights("Fu", m, label)
    other = ra.weights("V1", m, label)
    rows = at.difference_table(m, base, other, bundles, label, start=500)
    total = sum(r["diff"] for r in rows)
    direct = ra.portfolio(m, *other)[500:].sum() - ra.portfolio(m, *base)[500:].sum()
    assert np.isclose(total, direct)
    pick = next(r for r in rows if r["bundle"] == "fx" and r["regime"] == 1)
    names, a = at.bundle_pnl(m, *base, bundles)
    _, b = at.bundle_pnl(m, *other, bundles)
    j = list(names).index("fx")
    days = np.arange(500, 700)
    days = days[label[days] == 1]
    assert pick["days"] == len(days)
    assert np.isclose(pick["diff"], (b[days, j] - a[days, j]).sum())
    assert np.isclose(pick["base"] + pick["diff"], pick["other"])
