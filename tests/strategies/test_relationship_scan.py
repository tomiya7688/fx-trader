# ruff: noqa: E501
# {
#   "責務": {"test_relationship_scan": "関係の測定部品(結合・向き・損益・検定・流れ化)を、人工データで確かめる"}
# }
import numpy as np

from fx_trader.strategies.relationship_scan import (
    asof_values,
    evaluate,
    pnl_after_cost,
    positions,
    to_stream,
    walk_forward_direction,
)


# {
#   "責務": {"test_asof_no_future": "asof結合が、時刻以前の最後の値だけを返し、未来の値を返さないこと"},
#   "引数": {}, "戻り値": []
# }
def test_asof_no_future():
    v = asof_values([10, 20, 30], [1.0, 2.0, 3.0], [5, 10, 25, 99], lag_ms=0)
    assert np.isnan(v[0]) and v[1] == 1.0 and v[2] == 2.0 and v[3] == 3.0
    w = asof_values([10, 20, 30], [1.0, 2.0, 3.0], [25], lag_ms=10)
    assert w[0] == 1.0


# {
#   "責務": {"test_walk_forward_uses_past_only": "逐次の向きが、その日の結果を使わず、過去の正の関係を+1と学ぶこと"},
#   "引数": {}, "戻り値": []
# }
def test_walk_forward_uses_past_only():
    rng = np.random.default_rng(0)
    s = rng.normal(size=300)
    r = 2 * s + rng.normal(size=300) * 0.1
    d = walk_forward_direction(s, r, min_n=50)
    assert (d[:50] == 0).all() and (d[60:] == 1).all()
    r2 = r.copy()
    r2[299] = -1e6  # 最後の日の結果を壊しても、その日の向きは変わらない
    assert walk_forward_direction(s, r2, min_n=50)[299] == d[299]


# {
#   "責務": {"test_pnl_cost": "費用は建てた日だけ引かれ、見送りは0になること"},
#   "引数": {}, "戻り値": []
# }
def test_pnl_cost():
    pos = positions([1.0, -2.0, 0.0, np.nan], direction=1.0, thr=0.0)
    pnl, act = pnl_after_cost(pos, [10, 10, 10, 10], cost_bp=3)
    assert list(pnl) == [7, -13, 0, 0] and list(act) == [True, True, False, False]


# {
#   "責務": {"test_evaluate_detects_signal": "本物の関係は有意になり、無関係は有意にならないこと(標本300)"},
#   "引数": {}, "戻り値": []
# }
def test_evaluate_detects_signal():
    rng = np.random.default_rng(1)
    s = rng.normal(size=600)
    good, *_ = evaluate("good", s, 5 * s + rng.normal(size=600), 1.0)
    bad, *_ = evaluate("bad", s, rng.normal(size=600), 1.0)
    assert good.p_bonf < 0.01 and good.win > 0.7
    assert bad.p_bonf > 0.05


# {
#   "責務": {"test_to_stream": "稼働日だけの流れになり、取引数が1であること"},
#   "引数": {}, "戻り値": []
# }
def test_to_stream():
    st = to_stream("x", "g", [1, 2, 3], [1.0, 2.0, 3.0], [True, False, True])
    assert list(st.days) == [1, 3] and list(st.trades) == [1, 1]


# {
#   "責務": {"test_intraday_aggregation": "足ごとの取引を日に足して、日単位の稼働日数になること"},
#   "引数": {}, "戻り値": []
# }
def test_intraday_aggregation():
    rng = np.random.default_rng(2)
    n = 400
    s = rng.normal(size=n)
    days = np.arange(n) // 4  # 1日4本
    rep, pnl, act, ud = evaluate("i", s, 3 * s + rng.normal(size=n), 0.5, days=days)
    assert rep.n == 100 and len(pnl) == 100 and len(ud) == 100
