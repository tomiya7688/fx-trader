"""流れを後ろへ延ばした版が、元の期間を再現するかの検査。"""

import pandas as pd
import pytest

from fx_trader.integration.stream_extension import reproduced, with_cost


# {
#   "責務": {"frame": "検査用の流れの表を作る"},
#   "引数": {"rows": "(流れ, 日, 損益bp, 取引数)の並び"},
#   "戻り値": {"table": "流れの表"}
# }
def frame(rows):
    return pd.DataFrame(rows, columns=["stream", "day", "pnl_bp", "trades"])


OLD = frame([("a", 1, 1.0, 1), ("a", 2, -2.0, 2), ("b", 1, 3.0, 1), ("b", 2, 4.0, 1)])


# {
#   "責務": {"test_identical_overlap_is_reproduced":
#     "元の期間が同じなら、後ろの日が増えても再現とする検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_identical_overlap_is_reproduced():
    new = pd.concat([OLD, frame([("a", 3, 9.0, 1), ("b", 3, -9.0, 1)])])
    assert reproduced(OLD, new, upto_day=2) == {"a": True, "b": True}


# {
#   "責務": {"test_changed_past_value_or_days_is_refused": "過去の値や日の違いを拒む検査"},
#   "引数": {},
#   "戻り値": []
# }
def test_changed_past_value_or_days_is_refused():
    value = frame([("a", 1, 1.0, 1), ("a", 2, -2.5, 2), ("b", 1, 3.0, 1), ("b", 2, 4.0, 3)])
    assert reproduced(OLD, value, upto_day=2) == {"a": False, "b": False}
    days = frame([("a", 1, 1.0, 1), ("b", 1, 3.0, 1), ("b", 2, 4.0, 1), ("b", 0, 0.0, 0)])
    assert reproduced(OLD, days, upto_day=2) == {"a": False, "b": False}


# {
#   "責務": {"test_tail_after_cut_is_ignored_and_missing_stream_refused":
#     "後の日は比べず、欠けは拒む"},
#   "引数": [],
#   "戻り値": []
# }
def test_tail_after_cut_is_ignored_and_missing_stream_refused():
    new = frame([("a", 1, 1.0, 1), ("a", 2, 99.0, 9)])
    assert reproduced(OLD, new, upto_day=1) == {"a": True, "b": False}


# {
#   "責務": {"test_with_cost_splits_net_and_cost":
#     "費用の前の版との差が費用になり、建て方が違う版は誤りになることの検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_with_cost_splits_net_and_cost():
    net = pd.DataFrame(
        {"stream": ["a", "a"], "day": [1, 2], "pnl_bp": [1.0, -3.0], "trades": [1, 2]}
    )
    gross = net.assign(pnl_bp=[2.0, -1.0])
    out = with_cost(net, gross.iloc[::-1])
    assert out.cost_bp.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="建て方"):
        with_cost(net, gross.assign(trades=[1, 3]))
    with pytest.raises(ValueError, match="建て方"):
        with_cost(net, gross.iloc[:1])
    with pytest.raises(ValueError, match="費用が負"):
        with_cost(gross, net)
