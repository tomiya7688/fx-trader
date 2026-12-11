# {
#   "責務": {"test_good_part_cost_abstain": "費用の見送りの閾値とマスクを検査する"}
# }
import pytest

from fx_trader.predict.good_part import cost_abstain_mask, cost_abstain_threshold


# {
#   "責務": {"test_threshold_is_median_of_discovery": "閾値が中央値になることを確かめる"},
#   "処理": "奇数個と偶数個の両方で中央値を計算し、期待値と比べる",
#   "引数": {},
#   "戻り値": [],
#   "エラー": {"AssertionError": "中央値が一致しない場合"}
# }
def test_threshold_is_median_of_discovery():
    assert cost_abstain_threshold([1.0, 3.0, 2.0]) == 2.0
    assert cost_abstain_threshold([1.0, 2.0, 3.0, 4.0]) == 2.5


# {
#   "責務": {"test_threshold_ignores_holdout": "閾値が発見期間だけで決まることを確かめる"},
#   "処理": "検証期間の大きい費用を別に持っていても、閾値が変わらないことを確かめる",
#   "引数": {},
#   "戻り値": [],
#   "エラー": {"AssertionError": "検証期間の値が閾値に混入した場合"}
# }
def test_threshold_ignores_holdout():
    discovery = [1.0, 3.0, 2.0]
    holdout = [100.0, 200.0, 300.0]
    threshold = cost_abstain_threshold(discovery)
    # 検証期間の値は関数の引数に渡さないので、閾値は発見期間の中央値のまま
    assert threshold == 2.0
    # 検証期間の値を含めた場合は中央値が変わる。これは別の計算であり、閾値として使ってはいけない
    assert cost_abstain_threshold(discovery + holdout) != threshold
    assert cost_abstain_threshold(discovery) == 2.0


# {
#   "責務": {"test_mask_allows_equal_and_below": "同値は許可し、超過は禁止することを確かめる"},
#   "処理": "閾値と同値・下回り・上回りを含む費用列でマスクを作り、真偽と長さを検査する",
#   "引数": {},
#   "戻り値": [],
#   "エラー": {"AssertionError": "マスクの真偽や長さが期待と違う場合"}
# }
def test_mask_allows_equal_and_below():
    costs = [1.0, 2.0, 2.5, 0.5]
    mask = cost_abstain_mask(costs, 2.0)
    assert mask == [True, True, False, True]
    assert len(mask) == len(costs)


# {
#   "責務": {"test_empty_discovery_raises": "発見期間が空のとき例外になることを確かめる"},
#   "処理": "空の費用列で閾値を求め、ValueErrorになることを確認する",
#   "引数": {},
#   "戻り値": [],
#   "エラー": {"AssertionError": "ValueErrorが上がらない場合"}
# }
def test_empty_discovery_raises():
    with pytest.raises(ValueError):
        cost_abstain_threshold([])


# {
#   "責務": {"test_empty_costs_returns_empty": "空の費用は空のマスクになることを確かめる"},
#   "処理": "空の費用列でマスクを作り、空リストを得ることを確認する",
#   "引数": {},
#   "戻り値": [],
#   "エラー": {"AssertionError": "空でない結果が返る場合"}
# }
def test_empty_costs_returns_empty():
    assert cost_abstain_mask([], 2.0) == []
