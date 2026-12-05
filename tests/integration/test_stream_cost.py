"""流れの名前から、作る台本が引いた1取引の費用を読む処理の検査。"""

import pytest

from fx_trader.integration.stream_cost import fee_bp


# {
#   "責務": {"test_fee_follows_traded_coin": "名前の最後の銘柄の費用が返ることの検査"},
#   "引数": {"name": "流れの名前", "fee": "1往復の費用(bp)"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("name", "fee"),
    [
        ("newC_dvol|dvolchg_BTC_ETH_z2_h240", 5.7),
        ("newC_cb|cbprem_binance_XRP_z2_trend_h60", 4.1),
        ("newB_revert|SOL_mom_k15_z2.0", 11.1),
        ("newB_posit|DOGE_posit_gls_contra", 8.1),
        ("newB_basis2|BTC_basis2_z2.0_h60", 2.7),
    ],
)
def test_fee_follows_traded_coin(name, fee):
    assert fee_bp(name) == pytest.approx(fee)


# {
#   "責務": {"test_unknown_cost_returns_none": "表が当てはまらない束は値を返さない検査"},
#   "引数": {"name": "流れの名前"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "name",
    [
        "ml_walkforward|ml:eqidx_gbm_wf",
        "newB_pair|BTCETH_pair_z2.0_h60",
        "newB_fx|USD_JPY_gotobi_long",
        "literature_26plus|lit:donchian_turtle:1306.T",
        "newC_pool|pool_BTC_ETH",
    ],
)
def test_unknown_cost_returns_none(name):
    assert fee_bp(name) is None
