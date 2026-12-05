"""統合の入力にしてよい流れの台帳の検査。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fx_trader.integration import admissibility as ad
from fx_trader.integration.streams import Stream

_STREAMS = Path(__file__).resolve().parents[2] / "results" / "streams"


# {
#   "責務": {"test_known_invalid_streams_are_refused": "無効な束が版に入らない検査"},
#   "引数": {"name": "流れの名前"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "name",
    [
        "crypto_leadlag_multi_fee0|BTC_flow",
        "ll25_spot_fee0|BTC_spot_flow",
        "ll25_lev_sp0|BTC_lev_flow",
        "ll25_lev_sp50_ext|BTC_lev_flow",
        "newB_basis|SOL_basis_z2.0_h15",
    ],
)
def test_known_invalid_streams_are_refused(name):
    assert ad.refusal(name, "known")
    assert ad.refusal(name, "clean")
    assert ad.refusal(name, "all") is None


# {
#   "責務": {"test_spot_short_only_in_clean": "現物の売りを含む流れがcleanで外れることの検査"},
#   "引数": {"name": "流れの名前"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "name",
    ["newB_revert|SOL_mom_k15_z2.0", "literature_26plus|lit:donchian_turtle:gmoSOL"],
)
def test_spot_short_only_in_clean(name):
    assert ad.refusal(name, "known") is None
    assert ad.refusal(name, "clean")


# {
#   "責務": {"test_leverage_streams_stay": "レバレッジや他の市場の流れは残ることの検査"},
#   "引数": {"name": "流れの名前"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "name",
    [
        "newB_revert|BTC_mom_k15_z2.0",
        "ll25_lev_sp100|SOL_lev_flow",
        "literature_26plus|lit:donchian_turtle:1306.T",
    ],
)
def test_leverage_streams_stay(name):
    assert ad.refusal(name, "clean") is None


# {
#   "責務": {
#     "test_two_leg_token_streams_are_refused_in_executable_pools":
#     "トークンの売りと手数料0の仮定を含む金連動トークンの流れが、cleanとstrictで外れる検査"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_two_leg_token_streams_are_refused_in_executable_pools():
    name = "commodity_streams|cmdtok:PAXG_revert_wf_c6"
    assert ad.refusal(name, "known") is None
    reason = ad.refusal(name, "clean")
    assert "トークンの売り" in reason and "手数料0" in reason and "未確認" in reason
    assert "費用がない" not in reason
    assert ad.refusal(name, "strict") == ad.refusal(name, "clean")


# {
#   "責務": {
#     "test_streams_without_generator_are_refused_only_in_strict":
#     "作る処理がない束が、strictでだけ外れる検査"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_streams_without_generator_are_refused_only_in_strict():
    for stream in ("ml:fx_rank_gbm_wf", "ml:eqidx_gbm_wf"):
        name = f"ml_walkforward|{stream}"
        assert ad.refusal(name, "clean") is None
        assert "生成の処理" in ad.refusal(name, "strict")


# {
#   "責務": {"test_every_stream_file_is_registered": "流れのファイルの台帳への登録漏れの検査"},
#   "戻り値": []
# }
def test_every_stream_file_is_registered():
    tags = {
        p.name.split(".")[0]
        for p in _STREAMS.glob("*.csv*")
        if not p.name.startswith("integration_")
    }
    unknown = tags - ad.REGISTERED - set(ad.EXCLUDED_FILES)
    assert not unknown, f"台帳に無い流れのファイル: {sorted(unknown)}"
    with pytest.raises(ValueError):
        ad.refusal("brand_new_file|x", "clean")


# {
#   "責務": {"test_keep_columns": "列の名前から残す列を返すことの検査"},
#   "戻り値": []
# }
def test_keep_columns():
    names = [
        "ll25_spot_fee0|a",
        "newB_revert|SOL_mom_k15_z2.0",
        "newB_revert|BTC_mom_k15_z2.0",
    ]
    assert ad.keep_columns(names, "all") == names
    assert ad.keep_columns(names, "known") == names[1:]
    assert ad.keep_columns(names, "clean") == names[2:]


# {
#   "責務": {"test_overlapping_model_streams_are_scaled": "30分ごとに建てる模型の流れの係数の検査"},
#   "引数": {"name": "流れの名前", "factor": "1取引の大きさの係数"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("name", "factor"),
    [
        ("flow_pm_models|pm1:cr240m:ev:XRP", 1 / 8),
        ("flow_pm_models|pm0:fx60m:logit:USD_JPY", 1 / 2),
        ("base_cr_fx_20|fx240m:GBP_JPY", 1 / 8),
        ("survey_all|fx60m:EUR_JPY", 1 / 2),
        ("impA_60m_fx|fx60m_imp:base:p:AUD_JPY", 1 / 2),
        ("flow_tech|tech:mom6:BTC", 1.0),
        ("newC_xl|xl_XRP_bitbank_L60_th4_h30", 1.0),
    ],
)
def test_overlapping_model_streams_are_scaled(name, factor):
    assert ad.size_factor(name) == factor


# {
#   "責務": {"test_apply_pool_scales_only_executable_pools": "一部の版だけ係数を掛ける検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_apply_pool_scales_only_executable_pools():
    frame = pd.DataFrame(
        {
            "base_cr_fx_20|fx240m:GBP_JPY": [8.0, np.nan],
            "flow_pm_models|pm1:cr240m:ev:XRP": [16.0, 8.0],
            "flow_tech|tech:mom6:BTC": [1.0, 2.0],
        }
    )
    clean = ad.apply_pool(frame, "clean")
    assert list(clean.columns) == ["base_cr_fx_20|fx240m:GBP_JPY", "flow_tech|tech:mom6:BTC"]
    assert clean.iloc[0].tolist() == [1.0, 1.0]
    assert np.isnan(clean.iloc[1, 0])
    # 過去の記録の再現に使う版は、値を変えない
    assert ad.apply_pool(frame, "all").equals(frame)
    assert ad.apply_pool(frame, "known").equals(frame)
    assert frame.iloc[0, 0] == 8.0


# {
#   "責務": {"test_model_crypto_spot_short_is_refused": "模型の暗号資産が現物の売りで外れる検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_model_crypto_spot_short_is_refused():
    for name in ("flow_pm_models|pm0:cr60m:logit:BTC", "flow_pm_models|pm1:cr240m:ev_et:SOL"):
        assert ad.refusal(name, "known") is None
        assert ad.refusal(name, "clean") == "GMO現物の価格で売りを含む"
    assert ad.refusal("flow_pm_models|pm0:fx60m:logit:USD_JPY", "clean") is None


# {
#   "責務": {"test_apply_pool_streams_scales_copies": "流れの一覧でも係数を掛け、元を変えない検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_apply_pool_streams_scales_copies():
    days = np.array([1, 2])
    model = Stream(
        "base_cr_fx_20|fx240m:GBP_JPY", "g", days, np.array([8.0, -16.0]), np.array([9, 9])
    )
    spot = Stream(
        "flow_pm_models|pm1:cr240m:ev:XRP", "g", days, np.array([1.0, 1.0]), np.array([1, 1])
    )
    out = ad.apply_pool_streams([model, spot], "clean")
    assert [s.name for s in out] == [model.name]
    assert out[0].pnl_bp.tolist() == [1.0, -2.0]
    assert out[0].trades.tolist() == [9, 9]
    assert model.pnl_bp.tolist() == [8.0, -16.0]
    assert ad.apply_pool_streams([model, spot], "all") == [model, spot]
