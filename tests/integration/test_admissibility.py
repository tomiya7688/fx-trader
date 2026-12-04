"""統合の入力にしてよい流れの台帳の検査。"""

from pathlib import Path

import pytest

from fx_trader.integration import admissibility as ad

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
