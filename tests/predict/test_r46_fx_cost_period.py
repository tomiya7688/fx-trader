import importlib.util
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

from fx_trader.costs import load_fx_cost_model

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "r46", ROOT / "scripts/research/r46_fx_cost_period.py"
)
r46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r46)


# {
#   "責務": {"_profile": "全部の時が同じ価格差の表の行を作る"},
#   "引数": {"bp": "価格差(bp)"},
#   "戻り値": ["median_bp、p75_bp、count の列"]
# }
def _profile(bp: float) -> dict:
    return {"median_bp": [bp] * 24, "p75_bp": [bp + 1] * 24, "count": [100] * 24}


# {
#   "責務": {"_ms": "日付の0時(UTC)をミリ秒にする"},
#   "引数": {"day": "日付の文字列"},
#   "戻り値": ["ミリ秒"]
# }
def _ms(day: str) -> int:
    return int(np.datetime64(day, "ms").astype(np.int64))


# {
#   "責務": {
#     "test_variant_model_uses_the_variant_spread": "差し替えた表の価格差と正本の手数料を使う"
#   },
#   "引数": ["pytestの一時フォルダ"],
#   "戻り値": []
# }
def test_variant_model_uses_the_variant_spread(tmp_path):
    profiles = {"MXN_JPY": _profile(7.0), "USD_JPY": _profile(1.0)}
    out = r46.variant_dir(ROOT / "config", profiles, ("2025-12-05", "2026-12-05"), tmp_path / "v")
    model = load_fx_cost_model(out, slip_roundtrip_bp=0.0)
    base = load_fx_cost_model(ROOT / "config", slip_roundtrip_bp=0.0)
    got = model.table(["MXN_JPY"], [0], 0, 1e5, venue="gmo_fx")
    ref = base.table(["MXN_JPY"], [0], 0, 1e5, venue="gmo_fx")
    assert got["spread_bp"].iloc[0] == pytest.approx(7.0)
    assert got["fee_bp"].iloc[0] == pytest.approx(ref["fee_bp"].iloc[0])


# {
#   "責務": {"test_variant_dir_leaves_the_canonical_table": "正本の表は書き換えない"},
#   "引数": ["pytestの一時フォルダ"],
#   "戻り値": []
# }
def test_variant_dir_leaves_the_canonical_table(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    for name in ("gmo_symbols.toml", "cost_model.toml", "spread_profile_gmo_fx_jst.toml"):
        shutil.copy(ROOT / "config" / name, config / name)
    before = (config / "spread_profile_gmo_fx_jst.toml").read_bytes()
    r46.variant_dir(config, {"MXN_JPY": _profile(7.0)}, ("a", "b"), tmp_path / "v")
    assert (config / "spread_profile_gmo_fx_jst.toml").read_bytes() == before
    with pytest.raises(ValueError):
        r46.variant_dir(config, {"MXN_JPY": _profile(7.0)}, ("a", "b"), config)


# {
#   "責務": {
#     "test_yearly_model_picks_the_table_of_the_trade_year":
#       "取引の年の表を使い、行の順を保ち、表のない年は予備の表を使う"
#   },
#   "引数": ["pytestの一時フォルダ"],
#   "戻り値": []
# }
def test_yearly_model_picks_the_table_of_the_trade_year(tmp_path):
    def model(bp, name):
        out = r46.variant_dir(
            ROOT / "config", {"MXN_JPY": _profile(bp)}, ("a", "b"), tmp_path / name
        )
        return load_fx_cost_model(out, slip_roundtrip_bp=0.0)

    yearly = r46.YearlyModel(
        {2024: model(2.0, "y2024"), 2026: model(6.0, "y2026")}, model(9.0, "f")
    )
    ts = [_ms("2026-03-01"), _ms("2024-03-01"), _ms("2020-03-01"), _ms("2025-12-31")]
    got = yearly.table(["MXN_JPY"] * 4, ts, 0, 1e5, venue="gmo_fx")
    assert got["spread_bp"].tolist() == [6.0, 2.0, 9.0, 9.0]
    assert got.index.tolist() == [0, 1, 2, 3]


# {
#   "責務": {"test_yearly_model_broadcasts_a_single_time": "1つの時刻を全部の行へ広げる"},
#   "引数": ["pytestの一時フォルダ"],
#   "戻り値": []
# }
def test_yearly_model_broadcasts_a_single_time(tmp_path):
    out = r46.variant_dir(ROOT / "config", {"USD_JPY": _profile(3.0)}, ("a", "b"), tmp_path / "v")
    model = load_fx_cost_model(out, slip_roundtrip_bp=0.0)
    yearly = r46.YearlyModel({}, model)
    got = yearly.table(["USD_JPY"] * 3, 0, 0, 1e6, venue="gmo_fx", spread_in_price=True)
    assert got["spread_bp"].tolist() == [0.0, 0.0, 0.0]
    assert len(got) == 3


# {
#   "責務": {
#     "test_swapped_loader_is_restored_after_errors": "差し替えた読み込みは、失敗しても元へ戻る"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_swapped_loader_is_restored_after_errors():
    mod = types.SimpleNamespace(load_fx_cost_model="original")
    seen = []
    with pytest.raises(RuntimeError):
        with r46.swapped([mod], lambda slip: seen.append(slip) or "model"):
            assert mod.load_fx_cost_model(slip_roundtrip_bp=2.0) == "model"
            raise RuntimeError("stop")
    assert seen == [2.0]
    assert mod.load_fx_cost_model == "original"


# {
#   "責務": {
#     "test_table_gap_reports_the_largest_difference":
#       "表の差の最大を返し、片方だけの欠けは無限大にする"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_table_gap_reports_the_largest_difference():
    base = {"MXN_JPY": _profile(2.0)}
    same = {"MXN_JPY": _profile(2.0004)}
    assert r46.table_gap(same, base) == pytest.approx(0.0004, abs=1e-9)
    both = {"MXN_JPY": _profile(2.0)}
    both["MXN_JPY"]["median_bp"][5] = float("nan")
    assert r46.table_gap(both, base) == float("inf")
    ref = {"MXN_JPY": _profile(2.0)}
    ref["MXN_JPY"]["median_bp"][5] = float("nan")
    assert r46.table_gap(both, ref) == 0.0


# {
#   "責務": {
#     "test_anchor_gap_compares_every_expected_leaf": "公開の値の全部の項目を、相対の差で比べる"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_anchor_gap_compares_every_expected_leaf():
    ours = {"a": {"x": 100.0, "y": 0.5, "w": "候補", "extra": 9.0}}
    assert r46.anchor_gap(ours, {"a": {"x": 100.0, "y": 0.5, "w": "候補"}}) == 0.0
    assert r46.anchor_gap(ours, {"a": {"x": 101.0}}) == pytest.approx(1 / 101)
    assert r46.anchor_gap(ours, {"a": {"y": 0.4}}) == pytest.approx(0.1)
    assert r46.anchor_gap(ours, {"a": {"z": 1.0}}) == float("inf")
    assert r46.anchor_gap(ours, {"a": {"w": "保留"}}) == float("inf")


# {
#   "責務": {
#     "test_unchanged_sections_names_the_sections_without_a_difference":
#       "直近の表で値が1つも変わらない節の名前を返す"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_unchanged_sections_names_the_sections_without_a_difference():
    full = {"a": {"x": {"円": 1.0, "判定": "合格"}}, "b": {"y": 2.0}}
    recent = {"a": {"x": {"円": 0.9, "判定": "合格"}}, "b": {"y": 2.0}}
    assert r46.unchanged_sections(full, recent) == ["b"]
    assert r46.unchanged_sections(full, {"a": recent["a"], "b": {"y": 1.0}}) == []
