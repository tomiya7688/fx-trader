"""良い部分だけを組む手法の物差し（config/good_part_combination.toml）の固定値を確かめるテストです。"""

import tomllib
from datetime import date
from pathlib import Path


# {
#   "責務": {"_load": "物差しの設定を読む"},
#   "戻り値": {"config": "設定の辞書"}
# }
def _load() -> dict:
    path = Path(__file__).resolve().parents[1] / "config" / "good_part_combination.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


# {
#   "責務": "保留の期間が発見より後で、固定の開始日であることを確かめる",
#   "処理": "設定を読み、固定した値と比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_holdout_is_after_discovery_and_matches_the_rule():
    cfg = _load()
    discovery_end = date.fromisoformat(cfg["periods"]["discovery_end"])
    holdout_start = date.fromisoformat(cfg["periods"]["holdout_start"])
    assert discovery_end < holdout_start
    # 保留の開始日は、研究の基準（quant-research）の 2026-08-29 と一致させる
    assert holdout_start == date(2026, 8, 29)


# {
#   "責務": "比べる候補の並びが固定であることを確かめる",
#   "処理": "設定を読み、固定した値と比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_candidates_in_fixed_order():
    cfg = _load()
    assert cfg["compare"]["candidates"] == [
        "best_single",
        "equal_weight",
        "meta_label",
        "shrunk_weight",
        "scene_gate",
        "veto_agree",
        "cost_abstain",
        "scene_size",
        "day_loss_cap",
    ]


# {
#   "責務": "提案が2つの基準と2つの指標で判定されることを確かめる",
#   "処理": "設定を読み、固定した値と比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_each_proposal_must_beat_both_baselines_on_both_metrics():
    cfg = _load()
    assert cfg["judge"]["must_beat"] == ["best_single", "equal_weight"]
    assert cfg["judge"]["metrics"] == ["daily_win_rate", "cost_after_yen_per_year"]
    assert cfg["judge"]["proposals"] == [
        "meta_label",
        "shrunk_weight",
        "scene_gate",
        "veto_agree",
        "cost_abstain",
        "scene_size",
        "day_loss_cap",
    ]


# {
#   "責務": "全提案に層があり、勝ち方の層があることを確かめる",
#   "処理": "設定を読み、固定した値と比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_every_proposal_has_a_layer_and_winning_layer_exists():
    cfg = _load()
    layers = cfg["judge"]["layer"]
    assert set(layers) == set(cfg["judge"]["proposals"])
    assert set(layers.values()) <= {"prediction", "winning"}
    assert "winning" in layers.values()
