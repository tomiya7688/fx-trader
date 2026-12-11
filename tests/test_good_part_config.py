"""良い部分だけを組む手法の物差し（config/good_part_combination.toml）の固定値を確かめるテストです。"""

import importlib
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


# {
#   "責務": "設定の版が2であることを確かめる",
#   "処理": "設定を読み、version の値を比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_config_version_is_2():
    assert _load()["version"] == 2


# {
#   "責務": "多重検定の分母が提案の数と一致することを確かめる",
#   "処理": "設定を読み、trials と judge.proposals の件数を比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_trials_equals_number_of_proposals():
    cfg = _load()
    assert cfg["multiple_testing"]["trials"] == len(cfg["judge"]["proposals"]) == 7


# {
#   "責務": "有意水準が補正の前の値0.05であることを確かめる",
#   "処理": "設定を読み、multiple_testing.alpha を比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_alpha_is_0_05():
    assert _load()["multiple_testing"]["alpha"] == 0.05


# {
#   "責務": "指標の元手が10万円であることを確かめる",
#   "処理": "設定を読み、metrics_definition.capital_yen を比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_capital_is_100000_yen():
    assert _load()["metrics_definition"]["capital_yen"] == 100000


# {
#   "責務": "資産ごとの年間の日数が固定の値であることを確かめる",
#   "処理": "設定を読み、days_per_year の fx・crypto・equity を比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_days_per_year_per_asset():
    days = _load()["metrics_definition"]["days_per_year"]
    assert days == {"fx": 260, "crypto": 365, "equity": 252}


# {
#   "責務": "判定の段の候補と採用の条件が固定の文字列であることを確かめる",
#   "処理": "設定を読み、decision の candidate と adopt を比べる",
#   "引数": {},
#   "戻り値": []
# }
def test_decision_rules_match_fixed_text():
    decision = _load()["decision"]
    assert decision["candidate"] == "beats_both_baselines_on_both_metrics"
    assert decision["adopt"] == "candidate_and_yen_p_below_alpha_over_trials"


# {
#   "責務": "日の勝率の定義が実在する関数を指すことを確かめる",
#   "処理": "daily_win_rate の文字列を module と関数名に分け、importlib で読んで属性を確認する",
#   "引数": {},
#   "戻り値": [],
#   "エラー": {"ImportError": "モジュールが読めない場合", "AssertionError": "関数が無い場合"}
# }
def test_daily_win_rate_points_to_existing_function():
    target = _load()["metrics_definition"]["daily_win_rate"]
    module_name, func_name = target.rsplit(".", 1)
    module = importlib.import_module(module_name)
    assert callable(getattr(module, func_name))
