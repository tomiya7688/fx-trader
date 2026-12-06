"""時間幅を変えた比較の実行の決まり(日の損益の区間、設計書の表を上書きしない)のテスト。
docs/features/prediction-scoreboard.md の「時間幅を1日にした比較」。"""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "scoreboard_run", Path(__file__).resolve().parents[2] / "scripts/research/scoreboard_run.py"
)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

CONFIG = {"markets": {"fx": {}, "crypto": {}}}


# {
#   "責務": {"test_interval_brackets_mean": "区間が平均を含み、平均の符号を保つ"},
#   "引数": {},
#   "戻り値": []
# }
def test_interval_brackets_mean() -> None:
    money = np.random.default_rng(0).normal(2.0, 5.0, 400)
    got = runner.money_interval(money)
    assert got["low"] < got["mean"] < got["high"]
    assert got["mean"] == float(money.mean())
    assert got["low"] > 0  # 平均2・標準偏差5・400日なら、下限は0を超える


# {
#   "責務": {"test_interval_of_noise_straddles_zero": "平均0の乱数の区間は0をまたぐ"},
#   "引数": {},
#   "戻り値": []
# }
def test_interval_of_noise_straddles_zero() -> None:
    # 平均0でも5%ほどは区間が0を外す。1本の乱数に頼らず、40本の割合で見る
    hits = 0
    for seed in range(40):
        got = runner.money_interval(np.random.default_rng(seed).normal(0.0, 5.0, 400))
        hits += got["low"] < 0 < got["high"]
    assert hits >= 34


# {
#   "責務": {"test_interval_without_finite_days": "有限の日が無ければ空を返し、止まらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_interval_without_finite_days() -> None:
    assert runner.money_interval(np.array([np.nan, np.nan])) == {}
    assert runner.money_interval(np.array([])) == {}


# {
#   "責務": {"test_other_config_does_not_update_doc": "別の設定の比較は設計書の表を更新しない"},
#   "引数": {},
#   "戻り値": []
# }
def test_other_config_does_not_update_doc() -> None:
    names = ["fx", "crypto"]
    assert runner.updates_doc(names, CONFIG, runner.DEFAULT_CONFIG)
    other = runner.ROOT / "config" / "scoreboard_h1440.toml"
    assert not runner.updates_doc(names, CONFIG, other)
    assert not runner.updates_doc(["fx"], CONFIG, runner.DEFAULT_CONFIG)
