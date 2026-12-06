"""版の判定が学習の乱数の種でどれだけ揺れるかを測る道具のテスト。docs/features/prediction-scoreboard.md。"""

import argparse
import sys
from pathlib import Path

import pytest

from fx_trader.predict import scoreboard as sb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import scoreboard_seeds as seeds  # noqa: E402


# {
#   "責務": {"_diff": "1つの種の指標の差を作る"},
#   "引数": {"low": "区間の下限", "high": "上限", "recent": "直近の差"},
#   "戻り値": {"table": "全部の主な指標の差"}
# }
def _diff(low: float, high: float, recent: float) -> dict:
    return {name: {"mean": 0.0, "low": low, "high": high, "recent": recent} for name in sb.PRIMARY}


# {
#   "責務": {"test_learner_seed_reaches_both_backends": "種が両方の学習器の設定へ届くこと"},
#   "引数": {},
#   "戻り値": []
# }
def test_learner_seed_reaches_both_backends():
    seen = {}

    class _Fake:
        QuantileDMatrix = staticmethod(lambda x, y: None)

        @staticmethod
        def train(params, data, trees):
            seen.update(params)
            return None

    assert sb.Learner(device="cpu")._sklearn(1000)["random_state"] == 0
    assert sb.Learner(device="cpu", seed=7)._sklearn(1000)["random_state"] == 7
    learner = sb.Learner(device="cpu", seed=7)
    learner._xgb = _Fake
    learner._boost(None, [0.0] * 10, {})

    assert seen["seed"] == 7


# {
#   "責務": {"test_summary_counts_passes_and_worsenings": "種ごとの合格と悪化の数を数えること"},
#   "引数": {},
#   "戻り値": []
# }
def test_summary_counts_passes_and_worsenings():
    by_seed = [
        {"crypto": _diff(0.1, 0.3, 0.2)},
        {"crypto": _diff(0.1, 0.3, -0.2)},
        {"crypto": _diff(-0.3, -0.1, -0.2)},
    ]

    found = seeds.summary(by_seed, ["brier"])

    assert found == {"crypto": {"seeds": 3, "passed": {"brier": 1}, "worsened": {
        name: 1 for name in sb.PRIMARY}}}  # fmt: skip


# {
#   "責務": {
#     "test_adoption_applies_decide_to_every_seed_combination": "全部の種の組に決まりを当てること"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_adoption_applies_decide_to_every_seed_combination():
    crypto = {"by_seed": [{"crypto": _diff(0.1, 0.3, 0.2)}, {"crypto": _diff(-0.1, 0.3, 0.2)}]}
    fx = {"by_seed": [{"fx": _diff(0.1, 0.3, 0.2)} for _ in range(3)]}

    found = seeds.adoption([crypto, fx], ["brier"])

    assert found == {
        "markets": ["crypto", "fx"],
        "combinations": 6,
        "adopted": 3,
        "rejected": [[1, 0], [1, 1], [1, 2]],
    }


# {
#   "責務": {"test_seeds_must_be_positive": "種の数が1未満の指定を拒むこと"},
#   "引数": {},
#   "戻り値": []
# }
def test_seeds_must_be_positive():
    assert seeds.positive("3") == 3
    with pytest.raises(argparse.ArgumentTypeError):
        seeds.positive("0")


# {
#   "責務": {"test_adoption_rejects_a_record_without_seeds": "種が無い記録を理由つきで拒むこと"},
#   "引数": {},
#   "戻り値": []
# }
def test_adoption_rejects_a_record_without_seeds():
    with pytest.raises(ValueError, match="種がありません"):
        seeds.adoption([{"market": "fx", "by_seed": []}], ["brier"])
