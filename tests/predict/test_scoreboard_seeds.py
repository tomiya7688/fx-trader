"""版の判定が学習の乱数の種でどれだけ揺れるかを測る道具のテスト。docs/features/prediction-scoreboard.md。"""

import sys
from pathlib import Path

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
