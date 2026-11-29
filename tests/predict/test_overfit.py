import numpy as np
import pytest

from fx_trader.predict.overfit import pbo


# {
#   "責務": {"noise": "日と条件の、種で決まる乱数の損益の表を作る"},
#   "処理": ["正規分布の値を作る"],
#   "引数": {"days": "日の数", "conditions": "条件の数", "seed": "乱数の種"},
#   "戻り値": {"daily": "日×条件の損益"}
# }
def noise(days=64, conditions=5, seed=5):
    return np.random.default_rng(seed).normal(0.0, 100.0, (days, conditions))


# {
#   "責務": {"test_pbo_known_cases": "決まった答えになる損益の表で、偶然の確率を確認する"},
#   "処理": [
#     "全部の条件が同じ列は1、1つの条件が毎日一番良い表は0になることを調べる",
#     "目的の順でも同じ答えになることを調べる"
#   ],
#   "引数": {"goal": "勝ちの日の割合の下限と日の損失の上限。Noneは平均だけで順位を付ける"},
#   "戻り値": []
# }
@pytest.mark.parametrize("goal", [None, (0.8, 10_000.0)])
def test_pbo_known_cases(goal):
    column = noise(conditions=1)
    same = np.tile(column, (1, 4))
    found = pbo(same, 16, goal=goal)
    # 順位の差がないので、後半の順位は真ん中で、偶然と区別できない
    assert found["determinable"] is True and found["probability"] == 1.0
    assert (found["days"], found["conditions"], found["blocks"]) == (64, 4, 16)
    assert found["splits"] == 12870
    daily = noise()
    daily[:, 2] = daily.max(axis=1) + 1.0
    found = pbo(daily, 16, goal=goal)
    assert found["determinable"] is True and found["probability"] == 0.0
    assert found["by_mean"] == 0.0
    assert found["by_objective"] == (None if goal is None else 0.0)


# {
#   "責務": {"test_pbo_overfit_pattern": "前半で良い条件が後半で悪い表を、確率1にする"},
#   "処理": ["2つの区切りで、片方の条件が前半だけ、もう片方が後半だけ良い表にする"],
#   "引数": {},
#   "戻り値": []
# }
def test_pbo_overfit_pattern():
    daily = np.zeros((64, 2))
    daily[:32] = (1.0, -1.0)
    daily[32:] = (-1.0, 1.0)
    found = pbo(daily, 2)
    assert found["splits"] == 2 and found["probability"] == 1.0


# {
#   "責務": {"test_pbo_ranks_by_the_objective_too": "目的の順の確率が大きい場合は、その値を使う"},
#   "処理": [
#     "1つの条件は平均が毎回一番だが、勝ちの日は少ない表にする",
#     "もう1つの条件は、前半の区切りだけ勝ちの日が多い表にする"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_pbo_ranks_by_the_objective_too():
    daily = np.zeros((64, 4))
    # 条件0は平均が一番で、勝ちの日は4日に1日。条件3は毎日負ける
    daily[::4, 0] = 1000.0
    daily[:, 3] = -2.0
    # 条件1は前半だけ毎日勝ち、後半は毎日負ける。条件2は毎日小さく勝つ日と負ける日が半分
    daily[:32, 1] = 1.0
    daily[32:, 1] = -1.0
    daily[::2, 2] = 0.5
    daily[1::2, 2] = -0.5
    mean_only = pbo(daily, 2)
    both = pbo(daily, 2, goal=(0.8, 10_000.0))
    assert mean_only["probability"] == 0.0
    assert both["by_mean"] == 0.0 and both["by_objective"] == 0.5
    assert both["probability"] == 0.5


# {
#   "責務": {"test_pbo_too_short": "日や条件が足りない表を判定できないにすることを確認する"},
#   "処理": ["判定の印と理由を調べる"],
#   "引数": {
#     "days": "日の数", "conditions": "条件の数", "blocks": "区切りの数",
#     "min_days": "必要な日の数"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("days", "conditions", "blocks", "min_days"),
    [(63, 5, 16, 64), (64, 1, 16, 64), (64, 0, 16, 64), (10, 5, 16, 2), (0, 5, 16, 64)],
)
def test_pbo_too_short(days, conditions, blocks, min_days):
    found = pbo(noise(days, conditions), blocks, min_days=min_days)
    assert found["determinable"] is False and found["probability"] is None
    assert found["reason"]
    assert (found["days"], found["conditions"]) == (days, conditions)


# {
#   "責務": {"test_pbo_default_needs_64_days": "指定がない場合は64日以上で判定することを確認する"},
#   "処理": ["63日と64日で比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_pbo_default_needs_64_days():
    assert pbo(noise(63), 16)["determinable"] is False
    assert pbo(noise(64), 16)["determinable"] is True


# {
#   "責務": {"test_pbo_rejects_bad_input": "不正な表と区切りの数が失敗することを確認する"},
#   "処理": ["例外を調べる"],
#   "引数": {"daily": "テストの入力", "blocks": "テストの入力"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("daily", "blocks"),
    [(np.zeros(64), 16), (np.full((64, 3), np.nan), 16), (np.zeros((64, 3)), 3)],
)
def test_pbo_rejects_bad_input(daily, blocks):
    with pytest.raises(ValueError):
        pbo(daily, blocks)
