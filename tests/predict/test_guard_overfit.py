# {
#   "責務": {
#     "test_guard_overfit": "ランダムな特徴に過学習する模型を、試行を重ねても採用しないか検査する"
#   }
# }
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from fx_trader.predict import guard
from fx_trader.predict.config import GuardConfig
from fx_trader.predict.metrics import bootstrap_interval

# 試す模型の数。同じ検証の期間と銘柄と時間幅の試行数にする
TRIALS = 60
# 検証の日数と、1日の取引数
DAYS, PER_DAY = 200, 6


# {
#   "責務": {"_out_of_sample_daily": "乱数を丸暗記した木の、検証の日ごとの損益を返す"},
#   "処理": [
#     "ランダムな特徴とランダムな向きで、木を学習の行に完全に当てはめる",
#     "別のランダムな特徴の行で予想して、乱数の変化で損益にする"
#   ],
#   "引数": {"seed": "乱数の種"},
#   "戻り値": {"daily": "日ごとの損益"}
# }
def _out_of_sample_daily(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((600, 20))
    y = (rng.standard_normal(600) > 0).astype(int)
    tree = DecisionTreeClassifier(random_state=0).fit(x, y)
    # 学習の行は完全に当てはまる(過学習)
    assert tree.score(x, y) == 1.0
    ahead = rng.standard_normal((DAYS * PER_DAY, 20))
    change = 0.001 * rng.standard_normal(DAYS * PER_DAY)
    pnl = np.where(tree.predict(ahead) == 1, 1, -1) * change
    return pnl.reshape(DAYS, PER_DAY).sum(axis=1).tolist()


def test_many_random_models_pass_the_old_rule_but_not_the_guard():
    config = GuardConfig()
    old, new = [], []
    for seed in range(TRIALS):
        daily = _out_of_sample_daily(100 + seed)
        old.append(bootstrap_interval(daily)[0] > 0)
        result = guard.assess_guard(daily, TRIALS, config)
        checked = [name for name in result["criteria"] if name != "beats_random"]
        new.append(all(result["criteria"][name] for name in checked))
    # 試行を重ねると、偶然に既存の区間の基準を満たす模型が出る
    assert any(old)
    # 試行数を数える関門は、1つも通さない
    assert not any(new)


def test_the_guard_keeps_a_real_edge_after_many_trials():
    # 本物の優位(平均が標準偏差の半分)は、試行数が多くても通る
    rng = np.random.default_rng(3)
    daily = (0.001 + 0.002 * rng.standard_normal(250)).tolist()
    result = guard.assess_guard(daily, TRIALS, GuardConfig())
    assert result["criteria"]["interval_low_corrected"] is True
