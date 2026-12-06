"""複数の乱数の種の予想を平均する部品のテスト。docs/features/prediction-scoreboard.md。"""

import numpy as np
import pytest

from fx_trader.predict import ensemble
from fx_trader.predict import scoreboard as sb


# {
#   "責務": {"_pred": "確率と大きさと範囲を指定した予想を作る"},
#   "引数": {"p_up": "上がる確率", "size": "大きさ", "change": "実際の変化"},
#   "戻り値": {"pred": "2行の予想"}
# }
def _pred(p_up: float, size: float, change: float = 1.0) -> sb.Predictions:
    n = 2
    return sb.Predictions(
        ts_ms=np.arange(n),
        symbol=np.zeros(n, dtype=np.int64),
        change=np.full(n, change),
        close=np.full(n, 100.0),
        spread=np.full(n, 0.01),
        p_up=np.full(n, p_up),
        size=np.full(n, size),
        low=np.full(n, -size),
        high=np.full(n, size),
        base_size=np.full(n, 1.0),
        cost=np.full(n, 1e-4),
        overlap=4,
    )


# {
#   "責務": {"test_average_means_model_outputs_only": "模型の出力だけを平均すること"},
#   "引数": {},
#   "戻り値": []
# }
def test_average_means_model_outputs_only():
    found = ensemble.average([_pred(0.4, 1.0), _pred(0.8, 3.0)])

    assert found.p_up.tolist() == pytest.approx([0.6, 0.6])
    assert found.size.tolist() == [2.0, 2.0]
    assert found.low.tolist() == [-2.0, -2.0]
    assert found.high.tolist() == [2.0, 2.0]
    assert found.change.tolist() == [1.0, 1.0]
    assert found.overlap == 4


# {
#   "責務": {"test_average_rejects_different_rows": "行がそろわない予想と空の一覧を拒むこと"},
#   "引数": {},
#   "戻り値": []
# }
def test_average_rejects_different_rows():
    with pytest.raises(ValueError, match="change"):
        ensemble.average([_pred(0.4, 1.0), _pred(0.4, 1.0, change=2.0)])
    with pytest.raises(ValueError, match="予想がありません"):
        ensemble.average([])


# {
#   "責務": {"test_require_backend_refuses_another_learner": "違う学習の道具を拒むこと"},
#   "引数": {},
#   "戻り値": []
# }
def test_require_backend_refuses_another_learner():
    ensemble.require_backend("xgboost-cuda", "xgboost-cuda")
    with pytest.raises(ValueError, match="sklearn-cpu"):
        ensemble.require_backend("sklearn-cpu", "xgboost-cuda")


# {
#   "責務": {"test_run_averaged_checks_backend_and_means_seeds": "道具を確かめて平均すること"},
#   "引数": {"monkeypatch": "run_marketの差し替え"},
#   "戻り値": []
# }
def test_run_averaged_checks_backend_and_means_seeds(monkeypatch):
    class Fake:
        used = "xgboost-cuda"

        def __init__(self, seed: int):
            self.seed = seed

    def fake_run(parts, variant, folds, end_ms, cost, learner):
        return _pred(0.2 * learner.seed, float(learner.seed))

    monkeypatch.setattr(sb, "run_market", fake_run)
    learners = [Fake(1), Fake(3)]

    found = ensemble.run_averaged([], None, None, 0, None, learners, "xgboost-cuda")

    assert found.p_up.tolist() == pytest.approx([0.4, 0.4])
    assert found.size.tolist() == [2.0, 2.0]
    learners[1].used = "sklearn-cpu"
    with pytest.raises(ValueError, match="固定"):
        ensemble.run_averaged([], None, None, 0, None, learners, "xgboost-cuda")
