"""R27の2候補の選びの割引の部品の検査(合成データ)。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fx_trader.analysis import inference_overfit as io

ROOT = Path(__file__).resolve().parents[2]


# {"責務": "研究のスクリプトを部品として読み込む",
#  "処理": ["ファイルの場所からモジュールを作って実行する"],
#  "引数": {"name": "scripts/research の下のファイル名(拡張子なし)"},
#  "戻り値": "読み込んだモジュール"}
def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/research/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ar1(rho, n=4000, seed=3):
    noise = np.random.default_rng(seed).normal(0.0, 1.0, n)
    out = np.zeros(n)
    for t in range(1, n):
        out[t] = rho * out[t - 1] + noise[t]
    return out + 0.1


def test_effective_n_shrinks_with_positive_autocorrelation():
    # 正の自己相関があれば、独立な観測の数は元の数より小さい
    assert io.hac_effective_n(_ar1(0.5)) < 0.6 * 4000


def test_effective_n_never_exceeds_sample_size():
    # 負の自己相関でも、元の数より多くは数えない
    assert io.hac_effective_n(_ar1(-0.5)) == 4000


def test_selection_rows_use_null_variance_and_effective_n():
    found = _script("candidate_robustness_run")
    x = np.random.default_rng(4).normal(0.2, 1.0, 500)
    row = found.selection_row(x, [10, 1000], level=0.95)
    n = row["effective_n"]
    skew, kurt = io.moments(x)
    expected = io.dsr(io.sharpe_ratio(x), 1000, 1.0 / (n - 1), n, skew, kurt)
    assert row["dsr"]["1000"] == pytest.approx(expected)
    assert row["dsr"]["10"] > row["dsr"]["1000"]
    count = row["breakeven_trials"]
    assert io.dsr(io.sharpe_ratio(x), int(count), 1.0 / (n - 1), n, skew, kurt) >= 0.95


def test_needed_observations_follow_power_formula():
    found = _script("candidate_robustness_run")
    # 1回のシャープ0.25を、片側5%・検出力80%で確かめる回数
    assert found.needed_observations(0.25, alpha=0.05, power=0.8) == 99
    assert found.needed_observations(0.0, alpha=0.05, power=0.8) == float("inf")
    assert found.needed_observations(-0.2, alpha=0.05, power=0.8) == float("inf")
    # 自己相関で実効の数が半分なら、元の単位で要る回数は約2倍
    assert found.needed_observations(0.25, alpha=0.05, power=0.8, efficiency=0.5) == 198


def test_joint_calendar_adds_both_streams_on_all_days():
    found = _script("candidate_robustness_run")
    days, joint = found.joint_calendar(
        {"a": (np.array([10, 12]), np.array([1.0, 2.0])), "b": (np.array([12]), np.array([5.0]))},
        first=10,
        end=14,
    )
    assert days.tolist() == [10, 11, 12, 13]
    assert joint["a"].tolist() == [1.0, 0.0, 2.0, 0.0]
    assert joint["b"].tolist() == [0.0, 0.0, 5.0, 0.0]
