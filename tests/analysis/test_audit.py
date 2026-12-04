"""監査の計算(analysis/audit.py)のテスト。"""

import math

import numpy as np
import pandas as pd
import pytest

from fx_trader.analysis import audit
from fx_trader.analysis import inference_overfit as io
from fx_trader.discovery.forward_judge import judge_rule


def test_win_rate_to_sharpe():
    assert audit.sharpe_from_win_rate(0.8) == pytest.approx(0.8416, abs=1e-4)
    assert audit.sharpe_from_win_rate(0.5) == pytest.approx(0.0, abs=1e-12)


def test_streams_needed_and_correlation_ceiling():
    s = audit.sharpe_from_win_rate(0.6)
    assert audit.streams_needed(s, audit.sharpe_from_win_rate(0.8), 0.0) == 12
    # 相関が (s/S)^2 以上なら、本数をいくら増やしても届かない
    assert audit.streams_needed(s, audit.sharpe_from_win_rate(0.8), 0.1) == math.inf
    n = audit.streams_needed(s, 0.5, 0.1)
    combined = s * math.sqrt(n / (1 + (n - 1) * 0.1))
    assert combined >= 0.5 > s * math.sqrt((n - 1) / (1 + (n - 2) * 0.1))


def test_effective_trials_for_t():
    n = audit.effective_trials_for_z(3.5)
    assert io.expected_max_sharpe(n, 1.0) <= 3.5 < io.expected_max_sharpe(n + 1, 1.0)


def test_days_for_power_matches_simulation():
    n = audit.days_for_power(0.2, alpha=0.05, power=0.8)
    assert audit.power_one_sided(0.2, n) >= 0.8 > audit.power_one_sided(0.2, n - 2)
    rng = np.random.default_rng(0)
    x = rng.normal(0.2, 1.0, (4000, n))
    t = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(n))
    assert np.mean(t > 1.645) == pytest.approx(0.8, abs=0.03)


def test_required_sharpe_for_growth():
    # 満額ケリーの最大成長率は S^2/2。11倍/年には S=sqrt(2 ln 11)
    assert audit.required_sharpe_for_multiple(11.0, 1.0) == pytest.approx(
        math.sqrt(2 * math.log(11))
    )
    assert audit.required_sharpe_for_multiple(11.0, 0.5) > audit.required_sharpe_for_multiple(
        11.0, 1.0
    )


def test_independent_alpha_detects_only_extra_edge():
    rng = np.random.default_rng(1)
    f = rng.standard_normal(1500)
    copy = f + rng.standard_normal(1500) * 0.3
    assert abs(audit.alpha_over_factor(copy, f)["t"]) < 2.5
    extra = copy + 0.2
    assert audit.alpha_over_factor(extra, f)["t"] > 5


def test_gate_pass_probability_rises_with_repeated_looks():
    """毎日見て最初の合格を採る運用は、期間の終わりに1回だけ見るより誤合格が増える。"""
    rng = np.random.default_rng(2)
    blocks = [(rng.normal(0, 20, 8), rng.integers(0, 2, 8).astype(bool)) for _ in range(300)]
    r = audit.simulate_gate(blocks, horizon_days=90, n_paths=300, seed=0)
    assert 0.0 <= r["pass_at_end"] <= r["pass_ever"] <= 1.0
    assert r["pass_ever"] > r["pass_at_end"]


def test_gate_state_matches_fixed_judge():
    """模擬の判定は、固定した判定 judge_rule と同じ状態を返す。"""
    rng = np.random.default_rng(3)
    seen = set()
    for k in range(60):
        n = 400
        inside = rng.integers(0, 2, n).astype(bool)
        day = np.sort(rng.integers(0, 200, n))
        y = rng.normal(0, 20, n) + np.where(inside, (k % 3 - 1) * 4.0, 0.0)
        fwd = pd.DataFrame(
            {"rule": "disc_spike60", "net": y, "day": day, "荒さ": np.where(inside, "荒れ", "中")}
        )
        state = audit.gate_state(y, inside, day)
        assert state == judge_rule(fwd, "disc_spike60")["state"]
        seen.add(state)
    assert {"合格", "停止", "継続"} <= seen


def test_gate_stop_final_never_exceeds_repeated_looks():
    rng = np.random.default_rng(4)
    blocks = [(rng.normal(0, 20, 4), rng.integers(0, 2, 4).astype(bool)) for _ in range(300)]
    r = audit.simulate_gate(blocks, horizon_days=200, n_paths=200, seed=0)
    assert 0.0 < r["pass_before_stop"] < r["pass_ever"]


def test_daily_threshold_gate_repeated_looks_inflate_false_pass():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(2000)
    x -= x.mean()  # 帰無: 平均0
    r = audit.simulate_daily_gate(x, horizon_days=180, stop_days=30, pass_days=60, min_t=1.5,
                                  n_paths=400, seed=0)  # fmt: skip
    assert r["pass_at_pass_day"] == pytest.approx(0.07, abs=0.05)
    assert r["pass_ever"] > 1.5 * r["pass_at_pass_day"]
    assert r["pass_before_stop"] <= r["pass_ever"]
