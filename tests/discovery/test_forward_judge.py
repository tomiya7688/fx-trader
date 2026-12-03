"""forward_judge の判定(件数不足・合格・停止・継続)の検査。"""

import numpy as np
import pandas as pd

from fx_trader.discovery.forward_judge import cluster_mean_t, judge_rule


def _frame(n_in: int, n_out: int, mean_in: float, mean_out: float, days: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_in):
        rows.append(("disc_spike60", "荒れ", rng.normal(mean_in, 5), i % days))
    for i in range(n_out):
        rows.append(("disc_spike60", "中", rng.normal(mean_out, 5), i % days))
    return pd.DataFrame(rows, columns=["rule", "荒さ", "net", "day"])


def test_cluster_mean_t_handles_empty_and_constant():
    assert cluster_mean_t(np.array([]), np.array([]))[0] == 0
    n, m, t = cluster_mean_t(np.array([1.0, 1.0, 1.0]), np.array([1, 2, 3]))
    assert (n, m) == (3, 1.0) and np.isnan(t)


def test_too_few_trades_is_undecided():
    r = judge_rule(_frame(40, 40, 10, 0, 10), "disc_spike60")
    assert r["state"] == "未判定"


def test_passes_when_inside_group_is_positive_and_better():
    r = judge_rule(_frame(120, 80, 10, 0, 40), "disc_spike60")
    assert r["state"] == "合格" and r["内"]["平均bp"] > r["外"]["平均bp"]


def test_stops_when_negative_after_stop_days():
    r = judge_rule(_frame(120, 80, -10, 0, 95), "disc_spike60")
    assert r["state"] == "停止"


def test_continues_when_negative_but_early():
    r = judge_rule(_frame(120, 80, -10, 0, 30), "disc_spike60")
    assert r["state"] == "継続"
