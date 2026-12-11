"""前向き判定を毎日見た時に、一度でも合格する確率を、日のかたまりの再抽出で測る(読み取りだけ)。

日ごとの集計(内の件数・合計、外の件数・合計)を丸ごと並べ直すので、日の中の相関と件数はそのまま残ります。
同じ添字で3規則を並べるので、規則の間の相関も残ります。設計: docs/features/discovery-forward.md
"""

from __future__ import annotations

import numpy as np

from fx_trader.analysis.audit import _pool_paths
from fx_trader.discovery.forward_judge_v2 import cum_stats, pass_days


# {
#   "責務": {"shift_effect": "内と外の1件の平均を、それぞれkeep倍にずらす(0で優位なし)"},
#   "引数": {"arr": "(日,4)の集計", "keep": "残す優位の割合"},
#   "戻り値": ["ずらした(日,4)の配列"]
# }
def shift_effect(arr: np.ndarray, keep: float) -> np.ndarray:
    out = np.array(arr, dtype=float)
    for n, s in ((0, 1), (2, 3)):
        total = out[:, n].sum()
        if total > 0:
            out[:, s] -= (1 - keep) * out[:, s].sum() / total * out[:, n]
    return out


# {
#   "責務": {"busy_days": "件数の多い順に日を取り、平均が目標以上になる最大の日数の添字を返す"},
#   "引数": {"totals": "日ごとの件数", "target": "1日の件数の目標"},
#   "戻り値": ["日の添字(昇順)。最も多い日でも届かない時は最も多い1日"]
# }
def busy_days(totals: np.ndarray, target: float) -> np.ndarray:
    order = np.argsort(-np.asarray(totals), kind="stable")
    mean = np.cumsum(np.asarray(totals)[order]) / np.arange(1, len(order) + 1)
    k = int(np.sum(mean >= target))
    return np.sort(order[: max(k, 1)])


# {
#   "責務": {"simulate": "候補ごと・観察の長さごとに、一度でも合格する確率を出す"},
#   "処理": [
#     "定常ブートストラップの同じ添字で、規則ごとの日の集計を並べる",
#     "候補の見る日に合格の条件を当てる",
#     "規則ごと(rule)と、どれかの規則(any)の割合を数える"
#   ],
#   "引数": {
#     "pools": "規則ごとの(日,4)の集計。日は共通", "candidates": "{名前: 候補の辞書}",
#     "horizons": "観察の日数の一覧", "n_paths": "本数", "mean_block": "平均の長さ(日)",
#     "seed": "乱数の種", "alpha": "1規則の片側の水準", "need_better": "外より大きい条件を使うか"
#   },
#   "戻り値": ["{候補: {日数: {any, rule: [規則ごと]}}}"]
# }
def simulate(pools, candidates: dict, horizons, n_paths: int, mean_block: float, seed: int,
             alpha: float, need_better: bool = True) -> dict:  # fmt: skip
    longest = max(horizons)
    idx = _pool_paths(len(pools[0]), longest, n_paths, mean_block, np.random.default_rng(seed))
    stats_by_rule = [cum_stats(*(pool[idx, k] for k in range(4))) for pool in pools]
    out: dict = {}
    for name, cand in candidates.items():
        passed = [pass_days(s, cand, alpha, need_better) for s in stats_by_rule]
        ever = np.stack([np.logical_or.accumulate(p, axis=1) for p in passed])
        out[name] = {
            h: {
                "any": float(ever[:, :, h - 1].any(axis=0).mean()),
                "rule": [float(v) for v in ever[:, :, h - 1].mean(axis=1)],
            }
            for h in horizons
        }
    return out
