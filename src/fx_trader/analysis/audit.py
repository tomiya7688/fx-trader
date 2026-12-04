"""結論の監査に使う計算(選択バイアス・検出力・独立の証拠・前向き判定の動作特性)。

設計と結果: docs/verification/20261204-statistics-audit.md
"""

import math

import numpy as np
from scipy import stats

from fx_trader.analysis import inference_overfit as io
from fx_trader.discovery.forward_judge import (
    MIN_GROUP_N,
    MIN_RULE_N,
    STOP_DAYS,
    T_PASS,
    cluster_mean_t,
)


# {
#   "責務": {"sharpe_from_win_rate": "日の勝率に対応する日シャープ(正規近似)を返す"},
#   "処理": ["正規分布の逆累積分布を取る"],
#   "引数": {"win_rate": "損益が正の日の割合(0より大きく1未満)"},
#   "戻り値": {"sharpe": "日シャープ"}
# }
def sharpe_from_win_rate(win_rate: float) -> float:
    return float(stats.norm.ppf(win_rate))


# {
#   "責務": {"streams_needed": "同じ日シャープ・同じ相関の流れを等配分して、目標の日シャープに届く最小の本数を返す"},
#   "処理": ["合成シャープ s*sqrt(n/(1+(n-1)rho)) を n について解く", "上限 s/sqrt(rho) を超える目標は無限大にする"],
#   "引数": {"s": "1本の日シャープ", "target": "目標の日シャープ", "rho": "流れどうしの平均相関(0以上)"},
#   "戻り値": {"n": "本数。届かなければ math.inf"}
# }
def streams_needed(s: float, target: float, rho: float) -> float:
    k = (target / s) ** 2
    if k * rho >= 1.0:
        return math.inf
    return math.ceil(k * (1.0 - rho) / (1.0 - k * rho) - 1e-9)


# {
#   "責務": {"effective_trials_for_z": "帰無で最大の値の期待値が、観測した値 z を超えない最大の独立試行数を返す"},
#   "処理": ["期待最大値は試行数に単調なので、倍々の後に二分探索する"],
#   "引数": {"z": "観測した検定値"},
#   "戻り値": {"n": "独立試行数。これより多く試していれば、z は偶然の最大として説明できる"}
# }
def effective_trials_for_z(z: float) -> int:
    lo, hi = 1, 2
    while io.expected_max_sharpe(hi, 1.0) <= z:
        lo, hi = hi, hi * 2
        if hi > 10**12:
            return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if io.expected_max_sharpe(mid, 1.0) <= z else (lo, mid)
    return lo


# {
#   "責務": {"power_one_sided": "日シャープが正の系列で、片側の平均の検定が通る確率(正規近似、独立の日)を返す"},
#   "処理": ["非心度 s*sqrt(n) と棄却点の差を累積分布にする"],
#   "引数": {"daily_sharpe": "真の日シャープ", "n_days": "日数", "alpha": "片側の有意水準"},
#   "戻り値": {"power": "検出力"}
# }
def power_one_sided(daily_sharpe: float, n_days: int, alpha: float = 0.05) -> float:
    return float(stats.norm.cdf(daily_sharpe * math.sqrt(n_days) - stats.norm.isf(alpha)))


# {
#   "責務": {"days_for_power": "指定の検出力に要る日数を返す"},
#   "処理": ["(z_alpha+z_power)/s の二乗を切り上げる"],
#   "引数": {"daily_sharpe": "真の日シャープ", "alpha": "片側の有意水準", "power": "検出力"},
#   "戻り値": {"n": "日数。日シャープが0以下なら無限大"}
# }
def days_for_power(daily_sharpe: float, alpha: float = 0.05, power: float = 0.8) -> float:
    if daily_sharpe <= 0:
        return math.inf
    return math.ceil(((stats.norm.isf(alpha) + stats.norm.ppf(power)) / daily_sharpe) ** 2)


# {
#   "責務": {"required_sharpe_for_multiple": "1年で資金を指定の倍にする中央の成長に要る年率シャープを返す(対数正規の近似)"},
#   "処理": ["成長率 S^2*(f - f^2/2) を ln(倍) と置いて S を解く"],
#   "引数": {"multiple": "1年後の資金の倍率", "kelly_fraction": "ケリーの何割で建てるか(0より大きく2未満)"},
#   "戻り値": {"sharpe": "年率シャープ"}
# }
def required_sharpe_for_multiple(multiple: float, kelly_fraction: float = 1.0) -> float:
    f = kelly_fraction
    return math.sqrt(math.log(multiple) / (f - f * f / 2.0))


# {
#   "責務": {"alpha_over_factor": "ある日の損益が、別の日の損益(共通の要因)で説明できない部分を持つかを測る"},
#   "処理": ["最小二乗で傾きを出す", "残差に切片を足した系列の平均をNewey-Westで検定する"],
#   "引数": {"y": "調べる日の損益", "f": "要因の日の損益"},
#   "戻り値": {"result": "alpha(切片)、beta、t(HAC)、p_one_sided、corr"}
# }
def alpha_over_factor(y, f) -> dict:
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    beta = float(np.cov(y, f)[0, 1] / np.var(f, ddof=1))
    adj = y - beta * f  # 平均が切片、ばらつきが残差
    h = io.hac_tstat(adj)
    return {"alpha": h["mean"], "beta": beta, "t": h["t"], "p_one_sided": h["p_one_sided"],
            "corr": float(np.corrcoef(y, f)[0, 1])}  # fmt: skip


# {
#   "責務": {"gate_state": "固定した前向き判定 judge_rule と同じ状態を、配列に対して返す"},
#   "処理": ["件数の下限を確かめる", "仮説の局面の平均が負で取引日が上限以上なら停止", "平均が正で外より大きく、日クラスタのt値が合格線以上なら合格"],
#   "引数": {"y": "取引の損益", "inside": "仮説の局面の真偽", "day": "日の番号"},
#   "戻り値": {"state": "未判定・停止・合格・継続のどれか"}
# }
def gate_state(y: np.ndarray, inside: np.ndarray, day: np.ndarray) -> str:
    ni = int(inside.sum())
    if len(y) < MIN_RULE_N or ni < MIN_GROUP_N or len(y) - ni < MIN_GROUP_N:
        return "未判定"
    _, mi, ti = cluster_mean_t(y[inside], day[inside])
    if mi < 0 and len(np.unique(day)) >= STOP_DAYS:
        return "停止"
    if mi > 0 and mi > float(y[~inside].mean()) and ti >= T_PASS:
        return "合格"
    return "継続"


# {
#   "責務": {"_pool_paths": "長さ pool の日の並びから、長さ horizon の定常ブートストラップの添字を作る"},
#   "処理": ["各日で確率 1/mean_block で新しい開始点をプール全体から引き、他は次の日へ進む(末尾は先頭へ)"],
#   "引数": {"pool": "元の日数", "horizon": "作る日数", "n_paths": "本数", "mean_block": "平均ブロック長(日)", "rng": "乱数"},
#   "戻り値": {"idx": "n_paths×horizon の添字"}
# }
def _pool_paths(pool: int, horizon: int, n_paths: int, mean_block: float, rng) -> np.ndarray:
    new = rng.random((n_paths, horizon)) < 1.0 / mean_block
    starts = rng.integers(0, pool, (n_paths, horizon))
    idx = starts.copy()
    for t in range(1, horizon):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % pool)
    return idx


# {
#   "責務": {"simulate_gate": "過去の日のかたまりを再抽出して、3規則の前向き判定が合格する確率を、見方ごとに出す"},
#   "処理": ["日ごとの取引のかたまりを、平均長 mean_block の定常ブートストラップで並べる", "各日の終わりに固定の判定を当てる", "一度でも合格・停止より先に合格・最終日に合格・最初の合格日を数える"],
#   "引数": {"blocks": "[(その日の損益の配列, 局面内の真偽の配列)] の一覧(取引のない日は空の配列)", "horizon_days": "観察の日数", "n_paths": "再抽出の本数", "mean_block": "平均ブロック長(日)", "seed": "乱数の種"},
#   "戻り値": {"result": "pass_ever(停止を打ち切りにしない)、pass_before_stop(停止を打ち切りにする)、pass_at_end(最終日に1回だけ見る)、median_first_pass_day、median_first_pass_clusters(最初の合格の時の取引日数)"}
# }
def simulate_gate(blocks, horizon_days: int, n_paths: int = 1000, mean_block: float = 5.0,
                  seed: int = 0) -> dict:  # fmt: skip
    idx = _pool_paths(len(blocks), horizon_days, n_paths, mean_block, np.random.default_rng(seed))
    ever = before_stop = end = 0
    firsts, clusters = [], []
    for p in range(n_paths):
        ys, ins, ds = [], [], []
        first = None
        stopped = False
        state = "未判定"
        for t in range(horizon_days):
            y, inside = blocks[idx[p, t]]
            if len(y):
                ys.append(y)
                ins.append(inside)
                ds.append(np.full(len(y), t))
            if not ys or (first is not None and t < horizon_days - 1):
                continue
            state = gate_state(np.concatenate(ys), np.concatenate(ins), np.concatenate(ds))
            if state == "停止" and first is None:
                stopped = True
            if state == "合格" and first is None:
                first = t + 1
                clusters.append(len(ys))
                before_stop += not stopped
        ever += first is not None
        end += state == "合格"
        if first is not None:
            firsts.append(first)
    return {
        "pass_ever": ever / n_paths,
        "pass_before_stop": before_stop / n_paths,
        "pass_at_end": end / n_paths,
        "median_first_pass_day": float(np.median(firsts)) if firsts else float("nan"),
        "median_first_pass_clusters": float(np.median(clusters)) if clusters else float("nan"),
    }


# {
#   "責務": {"simulate_daily_gate": "日の損益で判定する門(停止は合計が負、合格は合計が正でHACのt値が下限以上)を毎日見る時の合格の確率を出す"},
#   "処理": ["日の損益を定常ブートストラップで並べる", "停止の日数からは合計が負かを、合格の日数からは合格条件を毎日当てる"],
#   "引数": {"x": "元の日の損益(帰無を測る時は平均0にして渡す)", "horizon_days": "観察の日数", "stop_days": "停止を見始める日数", "pass_days": "合格を見始める日数", "min_t": "HACのt値の下限", "n_paths": "本数", "mean_block": "平均ブロック長(日)", "seed": "乱数の種"},
#   "戻り値": {"result": "pass_at_pass_day(合格を見始める日に1回だけ)、pass_ever(毎日見る)、pass_before_stop(停止を打ち切りにして毎日見る)、stop_ever"}
# }
def simulate_daily_gate(x, horizon_days: int, stop_days: int, pass_days: int, min_t: float,
                        n_paths: int = 2000, mean_block: float = 5.0, seed: int = 0) -> dict:  # fmt: skip
    x = np.asarray(x, dtype=float)
    idx = _pool_paths(len(x), horizon_days, n_paths, mean_block, np.random.default_rng(seed))
    at = ever = before_stop = stop = 0
    for p in range(n_paths):
        path = x[idx[p]]
        total = np.cumsum(path)
        first = first_stop = None
        for d in range(min(stop_days, pass_days), horizon_days + 1):
            if first_stop is None and d >= stop_days and total[d - 1] < 0:
                first_stop = d
            if first is None and d >= pass_days and total[d - 1] > 0:
                if io.hac_tstat(path[:d])["t"] >= min_t:
                    first = d
            if d == pass_days:
                at += first == d
        ever += first is not None
        stop += first_stop is not None
        before_stop += first is not None and (first_stop is None or first < first_stop)
    return {"pass_at_pass_day": at / n_paths, "pass_ever": ever / n_paths,
            "pass_before_stop": before_stop / n_paths, "stop_ever": stop / n_paths}  # fmt: skip
