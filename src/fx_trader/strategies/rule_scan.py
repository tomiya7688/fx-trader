# ruff: noqa: E501, E741
# {
#   "責務": {
#     "rule_scan": "規則型の流れ(時間帯・暦・指標・日足)を、仕様の数で補正して選び、未来を使わない歩進で測る共通部品"
#   },
#   "補足": [
#     "粗い日損益の表G(日×仕様、取引のない日はNaN)と、往復の費用(bp)から、符号を開発の平均の向きに合わせた費用後のt値を出します",
#     "歩進(walk_forward_select)は、各期間の頭の時点より前の日だけで最良の仕様と符号を選び、その期間を取引します",
#     "試した仕様の数Nは bonferroni_z に渡し、基準を超えた時だけ有意とします",
#     "研究のスクリプト scripts/research/edge_scan.py と運用で同じコードを使います。設計は docs/features/edge-scan-fx-equity.md です"
#   ]
# }
import math
from collections.abc import Sequence

import numpy as np


# {
#   "責務": {"bonferroni_z": "仕様をn_trials個試した時の、両側alphaの有意水準に対応するzの基準を返す"},
#   "引数": {"n_trials": "試した仕様の数(1以上)", "alpha": "全体の有意水準"},
#   "戻り値": {"z": "標準正規の上側確率が alpha/(2*n_trials) になる値"},
#   "エラー": {"ValueError": "n_trialsが1未満の時"}
# }
def bonferroni_z(n_trials: int, alpha: float = 0.05) -> float:
    if n_trials < 1:
        raise ValueError("n_trialsは1以上です")
    p = alpha / (2 * n_trials)
    lo, hi = 0.0, 40.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# {
#   "責務": {"wilson_lower": "勝率のWilson区間(95%)の下限を返す"},
#   "引数": {"wins": "勝った日数", "n": "稼働日数"},
#   "戻り値": {"lower": "下限。nが0ならNaN"}
# }
def wilson_lower(wins: int, n: int) -> float:
    if n == 0:
        return float("nan")
    z, p = 1.96, wins / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )


# {
#   "責務": {"day_stats": "取引のあった日の純損益から、日数・平均・t・日シャープ・日勝率・最悪の日を出す"},
#   "引数": {"net": "日ごとの純損益(bp)。取引のない日はNaN"},
#   "戻り値": {"stats": "n, mean, t, sharpe, win, win_lo, worstの辞書。5日未満は値がNaN"}
# }
def day_stats(net) -> dict:
    x = np.asarray(net, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    nan = float("nan")
    if n < 5:
        return dict(n=n, mean=nan, t=nan, sharpe=nan, win=nan, win_lo=nan, worst=nan)
    sd = x.std(ddof=1)
    k = int((x > 0).sum())
    sharpe = float(x.mean() / sd) if sd > 0 else 0.0
    return dict(
        n=n,
        mean=float(x.mean()),
        t=sharpe * math.sqrt(n),
        sharpe=sharpe,
        win=k / n,
        win_lo=wilson_lower(k, n),
        worst=float(x.min()),
    )


# {
#   "責務": {"spec_tstats": "全仕様について、符号を使う日の平均の向きに合わせた、費用後のt値を出す"},
#   "引数": {"gross": "日×仕様の粗い損益(bp)", "mask": "使う日の真偽(日数の長さ)", "cost": "1回の往復費用(bp)", "n_min": "最低の稼働日数"},
#   "戻り値": {"t": "仕様ごとのt値(稼働日数が足りない仕様は-inf)", "sign": "仕様ごとの向き(+1か-1)"}
# }
def spec_tstats(gross, mask, cost: float, n_min: int = 30):
    g = np.where(np.asarray(mask)[:, None], gross, np.nan)
    n = np.isfinite(g).sum(0)
    mean = np.nanmean(g, 0)
    sd = np.nanstd(g, 0, ddof=1)
    sign = np.where(mean >= 0, 1.0, -1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where((n >= n_min) & (sd > 0), (sign * mean - cost) / sd * np.sqrt(n), -np.inf)
    return t, sign


# {
#   "責務": {"walk_forward_select": "期間ごとに、期間の頭より前の日だけで最良の仕様と向きを選び、その期間の純損益を並べる"},
#   "引数": {
#     "days": "取引日番号(昇順)", "gross": "日×仕様の粗い損益(bp)", "cost": "往復の費用(bp)",
#     "period_ids": "日ごとの期間の番号(同じ期間は同じ値。昇順)", "start_day": "この日より前の期間は取引しない", "n_min": "選ぶ最低の稼働日数"
#   },
#   "戻り値": {"net": "日ごとの純損益(取引しない日はNaN)", "picks": "期間ごとに選んだ仕様の番号(選べない期間は-1)"},
#   "補足": {"1": "選ぶ時のt値が0以下なら、その期間は建てません(見送り)"}
# }
def walk_forward_select(
    days, gross, cost: float, period_ids: Sequence[int], start_day: int, n_min: int = 40
):
    days = np.asarray(days)
    pid = np.asarray(period_ids)
    net = np.full(len(days), np.nan)
    picks: list[int] = []
    for p in np.unique(pid):
        rows = np.where(pid == p)[0]
        first = int(days[rows[0]])
        if first < start_day:
            continue
        t, sign = spec_tstats(gross, days < first, cost, n_min)
        if not np.isfinite(t).any() or t.max() <= 0:
            picks.append(-1)
            continue
        k = int(np.argmax(t))
        picks.append(k)
        net[rows] = sign[k] * gross[rows, k] - cost
    return net, picks
