"""流れの順位が翌日に残るかを測る部品。"""

import numpy as np

CRITERIA = ("mean", "t", "shrunk")

# 価格の欠陥があり、直すまで外す銘柄。1306.Tの流れは2026-12-04に直した日足から作り直したので、今は空
BROKEN_INSTRUMENTS: tuple[str, ...] = ()


# {
#   "責務": {"_cum": "先頭に0の行を足した累積和を作る(区間の和を引き算で出すため)"},
#   "引数": {"x": "日×流れの表"},
#   "戻り値": {"c": "(日+1)×流れの累積和"}
# }
def _cum(x: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])


# {
#   "責務": {"_scores": "直前の窓の平均と標準偏差から、順位の基準ごとの点を出す"},
#   "処理": ["縮めた平均は、流れの間の平均の分散から推定誤差の分を引いたτ²で、経験ベイズの縮みを掛ける"],
#   "引数": {"mean": "窓の平均", "sd": "窓の標準偏差(正)", "lookback": "窓の日数"},
#   "戻り値": {"found": "基準の名前から点の配列への辞書"}
# }
def _scores(mean: np.ndarray, sd: np.ndarray, lookback: int) -> dict:
    se2 = sd**2 / lookback
    tau2 = max(float(mean.var() - se2.mean()), 0.0)
    return {
        "mean": mean,
        "t": mean / sd * np.sqrt(lookback),
        "shrunk": mean * tau2 / (tau2 + se2),
    }


# {
#   "責務": {"rank_persistence": "日ごとに直前の窓で流れを順位づけし、上位Kの翌日の成績を候補全体と比べる"},
#   "処理": [
#     "第t日の候補は、その日が流れの期間内で、直前の窓にmin_active日以上の取引があり、窓の標準偏差が正の流れ",
#     "点と標準偏差は第t日より前の行だけから作る。gapがあれば、直前のgap日を窓から外す(日をまたぐ損益の重なりを切る)",
#     "候補が2K本に満たない日は欠測にする"
#   ],
#   "引数": {
#     "pnl": "日×流れの損益(bp)",
#     "active": "日×流れの取引の有無",
#     "alive": "日×流れの、流れの期間内かどうか",
#     "lookback": "窓の日数",
#     "ks": "選ぶ本数の組",
#     "min_active": "窓に必要な取引日数",
#     "gap": "窓と第t日の間に空ける日数"
#   },
#   "戻り値": {"found": "(基準, K)ごとの日の列: z_excess, bp_excess, bp_top, past_mean(欠測はNaN)"}
# }
def rank_persistence(
    pnl: np.ndarray,
    active: np.ndarray,
    alive: np.ndarray,
    *,
    lookback: int,
    ks: tuple[int, ...],
    min_active: int,
    gap: int = 0,
) -> dict:
    days = pnl.shape[0]
    cs, cs2, ca = _cum(pnl), _cum(pnl**2), _cum(active.astype(float))
    keys = ("z_excess", "bp_excess", "bp_top", "past_mean")
    found = {(c, k): {name: np.full(days, np.nan) for name in keys} for c in CRITERIA for k in ks}
    for t in range(lookback + gap, days):
        end = t - gap
        total = cs[end] - cs[end - lookback]
        mean = total / lookback
        var = np.maximum((cs2[end] - cs2[end - lookback] - total * mean) / (lookback - 1), 0.0)
        pool = np.flatnonzero(
            alive[t] & (ca[end] - ca[end - lookback] >= min_active) & (var > 1e-12)
        )
        if pool.size < 2:
            continue
        m, sd = mean[pool], np.sqrt(var[pool])
        today = pnl[t, pool]
        z = today / sd
        scores = _scores(m, sd, lookback)
        for name, score in scores.items():
            order = np.argsort(-score, kind="stable")
            for k in ks:
                if pool.size < 2 * k:
                    continue
                top = order[:k]
                cell = found[(name, k)]
                cell["z_excess"][t] = z[top].mean() - z.mean()
                cell["bp_excess"][t] = today[top].mean() - today.mean()
                cell["bp_top"][t] = today[top].mean()
                cell["past_mean"][t] = m[top].mean()
    return found


# {
#   "責務": {"shift_within_span": "帰無として、各流れの日の並びを期間内で流れごとに円環でずらす"},
#   "処理": ["損益と取引の有無を同じ量だけずらす。期間外の行は変えない"],
#   "引数": {"pnl": "日×流れの損益", "active": "取引の有無", "alive": "期間内かどうか", "rng": "乱数"},
#   "戻り値": {"moved": "ずらした損益", "moved_active": "ずらした取引の有無"}
# }
def shift_within_span(
    pnl: np.ndarray, active: np.ndarray, alive: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    moved, moved_active = pnl.copy(), active.copy()
    for j in range(pnl.shape[1]):
        idx = np.flatnonzero(alive[:, j])
        if idx.size < 2:
            continue
        step = int(rng.integers(1, idx.size))
        moved[idx, j] = np.roll(pnl[idx, j], step)
        moved_active[idx, j] = np.roll(active[idx, j], step)
    return moved, moved_active


# {
#   "責務": {"drop_broken_streams": "元の価格データに欠陥がある銘柄の流れを外す"},
#   "処理": ["名前に欠陥のある銘柄を含む流れを、成績を見ずに丸ごと外す"],
#   "引数": {"streams": "name属性を持つ流れの列", "words": "欠陥のある銘柄の名前の組"},
#   "戻り値": {"kept": "残した流れの一覧"}
# }
def drop_broken_streams(streams, words: tuple[str, ...] = BROKEN_INSTRUMENTS) -> list:
    return [s for s in streams if not any(w in s.name for w in words)]
