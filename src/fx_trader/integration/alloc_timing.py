"""流れの配分が稼ぐ力を、固定の偏りと時期の力に分け、流れの間の相関を残す帰無で調べます。

流れごとに独立に日をずらす帰無は、流れの間の相関を壊すため、帰無の束の揺れが実データより
小さくなります。ここでは損益の行列を動かさず、重みの行列だけを全流れ共通の日数ずらします。
"""

import numpy as np
import pandas as pd

WIN = 250
MINP = 60


# {
#   "責務": {"allocator_scores": "配分B、F、G、Hの流れごとの点を、当日より前の稼働日だけから作る(streams_integrate.py と同じ式)"},
#   "処理": ["直近WIN行の平均、揺れ、件数、5%点を1行ずらす", "Bは平均-標準誤差が正、Fは平均の正の部分、Gは平均/大失敗、Hは直近60行の劣化で半分"],
#   "引数": {"m": "日x流れの損益(bp)。稼働しない日は欠損"},
#   "戻り値": {"scores": "配分の名前ごとの点の表"}
# }
def allocator_scores(m: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r = m.rolling(WIN, min_periods=MINP)
    mu = r.mean().shift(1)
    sd = r.std().shift(1)
    n = r.count().shift(1)
    tail = r.quantile(0.05).shift(1).abs() + 1e-9
    mu60 = m.rolling(60, min_periods=20).mean().shift(1)
    g = (mu.clip(lower=0) / tail).fillna(0.0)
    return {
        "B": (mu - sd / np.sqrt(n) > 0).astype(float),
        "F": mu.clip(lower=0).fillna(0.0),
        "G": g,
        "H": (mu.clip(lower=0) / tail * np.where(mu60 < mu, 0.5, 1.0)).fillna(0.0),
    }


# {
#   "責務": {"normalized_weights": "点を、その日に稼働する流れの中で合計1の重みにする"},
#   "処理": ["稼働しない流れは0", "点の合計が0の日は全部0(建てない)", "評価の最初の日より前を捨てる"],
#   "引数": {"m": "日x流れの損益", "score": "同じ形の点", "first": "評価の最初の日", "last": "最後の日(省くと末尾)"},
#   "戻り値": {"weights": "評価の期間の重み"}
# }
def normalized_weights(m, score, first, last=None) -> pd.DataFrame:
    w = score.where(m.notna(), 0.0).fillna(0.0)
    total = w.sum(axis=1)
    w = w.div(total.where(total > 0), axis=0).fillna(0.0)
    return w.loc[first:last]


# {
#   "責務": {"equal_weight": "稼働する流れの等配分の日の損益"},
#   "引数": {"m": "日x流れの損益"},
#   "戻り値": {"pnl": "日の損益(bp)"}
# }
def equal_weight(m: pd.DataFrame) -> np.ndarray:
    return m.mean(axis=1).fillna(0.0).to_numpy()


# {
#   "責務": {"portfolio": "重みと損益から日の損益を作る。稼働しない流れの重みは捨てて、残りで合計1へ戻す"},
#   "引数": {"w": "重み", "x": "同じ形の損益(欠損は稼働なし)"},
#   "戻り値": {"pnl": "日の損益(bp)"}
# }
def portfolio(w, x) -> np.ndarray:
    xa = np.asarray(x, dtype=float)
    act = ~np.isnan(xa)
    wa = np.where(act, np.asarray(w, dtype=float), 0.0)
    total = wa.sum(axis=1)
    gain = (wa * np.where(act, xa, 0.0)).sum(axis=1)
    return np.divide(gain, total, out=np.zeros_like(gain), where=total > 0)


# {
#   "責務": {"sharpe": "日シャープ(平均/標準偏差)"},
#   "引数": {"pnl": "日の損益"},
#   "戻り値": {"value": "揺れが0なら0"}
# }
def sharpe(pnl) -> float:
    sd = float(np.std(pnl, ddof=1))
    return float(np.mean(pnl) / sd) if sd > 0 else 0.0


# {
#   "責務": {"decompose": "日の損益を、固定の偏り(稼働日の平均の重み)と時期(重みの平均からのずれ)に厳密に分ける"},
#   "処理": ["流れごとに稼働日の重みの平均を取る", "固定の分は平均の重みx当日の損益、時期の分は残り"],
#   "引数": {"w": "合計1に直した重み", "x": "同じ期間の損益"},
#   "戻り値": {"parts": "static と timing の日の列。和は portfolio と一致する"},
#   "補足": "固定の分は期間の全部を知ってから決まる重みで、記述に使う。持続のない乱数でも固定の分は正に、時期の分は負に偏るので、時期の分を0と比べて判定しない"
# }
def decompose(w, x) -> dict[str, np.ndarray]:
    xa = np.asarray(x, dtype=float)
    act = ~np.isnan(xa)
    wa = np.where(act, np.asarray(w, dtype=float), 0.0)
    days = act.sum(axis=0)
    mean_w = np.divide(wa.sum(axis=0), days, out=np.zeros(xa.shape[1]), where=days > 0)
    x0 = np.where(act, xa, 0.0)
    static = x0 @ mean_w
    timing = ((wa - mean_w * act) * x0).sum(axis=1)
    return {"static": static, "timing": timing}


# {
#   "責務": {"shift_null": "重みの行列を全流れ共通の日数ずらした全部の版と、実際の重みを比べる"},
#   "処理": ["min_shift から T-min_shift-1 まで全部ずらす(当日を含む窓の重みは当日に来ない)", "日シャープと平均で、実際以上の版の割合を(1+件数)/(1+版数)で出す"],
#   "引数": {"w": "合計1に直した重み", "x": "同じ期間の損益", "min_shift": "最小のずらし(計算の窓の長さ)"},
#   "戻り値": {"result": "実際の値、帰無の中央値と5%と95%点、片側の確率、版の数"},
#   "エラー": "期間が短くてずらす版がない場合は ValueError"
# }
def shift_null(w, x, min_shift: int = WIN) -> dict:
    wa = np.asarray(w, dtype=float)
    shifts = _shifts(len(wa), min_shift)
    return _compare(portfolio(wa, x), [portfolio(np.roll(wa, k, axis=0), x) for k in shifts])


def _shifts(days: int, min_shift: int) -> range:
    shifts = range(min_shift, days - min_shift)
    if not shifts:
        raise ValueError("ずらす版がありません")
    return shifts


def _compare(real, null) -> dict:
    out = {"n_shifts": len(null)}
    for name, stat in (("sharpe", sharpe), ("mean", lambda p: float(np.mean(p)))):
        values = np.array([stat(p) for p in null])
        out[name] = stat(real)
        out[f"null_{name}"] = [float(q) for q in np.quantile(values, [0.05, 0.5, 0.95])]
        out[f"p_{name}"] = float((1 + (values >= out[name]).sum()) / (1 + len(values)))
    return out


# {
#   "責務": {
#     "score_shift_null":
#     "点の行列を全流れ共通の日数ずらし、当日の稼働で重みを作り直した全部の版と、実際を比べる"
#   },
#   "処理": [
#     "当日に稼働しない流れへ重みが乗らないので、ずらすのは直近の成績と当日の対応だけになる",
#     "k の範囲と確率の作り方は shift_null と同じ"
#   ],
#   "引数": {"score": "評価の期間の点(稼働の有無を掛ける前)", "x": "同じ期間の損益", "min_shift": "最小のずらし"},
#   "戻り値": {"result": "shift_null と同じ形"},
#   "エラー": "期間が短くてずらす版がない場合は ValueError"
# }
def score_shift_null(score, x, min_shift: int = WIN) -> dict:
    sa = np.nan_to_num(np.asarray(score, dtype=float))
    act = ~np.isnan(np.asarray(x, dtype=float))

    def run(k):
        # portfolio が稼働する流れの中で合計1へ直す
        return portfolio(np.roll(sa, k, axis=0), x)

    null = [run(k) for k in _shifts(len(act), min_shift)]
    return _compare(run(0), null)


# {
#   "責務": {"lost_mass": "重みをずらした版で、当日に稼働しない流れへ乗って捨てられる重みの割合"},
#   "引数": {"w": "合計1に直した重み", "x": "同じ期間の損益", "min_shift": "最小のずらし"},
#   "戻り値": {"share": "ずらす全部の版の、捨てた重み/元の重み"}
# }
def lost_mass(w, x, min_shift: int = WIN) -> float:
    wa = np.asarray(w, dtype=float)
    idle = np.isnan(np.asarray(x, dtype=float))
    lost = [np.roll(wa, k, axis=0)[idle].sum() for k in _shifts(len(wa), min_shift)]
    total = wa.sum()
    return float(np.mean(lost) / total) if total > 0 else 0.0


# {
#   "責務": {"fixed_portfolio": "期間の平均の重みを持ち続けた場合の日の損益(当日に稼働する中で合計1)"},
#   "引数": {"w": "合計1に直した重み", "x": "同じ期間の損益"},
#   "戻り値": {"pnl": "日の損益(bp)"},
#   "補足": "期間の全部を知ってから決まる重みで、記述に使う。持続のない乱数でも良く見えるので、実際との差は帰無と比べる"
# }
def fixed_portfolio(w, x) -> np.ndarray:
    act = ~np.isnan(np.asarray(x, dtype=float))
    wa = np.where(act, np.asarray(w, dtype=float), 0.0)
    days = act.sum(axis=0)
    mean_w = np.divide(wa.sum(axis=0), days, out=np.zeros(wa.shape[1]), where=days > 0)
    return portfolio(np.broadcast_to(mean_w, wa.shape), x)


# {
#   "責務": {"roll_each": "流れごとに日の並びを独立に円環でずらす(R24の帰無。streams_integrate.py --shift-null と同じ乱数の使い方)"},
#   "引数": {"m": "日x流れの損益", "seed": "乱数の種"},
#   "戻り値": {"rolled": "ずらした表"}
# }
def roll_each(m: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    arr = m.to_numpy().copy()
    for j in range(arr.shape[1]):
        arr[:, j] = np.roll(arr[:, j], int(rng.integers(0, arr.shape[0])))
    return pd.DataFrame(arr, index=m.index, columns=m.columns)
