# ruff: noqa: E501
# {
#   "責務": {
#     "features": "グループ特徴(群の平均収益・強弱・散らばり・群内の順位・群に対する残差・群の先頭と遅れ)を作り、予測の特徴と統合器の場面へ渡す形にする部品"
#   },
#   "補足": [
#     "収益の分解: r_i = s_market + s_group + e_i。s_market は全資産の平均、s_group は群の平均 − 全資産の平均、e_i は群に対する残差(個別の動き)",
#     "資産自身は、群の統計から除く(leave-one-out)。自分の収益で自分の特徴を作ると、予測が漏れるため",
#     "群は (行, 資産) の真偽の並び(masks)で表す。静的な群は同じ列を全行に並べ、動的な群は dynamic_labels の結果から作る。複数の群に属する資産は、所属する群の特徴を平均する",
#     "第t行の特徴は、第t行までの収益だけから作る(R の第t行は、第t行の終わりに確定した収益)。動的な群の第t行は第t行より前だけで決まる"
#   ]
# }
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = (
    "grp_ret",
    "grp_strength",
    "grp_disp",
    "grp_rank",
    "grp_resid",
    "grp_lead_ret",
    "grp_lag_gap",
)


# {
#   "責務": {"static_masks": "静的な所属の行列(資産×群)を、(行, 資産)の真偽の並びの一覧にする"},
#   "引数": {"M": "(資産, 群)の0/1", "t": "行数"}, "戻り値": {"masks": "群ごとの (t, 資産) の真偽の配列の一覧"}
# }
def static_masks(M: np.ndarray, t: int) -> list[np.ndarray]:
    return [np.broadcast_to(M[:, g] > 0, (t, M.shape[0])) for g in range(M.shape[1])]


# {
#   "責務": {"label_masks": "動的な群のラベル(行, 資産)を、群ごとの真偽の並びの一覧にする(0=未確定は除く)"},
#   "引数": {"labels": "(行, 資産)のint"}, "戻り値": {"masks": "群ごとの真偽配列の一覧"}
# }
def label_masks(labels: np.ndarray) -> list[np.ndarray]:
    return [labels == g for g in range(1, int(labels.max()) + 1) if (labels == g).any()]


# {
#   "責務": {"group_features": "群の特徴を、(行, 資産)の配列の辞書で返す"},
#   "処理": [
#     "群ごとに、所属する資産の収益の和と数を行ごとに数え、自分を除いた平均(grp_ret)・全資産の平均との差(grp_strength)・散らばり(grp_disp)・群内の順位(grp_rank、0〜1)・残差(grp_resid = 自分 − grp_ret)を出す",
#     "leader があれば、群の先頭(leaderの真偽)の自分以外の平均収益(grp_lead_ret)と、先頭の平均 − 自分(grp_lag_gap、遅れて追う余地)を出す",
#     "複数の群に属する資産は、所属する群の値の平均。どの群にも属さない行・資産は nan"
#   ],
#   "引数": {"R": "(行, 資産)の収益(欠けはnan)", "masks": "群ごとの (行, 資産) の真偽の一覧", "leader": "(行, 資産)の真偽。先行の役割の資産(任意)", "scale": "(行, 資産)の正の尺度(任意)。あれば収益をこれで割る(変動で基準化)"},
#   "戻り値": {"feats": "FEATURE_NAMES → (行, 資産)の配列"}
# }
def group_features(R, masks, leader=None, scale=None) -> dict[str, np.ndarray]:
    R = np.asarray(R, dtype=float)
    if scale is not None:
        R = R / np.asarray(scale, dtype=float)
    t_n, n = R.shape
    ok = np.isfinite(R)
    x = np.where(ok, R, 0.0)
    mkt_n = ok.sum(1)
    mkt = x.sum(1) / np.maximum(mkt_n, 1)
    acc = {k: np.zeros((t_n, n)) for k in FEATURE_NAMES}
    cnt = {k: np.zeros((t_n, n)) for k in FEATURE_NAMES}
    for m in masks:
        m = np.asarray(m, dtype=bool) & ok
        ng = m.sum(1, keepdims=True).astype(float)
        sg = (x * m).sum(1, keepdims=True)
        qg = ((x**2) * m).sum(1, keepdims=True)
        n_o = ng - m  # 自分を除いた件数(所属者のみ引く)
        with np.errstate(invalid="ignore", divide="ignore"):
            loo = np.where(m, (sg - x) / n_o, sg / np.maximum(ng, 1))
            loo = np.where(n_o > 0, loo, np.nan)
            # 自分を除いた分散(所属者)
            s_o = sg - np.where(m, x, 0.0)
            q_o = qg - np.where(m, x**2, 0.0)
            var = q_o / n_o - (s_o / n_o) ** 2
            disp = np.sqrt(np.clip(var, 0, None))
            # 順位: 群内で自分より小さい収益の割合
            rank = np.full((t_n, n), np.nan)
            for j in range(n):
                less = ((x[:, j : j + 1] > x) & m).sum(1)
                tie = ((x[:, j : j + 1] == x) & m).sum(1) - 1
                nn = m.sum(1) - 1
                rank[:, j] = np.where(
                    m[:, j] & (nn > 0), (less + 0.5 * tie) / np.maximum(nn, 1), np.nan
                )
        # 全資産の平均は自分を含むので、自分を除いた市場の平均で差を取る
        mkt_o = np.where(
            ok, (mkt[:, None] * mkt_n[:, None] - x) / np.maximum(mkt_n[:, None] - 1, 1), np.nan
        )
        vals = {
            "grp_ret": loo,
            "grp_strength": loo - mkt_o,
            "grp_disp": np.where(n_o > 1, disp, np.nan),
            "grp_rank": rank,
            "grp_resid": np.where(m, x - loo, np.nan),
        }
        if leader is not None:
            ld = np.asarray(leader, dtype=bool) & m
            nl = ld.sum(1, keepdims=True) - (ld & m).astype(int)
            sl = (x * ld).sum(1, keepdims=True) - np.where(ld, x, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                lr = np.where(nl > 0, sl / nl, np.nan)
            vals["grp_lead_ret"] = np.where(m, lr, np.nan)
            vals["grp_lag_gap"] = np.where(m, lr - x, np.nan)
        for k, v in vals.items():
            fin = np.isfinite(v) & m
            acc[k] += np.where(fin, v, 0.0)
            cnt[k] += fin
    out = {}
    for k in FEATURE_NAMES:
        if leader is None and k in ("grp_lead_ret", "grp_lag_gap"):
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = np.where(cnt[k] > 0, acc[k] / cnt[k], np.nan)
    return out


# {
#   "責務": {"to_columns": "資産iのグループ特徴を、予測の特徴の列(行列と名前)にして返す。predict/features.py の others と同じく、予測モデルの入力に足す"},
#   "引数": {"feats": "group_features の結果", "i": "資産の位置", "prefix": "列名の前につける印(例 'g12')", "names": "使う特徴の名前(省略は全部)"},
#   "戻り値": {"X": "(行, 列数)", "cols": "列名の一覧"}
# }
def to_columns(feats, i: int, prefix: str = "g", names=None):
    names = [k for k in (names or FEATURE_NAMES) if k in feats]
    X = np.column_stack([feats[k][:, i] for k in names])
    return X, [f"{prefix}_{k}" for k in names]


# {
#   "責務": {"causal_tercile": "値を、過去の窓の分位(上位・下位の境目)で3段階(1=低い、2=中、3=高い)にする。第t行は第t行より前の窓だけで境目を決める"},
#   "引数": {"x": "(行,)の値", "window": "窓の行数", "min_periods": "最小の件数"}, "戻り値": {"lab": "(行,)のint。足りない間は0"}
# }
def causal_tercile(x, window: int = 250, min_periods: int = 30) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    lo = s.rolling(window, min_periods=min_periods).quantile(1 / 3).shift(1).values
    hi = s.rolling(window, min_periods=min_periods).quantile(2 / 3).shift(1).values
    v = s.values
    lab = np.where(v <= lo, 1, np.where(v >= hi, 3, 2))
    return np.where(np.isfinite(lo) & np.isfinite(v), lab, 0).astype(int)


# {
#   "責務": {"group_context": "資産iの『群の強弱』を3段階の場面にして、統合器(integration/market_context.combine_context、ctx・hier)へ渡す整数にする"},
#   "引数": {"strength": "(行,)の群の強弱(日ごとに集計済み)", "window": "境目の窓(日)"}, "戻り値": {"label": "0=不明、1〜3=弱い・中・強い"}
# }
def group_context(strength, window: int = 250) -> np.ndarray:
    return causal_tercile(strength, window=window)


# {
#   "責務": {"daily_last": "細かい足の特徴を、日の最後の値にそろえる(日ごとの場面にする)。日の境は offset_h で決める"},
#   "引数": {"ts_ms": "足の時刻", "x": "(行,)の値", "offset_h": "日の境のずれ(日本時間の取引日=7時境なら2)"},
#   "戻り値": {"days": "日の番号", "last": "日ごとの最後の値"}
# }
def daily_last(ts_ms, x, offset_h: float = 2.0):
    d = (np.asarray(ts_ms, dtype=np.int64) + int(offset_h * 3600000)) // 86400000
    ud, idx = np.unique(d[::-1], return_index=True)
    last = np.asarray(x)[::-1][idx]
    return ud, last
