"""判断単位の統合器: 信頼の軸と今日の局面と自信から費用の前の値を予想し、費用を超える判断だけを建てる。

設計は docs/features/method-reliability-axes.md の「判断単位の統合器」。軸も学習も、判断の時刻
(学習は区切りの時刻)までに結果が確定した行(end <= 時刻)だけを使う。
"""

import numpy as np
import pandas as pd

AXES = ("count", "mean_gross", "mean_net", "hit", "tail", "drift")
CATEGORIES = ("rule", "sym", "荒さ", "JST時間帯", "曜日")


# {
#   "責務": {"axes_table": "行ごとに、同じ組の確定済みの直近の判断から信頼の軸を作る"},
#   "処理": [
#     "組ごとに決済の時刻の順へ並べる",
#     "行の判断の時刻までに決済した行の末尾から、窓の件数だけを取る",
#     "件数、費用の前と後の平均、的中率、下位5%の平均、劣化(直近の平均-窓の平均)を出す"
#   ],
#   "引数": {
#     "key": "組の名前の列", "ts": "判断の時刻(ms)", "end": "結果が確定する時刻(ms)",
#     "gross": "費用の前のbp", "net": "費用の後のbp", "window": "直近の件数",
#     "min_n": "軸を出す最小の件数", "recent": "劣化を見る直近の件数"
#   },
#   "戻り値": ["軸の名前から配列への辞書。件数が足りない行はNaN(countは件数)"]
# }
def axes_table(key, ts, end, gross, net, window: int, min_n: int, recent: int = 60) -> dict:
    key = np.asarray(key)
    ts, end = np.asarray(ts, np.int64), np.asarray(end, np.int64)
    gross, net = np.asarray(gross, float), np.asarray(net, float)
    out = {name: np.full(len(ts), np.nan) for name in AXES}
    out["count"] = np.zeros(len(ts))
    for name in np.unique(key):
        rows = np.flatnonzero(key == name)
        done = rows[np.argsort(end[rows], kind="stable")]
        upto = np.searchsorted(end[done], ts[rows], side="right")
        for i, k in zip(rows, upto, strict=True):
            past = done[max(0, k - window) : k]
            out["count"][i] = len(past)
            if len(past) < max(min_n, 1):
                continue
            x = net[past]
            worst = np.sort(x)[: max(1, int(len(x) * 0.05))]
            out["mean_gross"][i] = gross[past].mean()
            out["mean_net"][i] = x.mean()
            out["hit"][i] = (x > 0).mean()
            out["tail"][i] = worst.mean()
            out["drift"][i] = x[-recent:].mean() - x.mean()
    return out


# {
#   "責務": {"axes_for": "判断の表の(規則,銘柄)ごとの軸を作る"},
#   "引数": {"t": "判断の表(ts, end, rule, sym, gross, cost)", "window": "直近の件数", "min_n": "最小の件数"},
#   "戻り値": ["軸の辞書"]
# }
def axes_for(t: pd.DataFrame, window: int, min_n: int) -> dict:
    key = (t["rule"] + "|" + t["sym"]).to_numpy()
    return axes_table(key, t["ts"], t["end"], t["gross"], t["gross"] - t["cost"], window, min_n)


# {
#   "責務": {"design_matrix": "学習器の入力の表を作る。今日の判断の値と費用、あれば信頼の軸"},
#   "処理": ["区分の列は0と1の列に開く", "向き、自信、費用を足す", "軸は axis_ を付けて足し、足りない値は0にして有無の列を足す"],
#   "引数": {"t": "判断の表", "axes": "軸の辞書。Noneなら軸を抜いた版"},
#   "戻り値": ["数値だけの表"]
# }
def design_matrix(t: pd.DataFrame, axes: dict | None) -> pd.DataFrame:
    X = pd.get_dummies(t[list(CATEGORIES)].astype(str), dtype=float).reset_index(drop=True)
    X["dir"] = t["dir"].to_numpy(float)
    X["strength"] = t["強さ"].to_numpy(float)
    X["cost"] = t["cost"].to_numpy(float)
    if axes is not None:
        for name in AXES:
            X[f"axis_{name}"] = np.nan_to_num(axes[name])
        X["axis_missing"] = np.isnan(axes["mean_net"]).astype(float)
    return X


# {
#   "責務": {"halfyear_starts": "各行が属する暦の半年の始まりの時刻(ms)を返す"},
#   "引数": {"ts": "時刻(ms)"},
#   "戻り値": ["半年の始まり(ms)の配列"]
# }
def halfyear_starts(ts) -> np.ndarray:
    when = pd.to_datetime(np.asarray(ts, np.int64), unit="ms")
    frame = {"year": when.year, "month": np.where(when.month <= 6, 1, 7), "day": 1}
    return pd.to_datetime(frame).to_numpy().astype("datetime64[ms]").astype(np.int64)


# {
#   "責務": {"make_model": "名前の版の学習器を作る"},
#   "引数": {"kind": "ridge か gbm", "params": "学習器の値。省くと控えめな既定"},
#   "戻り値": ["fit と predict を持つ学習器"],
#   "エラー": ["知らない名前の時は ValueError"]
# }
def make_model(kind: str, params: dict | None = None):
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(**(params or {"alpha": 10.0})))
    if kind == "gbm":
        from lightgbm import LGBMRegressor

        base = {"n_estimators": 100, "learning_rate": 0.03, "num_leaves": 15}
        p = dict(params or base)
        seed = p.pop("seed", 0)
        return LGBMRegressor(**p, random_state=seed, deterministic=True, n_jobs=2, verbose=-1)
    raise ValueError(f"知らない版です: {kind}")


# {
#   "責務": {"walk_forward_predict": "半年ごとに、区切りより前に確定した行だけで学び、その半年の費用の前の値を予想する"},
#   "処理": [
#     "半年の区切りごとに、決済が区切りより前の行を学習の行にする",
#     "件数が足りない半年は予想しない",
#     "学ぶ値は学習の行の分位で丸める"
#   ],
#   "引数": {
#     "X": "入力の表", "gross": "費用の前のbp", "ts": "判断の時刻(ms)", "end": "確定の時刻(ms)",
#     "kind": "学習器の版", "params": "学習器の値", "min_train": "学習の最小の件数", "winsor": "丸める分位"
#   },
#   "戻り値": ["予想(bp)。予想しない行はNaN"]
# }
def walk_forward_predict(
    X: pd.DataFrame,
    gross,
    ts,
    end,
    kind: str,
    params: dict | None = None,
    min_train: int = 2000,
    winsor: tuple[float, float] = (0.005, 0.995),
) -> np.ndarray:
    gross, end = np.asarray(gross, float), np.asarray(end, np.int64)
    starts = halfyear_starts(ts)
    # 列の名前は区分の値を含むので、学習器には通し番号の名前で渡します
    values = pd.DataFrame(X.to_numpy(float), columns=[f"f{i}" for i in range(X.shape[1])])
    pred = np.full(len(gross), np.nan)
    for edge in np.unique(starts):
        train = end < edge
        if train.sum() < min_train:
            continue
        lo, hi = np.quantile(gross[train], winsor)
        model = make_model(kind, params)
        model.fit(values[train], np.clip(gross[train], lo, hi))
        now = starts == edge
        pred[now] = model.predict(values[now])
    return pred


# {
#   "責務": {"take": "予想した費用の前の値が費用を超える判断に印を付ける"},
#   "引数": {"pred": "予想(bp、NaNは建てない)", "cost": "費用(bp)", "threshold": "超えるべき余り(bp)"},
#   "戻り値": ["建てる印"]
# }
def take(pred, cost, threshold: float) -> np.ndarray:
    edge = np.asarray(pred, float) - np.asarray(cost, float)
    return np.nan_to_num(edge, nan=-np.inf) > threshold
