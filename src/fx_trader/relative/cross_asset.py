# ruff: noqa: E501
# {
#   "責務": {"cross_asset": "資産クラス間(円の強弱とリスクオン/オフ)の関係。相互相関による先行遅行、非同期の約定のHayashi-Yoshida(既存の leadlag_estimators を再利用)"},
#   "補足": ["lagged_xcorr の遅れk>0は『xが先、yがk本あとに追随』"]
# }
import numpy as np

from fx_trader.analysis.leadlag_estimators import estimate_lead_lag


# {
#   "責務": {"lagged_xcorr": "遅れごとの相関(xの時刻tとyの時刻t+k)を出す"},
#   "引数": {"x": "(T,)", "y": "(T,)", "lags": "遅れ(本数)の列"},
#   "戻り値": {"corr": "遅れごとの相関(重なりが少ない・分散0はnan)", "n": "遅れごとの標本数"}
# }
def lagged_xcorr(x, y, lags) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    corr, cnt = [], []
    for k in lags:
        if k >= 0:
            a, b = x[: len(x) - k], y[k:]
        else:
            a, b = x[-k:], y[: len(y) + k]
        m = ~(np.isnan(a) | np.isnan(b))
        cnt.append(int(m.sum()))
        if m.sum() < 30 or a[m].std() == 0 or b[m].std() == 0:
            corr.append(np.nan)
        else:
            corr.append(float(np.corrcoef(a[m], b[m])[0, 1]))
    return np.array(corr), np.array(cnt)


# {
#   "責務": {"xcorr_with_ci": "遅れごとの相関と、標本数から出した近似の95%区間の幅(1.96/√n)を返す"},
#   "引数": {"x": "(T,)", "y": "(T,)", "lags": "遅れの列"},
#   "戻り値": {"table": "辞書: lags, corr, half_width"}
# }
def xcorr_with_ci(x, y, lags) -> dict:
    c, n = lagged_xcorr(x, y, lags)
    return {"lags": np.asarray(lags), "corr": c, "half_width": 1.96 / np.sqrt(np.maximum(n, 1))}


# {
#   "責務": {"hy_lead_lag": "非同期な2系列の先行遅行を、Hayashi-Yoshida相関の曲線で推定する(leadlag_estimators.estimate_lead_lag の薄い包み)"},
#   "引数": {"tx": "xの時刻(秒)", "x": "xの対数価格", "ty": "yの時刻(秒)", "y": "yの対数価格", "lags": "遅れ(秒)の格子", "n_boot": "再抽出回数"},
#   "戻り値": {"result": "estimate_lead_lag の辞書"}
# }
def hy_lead_lag(tx, x, ty, y, lags, n_boot: int = 100) -> dict:
    return estimate_lead_lag(tx, x, ty, y, lags=lags, n_boot=n_boot)


# {
#   "責務": {"risk_regime_score": "円の強弱と、リスク資産(株・暗号資産など)の収益の指数移動の相関の符号を反転した値(円が強い時にリスク資産が下がる関係が強いほど正)を出す"},
#   "引数": {"jpy": "(T,)円の強弱の変化", "risk": "(T,)リスク資産の収益", "half_life": "半減期(本数)"},
#   "戻り値": {"score": "(T,)-1〜1。正は、円高とリスク資産安が連動(リスクオフ型)"}
# }
def risk_regime_score(jpy, risk, half_life: float) -> np.ndarray:
    from fx_trader.relative.weights import ewm_corr

    return -ewm_corr(np.nan_to_num(jpy), np.nan_to_num(risk), half_life)
