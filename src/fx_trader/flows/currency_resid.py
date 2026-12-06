# {
#   "責務": {"currency_resid": "為替の組の値動きを強さと残りに分け、残りを逆向きに建てる部品"},
#   "補足": [
#     "設計は docs/features/currency-resid.md。評価用で、発注はしません",
#     "強さは各時刻の組の値動きだけから解くので、先の値は使いません"
#   ]
# }
import numpy as np


# {
#   "責務": {"design_matrix": "組ごとに、基軸通貨を+1、決済通貨を-1にした行列を作る"},
#   "引数": {"pairs": "(基軸, 決済)の列", "currencies": "通貨の列"},
#   "戻り値": ["組数×通貨数の行列"]
# }
def design_matrix(pairs: list, currencies: list) -> np.ndarray:
    a = np.zeros((len(pairs), len(currencies)))
    for i, (base, quote) in enumerate(pairs):
        a[i, currencies.index(base)] = 1.0
        a[i, currencies.index(quote)] = -1.0
    return a


# {
#   "責務": {"residuals": "各行の組の値動きから、通貨の強さで説明できる分を引いた残りを返す"},
#   "処理": [
#     "行ごとに、値のある組だけで強さを最小二乗で解く(強さの合計は0。最小ノルム解)",
#     "値のある組が通貨の数-1より少ない行は、すべてNaNにする(強さが決まらない)",
#     "値のない組の残りはNaN"
#   ],
#   "引数": {"r": "行×組の値動き(NaNあり)", "a": "design_matrixの行列"},
#   "戻り値": ["行×組の残り。説明できる分の自由度が無い組(残りが常に0)も0で返す"],
#   "補足": ["行ごとに独立に解くので、ある行の残りは他の行の値に左右されません"]
# }
def residuals(r: np.ndarray, a: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    found = np.full(r.shape, np.nan)
    have = np.isfinite(r)
    patterns, inverse = np.unique(have, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    for k, mask in enumerate(patterns):
        rows = inverse == k
        if mask.sum() < a.shape[1] - 1:
            continue
        sub = a[mask]
        # 最小ノルム解。合計0の制約は、行列のランク落ち(1)で自然に満たされる
        hat = sub @ np.linalg.pinv(sub)
        out = np.full((rows.sum(), r.shape[1]), np.nan)
        out[:, mask] = r[rows][:, mask] - r[rows][:, mask] @ hat.T
        found[rows] = out
    return found


# {
#   "責務": {"trailing_std": "各行の直前までの、決まった本数の標準偏差(その行を含めない)"},
#   "引数": {"x": "行×組の値(NaNあり)", "window": "本数", "min_count": "必要な最少の本数"},
#   "戻り値": ["行×組の標準偏差。足りなければNaN"]
# }
def trailing_std(x: np.ndarray, window: int, min_count: int) -> np.ndarray:
    import pandas as pd

    frame = pd.DataFrame(x)
    return frame.rolling(window, min_periods=min_count).std().shift(1).to_numpy()


# {
#   "責務": {"pick": "各行で、標準化した残りの絶対値が最大の組を選び、逆向きの側を返す"},
#   "処理": ["絶対値が閾値未満の行は建てない(組は-1、側は0)", "残りが正なら売り、負なら買い"],
#   "引数": {"z": "行×組の標準化した残り", "threshold": "閾値(0なら常に建てる)"},
#   "戻り値": ["(選んだ組の番号, 側)。建てない行は(-1, 0)"]
# }
def pick(z: np.ndarray, threshold: float):
    z = np.asarray(z, dtype=np.float64)
    filled = np.where(np.isfinite(z), np.abs(z), -1.0)
    best = filled.argmax(axis=1)
    rows = np.arange(len(z))
    top = z[rows, best]
    ok = np.isfinite(top) & (np.abs(top) >= threshold) & (filled.max(axis=1) >= 0)
    side = np.where(ok, -np.sign(top), 0.0)
    ok &= side != 0
    return np.where(ok, best, -1), np.where(ok, side, 0.0)
