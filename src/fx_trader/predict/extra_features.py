# {
#   "責務": {
#     "extra_features": "5分格子の終値・高値・安値から、分数階差分・値幅の比・歩み値の偏り・値動きの揺れ・銘柄間の順位の特徴を作る"
#   },
#   "補足": [
#     "どの特徴も、その行の時刻までに確定した値だけから作る(rollingとshiftだけ。未来は使わない)",
#     "欠けた足(nan)は直前の値で埋めて畳み込みに使い、窓にnanが残る行は呼ぶ側が除く",
#     "設計は docs/features/method-improvements.md の「特徴」"
#   ]
# }
import numpy as np
import pandas as pd

# 分数階差分の既定の次数と、重みを打ち切る長さ(5分足の本数)
FRACDIFF_ORDER = 0.4
FRACDIFF_WIDTH = 100
# 標準化に使う窓(5分足の本数。1日=288本)
_STD_WINDOW = 288


# {
#   "責務": {"fracdiff_weights": "分数階差分の重み(wk=-w(k-1)*(d-k+1)/k。w0は和が0になるよう置き換える)を返す"},
#   "引数": {"order": "差分の次数(0〜1)", "width": "重みの本数"},
#   "戻り値": {"weights": "長さwidthの重み。先頭が現在の値にかかる"}
# }
def fracdiff_weights(order: float, width: int) -> np.ndarray:
    w = np.ones(width)
    for k in range(1, width):
        w[k] = -w[k - 1] * (order - k + 1) / k
    # 重みの和を0にする(価格の水準に依らない、長い記憶を持つ過去との差の重み付き和にする)
    w[0] = -w[1:].sum()
    return w


# {
#   "責務": {"fracdiff": "対数終値の分数階差分を、直近の標準偏差で割って返す(水準の記憶を残しつつ定常にした値)"},
#   "処理": ["欠けは直前の値で埋める", "重みとの畳み込みで各時刻の値を作る(その時刻より前だけを使う)", "前の288本の標準偏差で割る(shift 1)"],
#   "引数": {"log_close": "対数終値(nan可)", "order": "次数", "width": "重みの本数"},
#   "戻り値": {"values": "log_closeと同じ長さ。先頭のwidth本はnan"}
# }
def fracdiff(
    log_close: np.ndarray, order: float = FRACDIFF_ORDER, width: int = FRACDIFF_WIDTH
) -> np.ndarray:
    filled = pd.Series(log_close).ffill().to_numpy()
    out = np.full(len(filled), np.nan)
    if len(filled) < width:
        return out
    raw = np.convolve(np.nan_to_num(filled), fracdiff_weights(order, width), mode="full")
    out[width - 1 :] = raw[width - 1 : len(filled)]
    std = pd.Series(out).rolling(_STD_WINDOW, min_periods=_STD_WINDOW // 2).std().shift(1)
    return out / std.to_numpy()


# {
#   "責務": {"range_ratio": "高値と安値の幅(Parkinson)の二乗の短期平均と長期平均の比の対数を返す"},
#   "引数": {"high": "高値", "low": "安値", "short": "短い窓", "long": "長い窓"},
#   "戻り値": {"values": "対数の比。値動きの幅が急に広がった時に大きい"}
# }
def range_ratio(high: np.ndarray, low: np.ndarray, short: int = 12, long: int = _STD_WINDOW):
    h = pd.Series(np.log(high / low) ** 2)
    ratio = h.rolling(short, min_periods=short // 2).mean() / (
        h.rolling(long, min_periods=long // 2).mean() + 1e-18
    )
    return np.log(ratio + 1e-12).to_numpy()


# {
#   "責務": {"return_skew": "1本ごとの対数リターンの歪度(ローリング)を返す。急落後の戻りや急騰後の失速の目印"},
#   "引数": {"log_close": "対数終値", "window": "窓の本数"},
#   "戻り値": {"values": "歪度"}
# }
def return_skew(log_close: np.ndarray, window: int = 72) -> np.ndarray:
    r1 = pd.Series(log_close).diff()
    return r1.rolling(window, min_periods=window // 2).skew().to_numpy()


# {
#   "責務": {"vol_of_vol": "短期の実現分散(対数)の揺れ(標準偏差)を返す。値動きの大きさが不安定な局面の目印"},
#   "引数": {"log_close": "対数終値", "short": "実現分散の窓", "long": "揺れを測る窓"},
#   "戻り値": {"values": "実現分散の対数の標準偏差"}
# }
def vol_of_vol(log_close: np.ndarray, short: int = 12, long: int = _STD_WINDOW) -> np.ndarray:
    r1 = pd.Series(log_close).diff()
    rv = np.log((r1**2).rolling(short, min_periods=short // 2).sum() + 1e-18)
    return rv.rolling(long, min_periods=long // 2).std().to_numpy()


# {
#   "責務": {"cross_rank": "同じ時刻の複数銘柄の値の順位(0〜1、中央0.5)を、銘柄ごとの列で返す"},
#   "引数": {"table": "行=時刻、列=銘柄の値"},
#   "戻り値": {"ranks": "同じ形。1銘柄だけの行は0.5"},
#   "補足": ["同時刻の他銘柄の値だけを使うので、未来は使わない"]
# }
def cross_rank(table: pd.DataFrame) -> pd.DataFrame:
    count = table.notna().sum(axis=1)
    rank = table.rank(axis=1, method="average")
    out = rank.sub(1).div((count - 1).replace(0, np.nan), axis=0)
    return out.fillna(0.5).where(table.notna())
