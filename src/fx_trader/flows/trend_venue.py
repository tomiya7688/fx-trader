"""暗号資産の日足の順張りを、円の建玉と費用で測る部品です。判断の日より後の値は使いません。"""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# 刻みの倍数が浮動小数点の誤差で1つ減らないようにする幅
_EPS = 1e-9


# {
#   "責務": {"asset_signal": "規則ごとの向きを平均して、銘柄の向きにする"},
#   "引数": {"rules": "規則ごとの向きの列(-1、0、1)", "long_only": "真なら売りの向きを0にする"},
#   "戻り値": {"signal": "-1から1の向き"}
# }
def asset_signal(rules: Sequence[np.ndarray], long_only: bool) -> np.ndarray:
    stack = np.asarray(rules, dtype=np.float64)
    if long_only:
        stack = np.clip(stack, 0.0, None)
    return stack.mean(axis=0)


# {
#   "責務": {"order_units": "向きと建玉の円から、注文できる数量を返す"},
#   "処理": ["刻みへ0の側に切り捨てる", "最小の注文に届かない時は0にする"],
#   "引数": {
#     "signal": "向き", "stake_yen": "向きが1の時の建玉の円", "price": "判断の時の1単位の円",
#     "minimum": "最小の注文数量", "step": "数量の刻み"
#   },
#   "戻り値": {"units": "符号つきの数量"}
# }
def order_units(
    signal: np.ndarray, stake_yen: float, price: np.ndarray, minimum: float, step: float
) -> np.ndarray:
    units = np.floor(np.abs(signal) * stake_yen / price / step + _EPS) * step
    units[units < minimum - step * _EPS] = 0.0
    return np.sign(signal) * units


# {
#   "責務": {"pnl_table": "数量と約定の値から、日ごとの損益の内訳を円で返す"},
#   "処理": [
#     "i番目の判断の数量を、i番目の値からi+1番目の値まで持つ",
#     "直した数量の円に片道の費用を掛け、最後の建玉の閉じは最後の日に足す",
#     "持ち越しは、またぐ回数と次の値の時価で掛ける"
#   ],
#   "引数": {
#     "units": "判断ごとの数量(n)。最後の判断は使わない", "price": "約定の値(n)",
#     "crossings": "区間ごとの持ち越しの区切りをまたぐ回数(n-1)",
#     "fee_bp": "片道の手数料", "spread_bp": "往復の価格差", "slip_bp": "往復の滑り",
#     "hold_bp": "1回の持ち越し"
#   },
#   "戻り値": ["gross、fee、spread、slip、holding、netの列(n-1)の辞書"],
#   "エラー": ["長さの食い違い、2点未満、正でない値(ValueError)"]
# }
def pnl_table(
    units: np.ndarray,
    price: np.ndarray,
    crossings: np.ndarray,
    fee_bp,
    spread_bp,
    slip_bp,
    hold_bp: float,
) -> dict[str, np.ndarray]:
    n = len(price)
    if n < 2 or len(units) != n or len(crossings) != n - 1:
        raise ValueError("数量と値はn(2以上)、またぐ回数はn-1の長さにします")
    if not np.all(np.isfinite(price) & (price > 0)):
        raise ValueError("値は正の有限の値にします")
    held = units[:-1]
    gross = held * np.diff(price)
    traded = np.abs(np.diff(held, prepend=0.0)) * price[:-1]
    traded[-1] += abs(held[-1]) * price[-1]
    fee = traded * fee_bp * 1e-4
    spread = traded * spread_bp / 2 * 1e-4
    slip = traded * slip_bp / 2 * 1e-4
    holding = hold_bp * 1e-4 * crossings * np.abs(held) * price[1:]
    return {
        "gross": gross,
        "fee": fee,
        "spread": spread,
        "slip": slip,
        "holding": holding,
        "net": gross - fee - spread - slip - holding,
    }


# {
#   "責務": {"sharpe": "暦日の損益の年率シャープを返す"},
#   "引数": {"daily": "日ごとの損益"},
#   "戻り値": {"out": "年率シャープ。揺れが0なら0"}
# }
def sharpe(daily: np.ndarray) -> float:
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd * np.sqrt(365)) if sd > 0 else 0.0


# {
#   "責務": {"shift_p": "向きの列を円環にずらしても、実際以上の成績が出る確率を返す"},
#   "処理": ["下限以上の全部のずれ幅で、銘柄の向きを同じ幅だけずらして成績を計算する"],
#   "引数": {
#     "signal": "(日, 銘柄)の向き", "score": "向きから成績を返す関数",
#     "min_shift": "ずらし幅の下限の日数"
#   },
#   "戻り値": {"p": "1を足して数えた片側の確率"},
#   "エラー": {"ValueError": "ずらし幅が1つも無い時"}
# }
def shift_p(signal: np.ndarray, score: Callable[[np.ndarray], float], min_shift: int) -> float:
    shifts = range(min_shift, len(signal) - min_shift + 1)
    if min_shift < 1 or not len(shifts):
        raise ValueError("ずらせる幅がありません")
    real = score(signal)
    hits = sum(score(np.roll(signal, s, axis=0)) >= real for s in shifts)
    return float((1 + hits) / (1 + len(shifts)))


# {
#   "責務": {"regime_labels": "判断の日までの値で、値の向きと揺れの高低の組を返す"},
#   "処理": [
#     "向きは、直近の日数の前の値より高ければ1、他は0",
#     "高低は、直近の揺れがそれより前の揺れの中央値より大きければ1、他は0",
#     "履歴が足りない日は-1"
#   ],
#   "引数": {"price": "日ごとの値", "trend_days": "向きを測る日数", "vol_days": "揺れを測る日数"},
#   "戻り値": ["向きの組", "揺れの高低の組"]
# }
def regime_labels(price: np.ndarray, trend_days: int, vol_days: int):
    n = len(price)
    trend = np.full(n, -1)
    trend[trend_days:] = (price[trend_days:] > price[:-trend_days]).astype(int)
    high = np.full(n, -1)
    # vol[k] は price[k + vol_days] までの値で作った揺れ
    vol = sliding_window_view(np.diff(np.log(price)), vol_days).std(axis=1, ddof=1)
    for k in range(vol_days, len(vol)):
        high[k + vol_days] = int(vol[k] > np.median(vol[:k]))
    return trend, high
