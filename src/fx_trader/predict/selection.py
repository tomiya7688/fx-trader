# {
#   "責務": {
#     "selection": "自信の上位の割合を、未来を使わずに(直前の日々の分布から)決めて、取引する行を選ぶ"
#   },
#   "補足": [
#     "日の境界は日本時間7:00(UTC+2時間で日に割る。integration/streams.pyと同じ)",
#     "全期間の分位点で選ぶと、検証期間の分布を使ってしまう。ここでは前の日々の分位点だけを使う"
#   ]
# }
import numpy as np

_DAY_SHIFT_MS = 2 * 3_600_000
_DAY_MS = 86_400_000


# {
#   "責務": {"trailing_share_mask": "直前days日の自信の分布から閾値を決め、自信が上位shareの行を取引にする"},
#   "引数": {
#     "conf": "自信(大きいほど強い)", "ts_ms": "時刻(UTCミリ秒)", "share": "上位の割合(0〜1)",
#     "days": "遡る日数", "min_rows": "閾値を作るのに要る直前の行数"
#   },
#   "戻り値": {"mask": "取引する行。直前の行が足りない日はFalse"}
# }
def trailing_share_mask(
    conf: np.ndarray, ts_ms: np.ndarray, share: float, days: int = 30, min_rows: int = 200
) -> np.ndarray:
    conf = np.asarray(conf, dtype=np.float64)
    day = (np.asarray(ts_ms, dtype=np.int64) + _DAY_SHIFT_MS) // _DAY_MS
    order = np.argsort(day, kind="stable")
    sorted_day = day[order]
    mask = np.zeros(len(conf), dtype=bool)
    for d in np.unique(sorted_day):
        lo = np.searchsorted(sorted_day, d - days)
        hi = np.searchsorted(sorted_day, d)
        if hi - lo < min_rows:
            continue
        past = conf[order[lo:hi]]
        past = past[np.isfinite(past)]
        if len(past) < min_rows:
            continue
        threshold = np.quantile(past, 1 - share)
        rows = order[hi : np.searchsorted(sorted_day, d + 1)]
        mask[rows] = conf[rows] >= threshold
    return mask


# {
#   "責務": {"trade_mask": "自信が直前の上位shareで、かつ変動が直前の上位vol_shareの行だけを取引にする(高ボラ選別)"},
#   "処理": ["自信の閾値と変動の閾値は、どちらも直前days日の分布だけから決める", "vol_shareがNoneなら自信だけで選ぶ"],
#   "引数": {
#     "conf": "自信", "vol": "変動の大きさ(1本の変動やATR)", "ts_ms": "時刻",
#     "share": "自信の上位の割合", "vol_share": "変動の上位の割合(Noneは使わない)", "days": "遡る日数"
#   },
#   "戻り値": {"mask": "取引する行"},
#   "補足": ["費用は一定なので、値幅が大きい局面ほど費用の比が小さくなる。選別は、予想の向きと無関係に費用の比を下げる"]
# }
def trade_mask(
    conf: np.ndarray,
    vol: np.ndarray,
    ts_ms: np.ndarray,
    share: float,
    vol_share: float | None = 0.25,
    days: int = 30,
) -> np.ndarray:
    mask = trailing_share_mask(conf, ts_ms, share, days)
    if vol_share is not None:
        mask &= trailing_share_mask(vol, ts_ms, vol_share, days)
    return mask
