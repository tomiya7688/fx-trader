# {
#   "責務": {"capitulation_forward": "急落後の反発(XRP)の前向き記録と、その判定の部品"},
#   "補足": [
#     "合図の特徴と学習はdiagnose_capitulationと同じ関数です。ここは固定後の使い方を持ちます",
#     "約定は受け取った気配で数え、買いは売値(ask)、売りは買値(bid)です。発注はしません",
#     "設計は docs/features/capitulation-leadlag.md の「前向きの記録」です"
#   ]
# }
import numpy as np

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
# GMOのレバレッジの持ち越しの境目(日本時間6時=UTC21時)
ROLLOVER_UTC_MS = 21 * HOUR_MS


# {
#   "責務": {"thresholds": "学習の行の予測の分布から、下側と上側の合図の境目を返す"},
#   "処理": [
#     "有限で0でない予測だけを使う(予測0は建てられない行)",
#     "R38と同じ丸め方にする。割合の半分を1%刻みへ丸める(0.05は上下2%ずつになる)"
#   ],
#   "引数": {"score": "学習の行の予測", "share": "両端の合計の割合の指定"},
#   "戻り値": ["下側の境目、上側の境目"]
# }
def thresholds(score: np.ndarray, share: float) -> tuple[float, float]:
    used = score[np.isfinite(score) & (score != 0)]
    levels = np.percentile(used, np.linspace(0, 100, 101))
    return float(levels[int(round(share / 2 * 100))]), float(
        levels[int(round((1 - share / 2) * 100))]
    )


# {
#   "責務": {"sides": "予測を境目と比べて、向きを返す"},
#   "引数": {"score": "予測", "low": "下側の境目", "high": "上側の境目"},
#   "戻り値": ["1は買い、-1は売り、0は建てない"]
# }
def sides(score: np.ndarray, low: float, high: float) -> np.ndarray:
    signal = np.isfinite(score) & (score != 0) & ((score <= low) | (score >= high))
    return np.where(signal, np.sign(np.nan_to_num(score)), 0).astype(int)


# {
#   "責務": {"one_at_a_time": "建玉を同時に1本にした時に建てる合図を選ぶ"},
#   "引数": {"ts_ms": "合図の時刻(昇順)", "hold_ms": "持つ長さ"},
#   "戻り値": ["建てる行はTrue"]
# }
def one_at_a_time(ts_ms: np.ndarray, hold_ms: int) -> np.ndarray:
    keep = np.zeros(len(ts_ms), dtype=bool)
    free = None
    for i, when in enumerate(ts_ms):
        if free is None or when >= free:
            keep[i] = True
            free = when + hold_ms
    return keep


# {
#   "責務": {"_first_quote": "ある時刻以後の、最初の正しい気配の位置を返す"},
#   "引数": {"tops": "(受信時刻、買値、売値)の配列", "at_ms": "時刻", "max_wait_ms": "待つ上限"},
#   "戻り値": ["位置。上限までに無ければNone"],
#   "補足": ["買値が売値以上の行は使いません"]
# }
def _first_quote(tops, at_ms: int, max_wait_ms: int):
    recv, bid, ask = tops
    i = int(np.searchsorted(recv, at_ms))
    while i < len(recv) and recv[i] - at_ms <= max_wait_ms:
        if 0 < bid[i] < ask[i]:
            return i
        i += 1
    return None


# {
#   "責務": {"quote_fill": "1件の取引を、受け取った気配で出入りした値にする"},
#   "処理": [
#     "判断の時刻に遅れを足した時刻以後の最初の気配で入る",
#     "判断の時刻に持つ長さと遅れを足した時刻以後の最初の気配で出る",
#     "買いは売値で入り買値で出る。売りはその逆"
#   ],
#   "引数": {
#     "tops": "(受信時刻、買値、売値)の配列の組", "ts_ms": "判断の時刻", "side": "1か-1",
#     "hold_ms": "持つ長さ", "latency_ms": "注文の遅れ", "max_wait_ms": "気配を待つ上限"
#   },
#   "戻り値": ["値と時刻と費用の前の損益(bp)の対応。気配が無ければNone"]
# }
def quote_fill(tops, ts_ms: int, side: int, hold_ms: int, *, latency_ms: int, max_wait_ms: int):
    recv, bid, ask = tops
    entry = _first_quote(tops, ts_ms + latency_ms, max_wait_ms)
    exit_ = _first_quote(tops, ts_ms + hold_ms + latency_ms, max_wait_ms)
    if entry is None or exit_ is None:
        return None
    price_in = ask[entry] if side > 0 else bid[entry]
    price_out = bid[exit_] if side > 0 else ask[exit_]
    return {
        "entry_ms": int(recv[entry]),
        "exit_ms": int(recv[exit_]),
        "entry": float(price_in),
        "exit": float(price_out),
        "gross_bp": float(side * np.log(price_out / price_in) * 1e4),
        "entry_spread_bp": float((ask[entry] - bid[entry]) / (ask[entry] + bid[entry]) * 2e4),
        "exit_spread_bp": float((ask[exit_] - bid[exit_]) / (ask[exit_] + bid[exit_]) * 2e4),
    }


# {
#   "責務": {"recorder_down": "入りか出の前後で気配が全く届いていない(記録の停止)かを返す"},
#   "処理": [
#     "注文が当たる時刻からoutage_msの間に1件も受信がなければ停止とする",
#     "停止は取引の相手の条件ではなく記録の欠けなので、気配の欠けと分けて数える"
#   ],
#   "引数": {
#     "recv": "気配の受信時刻(昇順)", "ts_ms": "判断の時刻", "hold_ms": "持つ長さ",
#     "latency_ms": "注文の遅れ", "outage_ms": "停止とみなす無音の長さ"
#   },
#   "戻り値": ["停止ならTrue"]
# }
def recorder_down(recv, ts_ms: int, hold_ms: int, *, latency_ms: int, outage_ms: int) -> bool:
    for at in (ts_ms + latency_ms, ts_ms + hold_ms + latency_ms):
        i = int(np.searchsorted(recv, at))
        if i == len(recv) or recv[i] - at > outage_ms:
            return True
    return False


# {
#   "責務": {"holding_fee_bp": "持つ間にまたぐ持ち越しの境目の数から、手数料を返す"},
#   "引数": {"entry_ms": "入りの時刻", "exit_ms": "出の時刻", "per_day_bp": "1回の手数料(bp)"},
#   "戻り値": ["手数料(bp)"]
# }
def holding_fee_bp(entry_ms: int, exit_ms: int, per_day_bp: float) -> float:
    crossed = (exit_ms - ROLLOVER_UTC_MS) // DAY_MS - (entry_ms - ROLLOVER_UTC_MS) // DAY_MS
    return float(crossed * per_day_bp)


# {
#   "責務": {"day_bounds": "取引の値の平均と、日の塊を考えた上下の限界を返す"},
#   "処理": ["同じ日の取引は独立でないとして、日ごとの残差の和から平均の標準誤差を求める"],
#   "引数": {"values": "取引ごとの値", "day": "取引ごとの日の番号", "z": "片側の限界の倍率"},
#   "戻り値": ["平均、下限、上限、件数、日数の対応。日が2未満ならNone"]
# }
def day_bounds(values: np.ndarray, day: np.ndarray, z: float):
    names, index = np.unique(day, return_inverse=True)
    if len(names) < 2:
        return None
    mean = float(values.mean())
    total = np.bincount(index, weights=values - mean)
    error = float(np.sqrt((total**2).sum() * len(names) / (len(names) - 1)) / len(values))
    return {
        "mean": mean,
        "lower": mean - z * error,
        "upper": mean + z * error,
        "trades": int(len(values)),
        "days": int(len(names)),
    }


# {
#   "責務": {"verdict": "実行の費用の追加分を、固定した合否に当てる"},
#   "処理": [
#     "件数か日数が足りなければ件数不足",
#     "上限がpass_upper_bp以下なら合格、下限がfail_lower_bpを超えれば不合格、他は確かめられない"
#   ],
#   "引数": {"costs": "取引ごとの追加の費用(bp)", "day": "日の番号", "rule": "固定した合否の値"},
#   "戻り値": ["状態と、平均と限界の対応"]
# }
def verdict(costs: np.ndarray, day: np.ndarray, rule: dict) -> dict:
    found = day_bounds(costs, day, rule["z"]) if len(costs) else None
    short = (
        found is None or found["trades"] < rule["min_trades"] or found["days"] < rule["min_days"]
    )
    if short:
        state = "件数不足"
    elif found["upper"] <= rule["pass_upper_bp"]:
        state = "合格"
    elif found["lower"] > rule["fail_lower_bp"]:
        state = "不合格"
    else:
        state = "確かめられない"
    return {"state": state, "bounds": found}


# {
#   "責務": {"pnl_power": "過去の日の損益を引き直して、前向きの損益の判定が通る割合を測る"},
#   "処理": [
#     "過去の暦の日(取引の無い日を含む)を20日の塊で引き直し、horizon日の道を作る",
#     "取引1件の平均にshift_bpを足して、日の塊を考えた片側の下限が0を超える割合を数える"
#   ],
#   "引数": {
#     "day_sum": "暦の日ごとの損益の和(bp)", "count": "暦の日ごとの取引数",
#     "horizon": "前向きの日数", "shift_bp": "1件の平均へ足す値", "draws": "道の数",
#     "seed": "乱数の種", "z": "片側の倍率"
#   },
#   "戻り値": ["通る割合、取引数の中央値、合計の損益(bp)の5・50・95%点の対応"]
# }
def pnl_power(day_sum, count, *, horizon, shift_bp, draws, seed, z=1.645, block=20) -> dict:
    rng = np.random.default_rng(seed)
    blocks = -(-horizon // block)
    starts = rng.integers(0, len(day_sum) - block + 1, size=(draws, blocks))
    at = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :horizon]
    n = count[at]
    total = day_sum[at] + shift_bp * n
    trades = n.sum(axis=1)
    used = (n > 0).sum(axis=1)
    mean = total.sum(axis=1) / np.maximum(trades, 1)
    residual = total - mean[:, None] * n
    error = np.sqrt((residual**2).sum(axis=1) * used / np.maximum(used - 1, 1))
    error = error / np.maximum(trades, 1)
    passed = (used >= 2) & (mean - z * error > 0)
    return {
        "pass_chance": float(passed.mean()),
        "median_trades": float(np.median(trades)),
        "total_bp_q": [float(v) for v in np.percentile(total.sum(axis=1), [5, 50, 95])],
    }
