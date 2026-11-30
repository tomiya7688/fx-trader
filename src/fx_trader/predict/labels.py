# {
#   "責務": {"labels": "予測の時刻から正解の終わりの時刻までの中値の変化と、その向きを作る"}
# }
from dataclasses import dataclass

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule


# {
#   "責務": {"Labels": "行ごとの正解を、同じ長さの配列で保持する"},
#   "フィールド": {
#     "direction": "上が1、下が-1、変化なしが0(int8)。validがFalseの行は0",
#     "change": "正解の終わりの時刻までの中値の差。validがFalseの行はnan",
#     "spread": "予測の時のスプレッド", "valid": "正解が作れる行はTrue"
#   }
# }
@dataclass(frozen=True, eq=False)
class Labels:
    direction: np.ndarray
    change: np.ndarray
    spread: np.ndarray
    valid: np.ndarray


# {
#   "責務": {"make_labels": "指定の足の位置ごとに、正解の終わりの時刻までの正解を作る"},
#   "処理": [
#     "予測の時刻(足の開始の1分後)と時間幅から、正解の終わりの時刻を求める",
#     "終わりの時刻の1分前に始まる正解の足を探す",
#     "正解の足があり、位置の差が分の差と同じ(途中に抜けがない)行を選ぶ",
#     "正解の終わりが予測の時刻より後でない行(休日の前の1日後)は除く",
#     "2つの足の終値の差を求める",
#     "差の大きさがスプレッド以下なら変化なし、それ以外は差の符号にする"
#   ],
#   "引数": {
#     "series": "1分足", "index": "予測で使う最後の足の位置",
#     "horizon_min": "予想の時間幅(分)。1440は当日の終わりまで、11440は1日後",
#     "rule": "取引日の規則。既定はFXと暗号資産。株式の規則では1日後は使えない",
#     "market": "fxかcrypto。1日後の場合は必ず指定する"
#   },
#   "戻り値": {"labels": "indexと同じ順と長さの正解"},
#   "エラー": {"ValueError": "1日後で、市場の種類の指定がない"},
#   "補足": [
#     "当日の終わりまでの正解の終わりは、予測の時刻より後の最初の全決済の時刻です",
#     "1日後の正解の終わりは、sessions.day_exit_msの時刻です"
#   ]
# }
def make_labels(
    series: Series,
    index: np.ndarray,
    horizon_min: int,
    rule: SessionRule = FX_CRYPTO_RULE,
    *,
    market: str | None = None,
) -> Labels:
    ts = series.ts_ms
    start_ms = ts[index]
    # 正解の足の開始
    last_ms = rule.label_end_ms(start_ms + MINUTE_MS, horizon_min, market) - MINUTE_MS
    end = np.searchsorted(ts, last_ms)
    # 終わりが予測の時刻以前の行は、持てる時間がないので正解を作らない
    valid = (end < len(ts)) & (last_ms > start_ms)
    valid[valid] = ts[end[valid]] == last_ms[valid]
    # 時刻は昇順で重複がないので、位置の差と分の差が同じなら、途中に抜けがない
    valid[valid] = end[valid] - index[valid] == (last_ms - start_ms)[valid] // MINUTE_MS
    change = np.full(len(index), np.nan)
    change[valid] = series.close[end[valid]] - series.close[index[valid]]
    spread = series.spread[index]
    # float64の丸め誤差で、スプレッドと同じ大きさの変化を向きありにしない
    moved = np.abs(change) > spread * (1 + 1e-9) + 1e-12
    direction = np.where(moved, np.sign(change), 0).astype(np.int8)
    return Labels(direction, change, spread, valid)
