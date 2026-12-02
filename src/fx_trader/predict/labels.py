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
    end, valid = _label_end(series, index, horizon_min, rule, market)
    change = np.full(len(index), np.nan)
    change[valid] = series.close[end[valid]] - series.close[index[valid]]
    spread = series.spread[index]
    # float64の丸め誤差で、スプレッドと同じ大きさの変化を向きありにしない
    moved = np.abs(change) > spread * (1 + 1e-9) + 1e-12
    direction = np.where(moved, np.sign(change), 0).astype(np.int8)
    return Labels(direction, change, spread, valid)


# {
#   "責務": {"_label_end": "行ごとの正解の足の位置と、正解が作れるかを返す"},
#   "処理": [
#     "予測の時刻(足の開始の1分後)と時間幅から、正解の終わりの時刻を求める",
#     "終わりの時刻の1分前に始まる正解の足を探し、途中に抜けがない行を選ぶ"
#   ],
#   "引数": {
#     "series": "1分足", "index": "予測で使う最後の足の位置", "horizon_min": "時間幅(分)",
#     "rule": "取引日の規則", "market": "fxかcrypto"
#   },
#   "戻り値": ["正解の足の位置(int64の配列)", "正解が作れる行はTrue"]
# }
def _label_end(
    series: Series, index: np.ndarray, horizon_min: int, rule: SessionRule, market: str | None
) -> tuple[np.ndarray, np.ndarray]:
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
    return end, valid


# {
#   "責務": {"barrier_labels": "正解を、上下の壁のどちらに先に触れたかで作り直す(三つの壁の正解)"},
#   "処理": [
#     "make_labelsと同じ正解の足の位置までを、予測の足の次の足から1本ずつ調べる",
#     "中値の高値が上の壁(終値+幅)に届けば変化は+幅、安値が下の壁に届けば-幅にする",
#     "同じ足で両方に届いた場合は、その足の終値との差にする(どちらが先か分からないため)",
#     "どちらにも届かなければ、従来どおり終わりの足の終値との差にする",
#     "向きは、変化の大きさがスプレッドを超えるかで決める(make_labelsと同じ)"
#   ],
#   "引数": {
#     "series": "1分足", "index": "予測で使う最後の足の位置", "horizon_min": "時間幅(分)",
#     "width": "行ごとの壁の幅(価格)。0以下かnanの行は従来の正解のまま",
#     "rule": "取引日の規則", "market": "fxかcrypto"
#   },
#   "戻り値": {"labels": "indexと同じ順と長さの正解"},
#   "補足": [
#     "売買の模擬は損切り(ATRの倍数)で決済するので、同じ幅の壁で作ると、学ぶ物と稼ぐ物がそろいます",
#     "正解が作れる行(valid)は、make_labelsと同じです"
#   ]
# }
def barrier_labels(
    series: Series,
    index: np.ndarray,
    horizon_min: int,
    width: np.ndarray,
    rule: SessionRule = FX_CRYPTO_RULE,
    *,
    market: str | None = None,
) -> Labels:
    base = make_labels(series, index, horizon_min, rule, market=market)
    end, valid = _label_end(series, index, horizon_min, rule, market)
    width = np.asarray(width, dtype=np.float64)
    use = valid & np.isfinite(width) & (width > 0)
    change = base.change.copy()
    rows = np.flatnonzero(use)
    if rows.size:
        start = index[rows].astype(np.int64)
        stop = end[rows].astype(np.int64)
        entry = series.close[start]
        upper, lower = entry + width[rows], entry - width[rows]
        result = np.full(rows.size, np.nan)
        open_rows = np.ones(rows.size, dtype=bool)
        for step in range(1, int((stop - start).max()) + 1):
            live = open_rows & (start + step <= stop)
            if not live.any():
                break
            bar = start[live] + step
            up = series.high[bar] >= upper[live]
            down = series.low[bar] <= lower[live]
            hit = up | down
            value = np.where(
                up & down,
                series.close[bar] - entry[live],
                np.where(up, width[rows][live], -width[rows][live]),
            )
            where = np.flatnonzero(live)
            result[where[hit]] = value[hit]
            open_rows[where[hit]] = False
        touched = np.isfinite(result)
        change[rows[touched]] = result[touched]
    moved = np.abs(change) > base.spread * (1 + 1e-9) + 1e-12
    direction = np.where(valid & moved, np.sign(np.nan_to_num(change)), 0).astype(np.int8)
    return Labels(direction, change, base.spread, valid)
