# {
#   "責務": {"tables": "生成戦略の取引から、戦略ごと・場面ごとの成績の表を作る"},
#   "補足": [
#     "場面の番号は predict.blend の scene_codes と同じです",
#     "結果が確定する前の取引は使いません",
#     "trailing_table は、決済の時刻が指定の時刻以前の取引だけを使います",
#     "場面が分からない取引(場面-1)は、表に入れません"
#   ]
# }
from collections.abc import Sequence
from typing import Any

import numpy as np

from fx_trader.predict.blend import BlendSettings, scene_codes, trailing_mean
from fx_trader.predict.features import build_features
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule
from fx_trader.strategies.records import StrategyTrade

_DAY_MS = 86_400_000
# ばらつきがこれ以下なら、割り算をしない
_TINY = 1e-12


# {
#   "責務": {"scenes_of": "予測の時刻ごとの場面の番号を、その時刻までの足だけで作る"},
#   "処理": [
#     "基本の特徴(他の銘柄なし)を作る",
#     "値動きは、直近の平均を超えるか。流れの強さは、ADXが下限以上か",
#     "blendと同じ式で、場面の番号にする"
#   ],
#   "引数": {
#     "series": "1分足", "step_min": "予測の間隔(分)", "rule": "規則",
#     "settings": "場面の軸の設定。既定はBlendSettings"
#   },
#   "戻り値": {"scenes": "(予測の時刻の昇順, 場面の番号)。特徴がそろわない時刻は含めない"}
# }
def scenes_of(
    series: Series,
    step_min: int,
    rule: SessionRule = FX_CRYPTO_RULE,
    settings: BlendSettings | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    settings = settings or BlendSettings()
    features = build_features(series, step_min=step_min, others={}, rule=rule)
    if not len(features.ts_ms):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8)
    atr_rate = features.matrix[:, features.names.index("atr_rate")].astype(np.float64)
    adx = features.matrix[:, features.names.index("adx")]
    high = atr_rate > trailing_mean(features.ts_ms, atr_rate, settings.vol_window_days * _DAY_MS)
    return features.ts_ms, scene_codes(features.ts_ms, high, adx >= settings.adx_min)


# {
#   "責務": {"scene_table": "戦略と場面ごとの、取引の成績の表を作る"},
#   "処理": [
#     "場面が分かる取引を、戦略と場面で分ける",
#     "件数、損益の平均、勝率、損益の平均÷ばらつきを求める"
#   ],
#   "引数": {"trades": "生成戦略の取引", "by_account": "Trueなら口座の識別子でも分ける"},
#   "戻り値": {
#     "rows": "strategy、scene、count、mean_pnl_rate、win_rate、scoreを持つ表。戦略と場面の昇順",
#     "rows(続き)": "by_accountなら account_id も持ち、口座、戦略、場面の昇順",
#     "score": "件数が2未満かばらつきが0ならNone"
#   }
# }
def scene_table(trades: Sequence[StrategyTrade], by_account: bool = False) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[float]] = {}
    for item in trades:
        if item.scene >= 0:
            account = item.account_id if by_account else ""
            groups.setdefault((account, item.strategy, item.scene), []).append(item.pnl_rate)
    rows = []
    for (account, strategy, scene), values in sorted(groups.items()):
        pnl = np.array(values)
        std = float(pnl.std(ddof=1)) if len(pnl) > 1 else None
        score = float(pnl.mean()) / std if std is not None and std > _TINY else None
        rows.append(
            ({"account_id": account} if by_account else {})
            | {
                "strategy": strategy,
                "scene": scene,
                "count": len(pnl),
                "mean_pnl_rate": float(pnl.mean()),
                "win_rate": float((pnl > 0).mean()),
                "score": score,
            }
        )
    return rows


# {
#   "責務": {"trailing_table": "結果が確定した取引だけで、場面ごとの成績の表を作る"},
#   "処理": ["決済の時刻が指定の時刻以前の取引だけを選ぶ", "scene_tableにする"],
#   "引数": {
#     "trades": "生成戦略の取引", "asof_ms": "判断の時刻。この時刻に決済した取引は確定している",
#     "by_account": "Trueなら口座の識別子でも分ける"
#   },
#   "戻り値": {"rows": "scene_tableと同じ形"}
# }
def trailing_table(
    trades: Sequence[StrategyTrade], asof_ms: int, by_account: bool = False
) -> list[dict[str, Any]]:
    return scene_table([item for item in trades if item.exit_ms <= asof_ms], by_account)
