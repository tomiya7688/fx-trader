# {
#   "責務": {
#     "stream_sizing": "日の損益の流れに、直前までの荒さで量を決める変動目標(ボラ目標)を当てて、損益の大きな日の支配を弱める部品"
#   },
#   "補足": [
#     "量は前日までの日の損益の荒さだけで決める(当日は使わない)。未来を使わない",
#     "日単位の近似であり、日中の損切り・在庫の上限そのものではない。日の損失上限(runtime/stops.py)とは別物",
#     "目標の荒さは、判断の時点までに出た窓の標準偏差の中央値(前方向に広がる中央値)で決めるので、流れごとの単位(bp)の差に依らず、未来の値を含まない"
#   ]
# }
import numpy as np
import pandas as pd


# {
#   "責務": {"vol_target": "日の損益に、直前lookback日の損益の標準偏差で割った量を掛ける(前日までだけを使う)"},
#   "処理": [
#     "損益の標準偏差を、前日までのlookback日の窓で出す(最低min_days日)",
#     "量=目標の荒さ÷その標準偏差。目標の荒さは、その日までに出た窓の標準偏差の中央値(単位を揃える。後の日を含めない)",
#     "量はcap倍までに抑える(荒さが極端に小さい日に膨らまない)"
#   ],
#   "引数": {
#     "daily": "index=日番号(昇順でなくてよい)の日の損益",
#     "lookback": "遡る日数",
#     "min_days": "量を決めるのに要る最低日数",
#     "cap": "量の上限(倍)"
#   },
#   "戻り値": {"scaled": "量を掛けた日の損益(量が決まらない最初の日々は除く)", "scale": "日ごとの量"},
#   "補足": ["日の並びが飛んでいても、行の並び(日の順)で直前を数える。取引の無い日は損益が無いので窓に入らない"]
# }
def vol_target(daily: pd.Series, lookback: int = 60, min_days: int = 20, cap: float = 3.0):
    d = daily.sort_index()
    # shift(1)で当日を窓から外す。sd[t]は前日までの損益だけで決まる
    sd = d.rolling(lookback, min_periods=min_days).std().shift(1)
    # 目標の荒さは、その日までのsdの中央値(expanding)。全期間の中央値は後の日を使うので使わない
    target = sd.expanding(min_periods=1).median()
    scale = (target / sd).clip(upper=cap)
    scale = scale.replace([np.inf, -np.inf], np.nan)
    ok = scale.notna()
    return (d * scale)[ok], scale[ok]
