# {
#   "責務": {"regime_forward": "配分の候補を、続きを作れる流れと取引の追加費用で確かめる部品"},
#   "補足": ["設計は docs/features/regime-allocation.md にあります"]
# }
import numpy as np


# {
#   "責務": {"continuing": "指定の日以後にも値がある流れを選ぶ"},
#   "処理": ["値の大きさは見ず、値の有無だけを見る"],
#   "引数": {"frame": "日番号を索引にした日×流れの表", "end_day": "日番号"},
#   "戻り値": {"mask": "流れごとの真偽"}
# }
def continuing(frame, end_day: int) -> np.ndarray:
    return frame.loc[frame.index >= end_day].notna().any(axis=0).to_numpy()


# {
#   "責務": {"charge_trades": "取引1回あたりの追加費用を、日の損益から引く"},
#   "引数": {"frame": "日×流れの損益(bp)", "trades": "同じ形の取引数", "cost_bp": "取引1回の追加費用(bp)"},
#   "戻り値": {"frame": "費用を引いた新しい表。損益の欠けは欠けのまま、取引数の欠けは0件"}
# }
def charge_trades(frame, trades, cost_bp: float):
    count = trades.reindex(index=frame.index, columns=frame.columns).fillna(0.0)
    return frame - cost_bp * count.where(frame.notna(), 0.0)


# {
#   "責務": {"breakeven_bp": "費用を上げた時に、差が初めて0以下になる費用を直線で補って返す"},
#   "引数": {"costs": "昇順の費用(bp)", "diffs": "費用ごとの差"},
#   "戻り値": {"cost": "差が0になる費用。最大の費用でも正なら None"}
# }
def breakeven_bp(costs, diffs) -> float | None:
    if diffs[0] <= 0:
        return float(costs[0])
    for i in range(1, len(costs)):
        if diffs[i] <= 0:
            part = diffs[i - 1] / (diffs[i - 1] - diffs[i])
            return float(costs[i - 1] + part * (costs[i] - costs[i - 1]))
    return None
