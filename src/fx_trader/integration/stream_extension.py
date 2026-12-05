"""打ち切られた流れを後ろへ延ばした版が、元の期間を再現するかを照合します。

再現した流れだけを、元の期間より後の確認に使います。設計は docs/features/stream-extension.md。
"""

import pandas as pd


# {
#   "責務": {"reproduced": "元の流れごとに、照合の日までの日の集合、取引数、損益が延ばした版と同じかを返す"},
#   "引数": {"old": "元の流れの表(stream, day, pnl_bp, trades)", "new": "延ばした版の表",
#     "upto_day": "照合する最後の日", "tol_bp": "損益の差の許容(bp)"},
#   "戻り値": {"same": "流れの名前から再現できたかへの辞書"}
# }
def reproduced(old: pd.DataFrame, new: pd.DataFrame, upto_day: int, tol_bp: float = 0.01) -> dict:
    old = old[old.day <= upto_day]
    new = new[new.day <= upto_day]
    later = {name: t.set_index("day").sort_index() for name, t in new.groupby("stream")}
    same = {}
    for name, t in old.groupby("stream"):
        a = t.set_index("day").sort_index()
        b = later.get(name)
        same[name] = bool(
            b is not None
            and a.index.equals(b.index)
            and ((a.pnl_bp - b.pnl_bp).abs() <= tol_bp).all()
            and (a.trades == b.trades).all()
        )
    return same
