"""仮想取引の成績を、年と規則ごとに費用の前の値と費用へ分ける。

差引bp = 費用の前bp − 基本の往復費用 − 手数料 − 価格差の超過 − 持ち越し費用。検定値は同じ日の取引を1つのまとまりにする。
設計: docs/features/discovery-forward.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fx_trader.discovery.forward_judge import cluster_mean_t


# {
#   "責務": {"cost_breakdown": "年と規則ごとの件数、費用の前の平均、費用の内訳、差引の平均と合計と検定値を返す"},
#   "処理": ["有限でない値を拒む", "UTCの年を付ける", "年と規則ごとに平均を取り、差引は日クラスタのt値を付ける"],
#   "引数": {
#     "t": "取引(ts[ms],rule,net[基本費用を引いたbp],fee_bp[手数料],spread_bp[価格差の超過],carry_bp[日本時間6時またぎの持ち越し費用],day)",
#     "base_bp": "netに既に入っている往復費用"
#   },
#   "戻り値": {"result": "1行=年×規則の表"},
#   "エラー": ["損益か費用に欠けか非有限があれば ValueError"]
# }
def cost_breakdown(t: pd.DataFrame, base_bp: float) -> pd.DataFrame:
    if not np.isfinite(
        t[["ts", "net", "fee_bp", "spread_bp", "carry_bp"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("取引表に欠けか非有限の値があります")
    year = pd.to_datetime(t["ts"], unit="ms", utc=True).dt.year
    rows = []
    for (y, rule), g in t.groupby([year, t["rule"]]):
        after = g["net"] - g["fee_bp"] - g["spread_bp"] - g["carry_bp"]
        _, mean, tv = cluster_mean_t(after.to_numpy(), g["day"].to_numpy())
        rows.append(
            {
                "年": int(y),
                "規則": rule,
                "件数": len(g),
                "費用の前bp": float(g["net"].mean() + base_bp),
                "手数料bp": float(g["fee_bp"].mean()),
                "価格差超過bp": float(g["spread_bp"].mean()),
                "持ち越しbp": float(g["carry_bp"].mean()),
                "差引bp": mean,
                "差引の合計bp": float(after.sum()),
                "t": tv,
            }
        )
    return pd.DataFrame(rows)
