"""判断の単位の表。流れの規則が出す建て候補1件を、費用の正本の後の円にそろえる。

設計は docs/features/evolved-experts.md の「実装の順序」1。結果の列(gross_bp、net_bp、yen、end)は
学習の目的と評価にだけ使い、入力の特徴には使わない(feature_columns が除く)。
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

# 結果の列。判断の時点では分からない
OUTCOME = ("net", "net_bp", "gross_bp", "yen", "end")


# {
#   "責務": {"build_units": "規則の建て候補の表を、正本の費用の後の円を持つ判断の単位の表にする"},
#   "処理": [
#     "規則ごとの保有分から約定の時刻と保有の終わりを作る",
#     "費用の前=表の費用後+表の費用、費用の後=費用の前-正本の費用、円=費用の後×建玉",
#     "時刻の順に並べる"
#   ],
#   "引数": {
#     "raw": "建て候補の表(ts, sym, rule, dir, net。netは表の費用後bp)",
#     "hold_min": "規則ごとの保有の分", "table_cost_bp": "表が引いていた往復の費用(bp)",
#     "delay_ms": "判断から約定までの遅れ(ms)",
#     "cost_bp": "(銘柄,約定の時刻,保有ms,建玉)から正本の費用(bp)を返す関数",
#     "notional_yen": "1件の建玉(円)"
#   },
#   "戻り値": {"table": "時刻の順の表。gross_bp, cost_bp, net_bp, yen, end を足したもの"},
#   "エラー": ["表に無い規則はValueError"]
# }
def build_units(
    raw: pd.DataFrame,
    hold_min: Mapping[str, int],
    table_cost_bp: float,
    delay_ms: int,
    cost_bp: Callable[..., np.ndarray],
    notional_yen: float,
) -> pd.DataFrame:
    unknown = set(raw["rule"]) - set(hold_min)
    if unknown:
        raise ValueError(f"保有の分が無い規則: {sorted(unknown)}")
    t = raw.sort_values(["ts", "rule", "sym"], kind="stable").reset_index(drop=True)
    hold_ms = (t["rule"].map(hold_min) * 60_000).to_numpy()
    entry = t["ts"].to_numpy() + delay_ms
    t["end"] = entry + hold_ms
    t["gross_bp"] = t["net"] + table_cost_bp
    t["cost_bp"] = np.asarray(cost_bp(t["sym"].to_numpy(), entry, hold_ms, notional_yen))
    t["net_bp"] = t["gross_bp"] - t["cost_bp"]
    t["yen"] = t["net_bp"] / 10_000 * notional_yen
    return t


# {
#   "責務": {"feature_columns": "入力の特徴に使える列だけを返す(結果の列と費用の列を除く)"},
#   "引数": {"table": "判断の単位の表"},
#   "戻り値": ["列名の一覧"]
# }
def feature_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in OUTCOME and c != "cost_bp"]
