"""3規則の局面別の仮説を、前向きの取引だけで判定する(事前固定の基準。発注はしない)。

基準は結果を見る前に固定した値で、見たあとに変えない。設計: docs/features/discovery-forward.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_RULE_N = 150  # 規則全体の前向きの件数がこれ未満なら判定しない
MIN_GROUP_N = 30  # 仮説の局面と、その他の局面の両方に必要な件数
T_PASS = 1.5  # 仮説の局面の平均の日クラスタt値の合格線
STOP_DAYS = 90  # この日数を超えて仮説の局面の平均が負なら停止

# 規則 → (名前, 局面の列, 仮説の局面の値の集合)。見る前に固定した3つ
HYPOTHESES: dict[str, tuple[str, str, frozenset[str]]] = {
    "disc_spike60": ("荒れだけで効く", "荒さ", frozenset({"荒れ"})),
    "disc_crowd240": (
        "日本時間12〜18時だけ強い",
        "JST時間帯",
        frozenset({"12"}),
    ),  # 12=12時始まりの6時間
    "disc_bounce60": ("日本時間18時台と6時台が強い(仮説段階)", "JST時間帯", frozenset({"18", "6"})),
}


# {
#   "責務": {"cluster_mean_t": "取引の損益の平均と、日ごとにクラスタした頑健なt値を返す"},
#   "処理": ["平均を引いた残差を日ごとに合計", "その二乗和の平方根を件数で割って標準誤差にする"],
#   "引数": {"y": "損益(bp)の配列", "day": "日の配列(クラスタ)"},
#   "戻り値": {"result": "(件数, 平均, t値)。件数2未満や分散0はt値NaN"}
# }
def cluster_mean_t(y: np.ndarray, day: np.ndarray) -> tuple[int, float, float]:
    n = len(y)
    if n == 0:
        return 0, float("nan"), float("nan")
    m = float(np.mean(y))
    _, inv = np.unique(day, return_inverse=True)
    s = np.zeros(inv.max() + 1)
    np.add.at(s, inv, y - m)
    se = float(np.sqrt(np.sum(s**2))) / n
    t = m / se if n >= 2 and se > 0 else float("nan")
    return n, m, t


# {
#   "責務": {"judge_rule": "1規則の前向きの取引を、固定した仮説と基準で判定する"},
#   "処理": ["件数の不足なら未判定", "仮説の局面とその他の平均・t値", "合格・停止・継続を決める"],
#   "引数": {"fwd": "前向き取引の表(net,day,局面の列)", "rule": "規則名"},
#   "戻り値": {"result": "判定の辞書。state は 未判定/合格/停止/継続"}
# }
def judge_rule(fwd: pd.DataFrame, rule: str) -> dict:
    name, col, vals = HYPOTHESES[rule]
    g = fwd[fwd["rule"] == rule]
    out: dict = {"仮説": name, "規則の前向き件数": int(len(g)), "日数": int(g["day"].nunique())}
    if len(g) < MIN_RULE_N:
        return {**out, "state": "未判定", "理由": f"前向き{len(g)}件(<{MIN_RULE_N})"}
    inside = g[g[col].astype(str).isin(vals)]
    rest = g[~g[col].astype(str).isin(vals)]
    if len(inside) < MIN_GROUP_N or len(rest) < MIN_GROUP_N:
        return {**out, "state": "未判定", "理由": f"局面の件数不足(内{len(inside)}・外{len(rest)})"}
    ni, mi, ti = cluster_mean_t(inside["net"].to_numpy(), inside["day"].to_numpy())
    nr, mr, tr = cluster_mean_t(rest["net"].to_numpy(), rest["day"].to_numpy())
    out |= {"内": {"n": ni, "平均bp": mi, "t": ti}, "外": {"n": nr, "平均bp": mr, "t": tr}}
    if mi < 0 and out["日数"] >= STOP_DAYS:
        return {**out, "state": "停止", "理由": "仮説の局面の平均が負"}
    if mi > 0 and mi > mr and ti >= T_PASS:
        return {**out, "state": "合格"}
    return {**out, "state": "継続"}
