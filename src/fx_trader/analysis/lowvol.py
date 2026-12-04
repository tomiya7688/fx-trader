"""低ボラの日に絞った日足の規則の損益(bp)を作る部品です。将来の情報は使いません。"""

import numpy as np
import pandas as pd

# 規則の名前(固定。変更は設計書の追記に書く)
RULES = ["R1", "R2", "R3a", "R3b", "R4", "R5"]
GATES = ["ALL", "LV1", "LV5"]
# 売買の往復費用(bp)と、夜ごとの持ち越し費用(bp)
COST_RT_BP = 3.0
COST_NIGHT_BP = 1.5


# {
#   "責務": {"parkinson": "高安から日ごとのParkinsonボラ(対数の高安の幅)を出す"},
#   "引数": {"high": "高値", "low": "安値"},
#   "戻り値": {"vol": "ボラの列(高値<安値の壊れた足はNaN)"}
# }
def parkinson(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    ok = (high >= low) & (low > 0)
    out = np.full(len(high), np.nan)
    out[ok] = np.log(high[ok] / low[ok]) / (2 * np.sqrt(np.log(2)))
    return out


# {
#   "責務": {"expanding_quantile_mask": "各日で、その日より前の履歴だけの分位点以下かを返す"},
#   "処理": ["値を1日ずらして履歴の分位点を求める", "履歴がmin_hist日未満の日はFalse"],
#   "引数": {
#     "x": "判定する量(その日に確定している値)",
#     "q": "分位(0〜1)",
#     "min_hist": "最小の履歴日数"
#   },
#   "戻り値": {"mask": "x[i]が、i以前の履歴の分位点以下なら真"},
#   "補足": ["履歴にx[i]自身を含める(その日までに確定している値のため先読みではない)"]
# }
def expanding_quantile_mask(x: pd.Series, q: float, min_hist: int = 250) -> pd.Series:
    thr = x.expanding(min_periods=min_hist).quantile(q)
    return (x <= thr) & thr.notna()


# {
#   "責務": {
#     "build_frame": "日足(o,h,l,c)から、規則の入力に要る列(ボラ・IBS・過去リターン・門)をそろえる"
#   },
#   "処理": [
#     "高安が壊れた足を除く",
#     "σ1=Parkinsonボラ、σ5=その5日平均、IBS=(c-l)/(h-l)、r1=前日の終値差、r20=20日の終値差を作る",
#     "門は日tの値をその日の確定情報とし、日tの建て方に使う時は1日ずらす"
#   ],
#   "引数": {"df": "列 date,o,h,l,c の日足"},
#   "戻り値": {"frame": "日付の添字つきの列"}
# }
def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df.loc[(df["h"] >= df["l"]) & (df["l"] > 0) & (df["o"] > 0)].copy()
    d = d.drop_duplicates("date").sort_values("date").set_index("date")
    d["s1"] = pd.Series(parkinson(d["h"].to_numpy(), d["l"].to_numpy()), index=d.index)
    d["s5"] = d["s1"].rolling(5).mean()
    rng = (d["h"] - d["l"]).replace(0, np.nan)
    d["ibs"] = (d["c"] - d["l"]) / rng
    d["ret_cc"] = d["c"].pct_change()
    d["r20"] = d["c"] / d["c"].shift(20) - 1
    d["lv1_done"] = expanding_quantile_mask(d["s1"], 1 / 3)  # 日tの終わりに確定
    d["lv5_done"] = expanding_quantile_mask(d["s5"], 1 / 3)
    d["trend200"] = d["c"] > d["c"].rolling(200).mean()
    return d


# {
#   "責務": {"rule_pnl": "規則と門から、日ごとの費用後の損益(bp)と稼働の印を出す"},
#   "処理": [
#     "前日までの情報で建玉(+1,0,-1)を決める。R2だけは日tの終わりに確定した情報で、",
#     "夜の建玉を決める",
#     "損益=建玉×(出口/入口-1)×1e4 から、往復費用と夜の費用を引く",
#     "建玉0の日は損益0・稼働なし"
#   ],
#   "引数": {
#     "f": "build_frameの結果",
#     "rule": "RULESの1つ",
#     "gate": "GATESの1つ",
#     "cost_scale": "費用の倍率(感度用)"
#   },
#   "戻り値": {"pnl": "日ごとの費用後bp(稼働なしはNaN)"},
#   "エラー": {"ValueError": "規則か門の名前が不明な時"}
# }
def rule_pnl(f: pd.DataFrame, rule: str, gate: str, cost_scale: float = 1.0) -> pd.Series:
    if rule not in RULES or gate not in GATES:
        raise ValueError(f"不明な規則か門: {rule} {gate}")
    # 門: 日tの建て方には前日(t-1)の確定値を使う。R2は日t自身の確定値を使う
    if gate == "ALL":
        g_prev = pd.Series(True, index=f.index)
        g_same = g_prev
    else:
        col = "lv1_done" if gate == "LV1" else "lv5_done"
        g_same = f[col]
        g_prev = f[col].shift(1, fill_value=False)
    if rule == "R2":
        pos = g_same.astype(float)
        exit_px = f["o"].shift(-1)
        ret = (exit_px / f["c"] - 1) * 1e4
        cost = (COST_RT_BP + COST_NIGHT_BP) * cost_scale
    else:
        if rule == "R1":
            pos = pd.Series(1.0, index=f.index)
        elif rule in ("R3a", "R3b"):
            ibs = f["ibs"].shift(1)
            pos = (ibs < 0.25).astype(float)
            if rule == "R3b":
                pos = pos - (ibs > 0.75).astype(float)
        elif rule == "R4":
            pos = np.sign(f["r20"].shift(1)).fillna(0.0)
        else:
            pos = -np.sign(f["ret_cc"].shift(1)).fillna(0.0)
        pos = pos * g_prev.astype(float)
        ret = (f["c"] / f["o"] - 1) * 1e4
        cost = COST_RT_BP * cost_scale
    pnl = pos * ret - np.abs(pos) * cost
    pnl[(pos == 0) | ret.isna()] = np.nan
    return pnl
