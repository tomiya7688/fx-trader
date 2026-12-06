# ruff: noqa: E501
# {
#   "責務": {"settle_cost": "決済日の前向きの追加の滑りを、固定した件数で1回だけ区間にして読む部品"},
#   "補足": ["設計は docs/features/yen-ceiling-architecture.md の2節と config/settle_cost_interim.toml。発注はしません"]
# }
from pathlib import Path

import numpy as np

from fx_trader.flows import settle_early

STATES = ("外す", "続ける")


# {
#   "責務": {"judge": "追加の滑りがそろう決済日の先頭の固定の件数で、日の平均のt区間を1回だけ判定する"},
#   "処理": [
#     "1日の値は全部の組の追加の滑り(slip_bp)の平均です。組が欠けるか値の無い日は数えず、欠けた日として数だけ出します",
#     "件数が足りない間は、平均も区間も出しません(途中で見て止めないため)",
#     "区間の下限がしきい値を超える時だけ「外す」、それ以外は「続ける」です"
#   ],
#   "引数": {"records": "前向きの記録の行", "cfg": "固定値の[judge]"},
#   "戻り値": {"found": "state、days、need、missing_days、判定の時は期間、平均、下限、上限"},
#   "エラー": {"ValueError": "追加の滑りに有限でない値がある時"}
# }
def judge(records: list[dict], cfg: dict) -> dict:
    pairs = set(cfg["pairs"])
    held: dict = {}
    for row in records:
        if row["name"] != cfg["name"] or row["latency_ms"] != cfg["latency_ms"]:
            continue
        if row["day"] < cfg["first_day"] or row["pair"] not in pairs:
            continue
        # 同じ日・組の行が重なっても、後の1件だけを使います
        held.setdefault(row["day"], {})[row["pair"]] = row.get("slip_bp")
    whole = {
        day: float(np.mean(list(got.values())))
        for day, got in held.items()
        if len(got) == len(pairs) and None not in got.values()
    }
    # 非有限の値は比較がすべて偽になり「続ける」で固定されるので、止めます
    if not np.isfinite(list(whole.values())).all():
        raise ValueError("追加の滑りに有限でない値があります")
    days = sorted(whole)
    need = cfg["days"]
    if len(days) < need:
        return {
            "state": "未判定",
            "days": len(days),
            "need": need,
            "missing_days": len(held) - len(days),
        }
    last = days[need - 1]
    values = np.array([whole[d] for d in days[:need]])
    mean = float(values.mean())
    half = float(cfg["t_crit"] * values.std(ddof=1) / np.sqrt(need))
    return {
        "state": STATES[0] if mean - half > cfg["threshold_bp"] else STATES[1],
        "days": need,
        "need": need,
        "missing_days": sum(d <= last and d not in whole for d in held),
        "first": days[0],
        "last": last,
        "mean_bp": mean,
        "lower_bp": mean - half,
        "upper_bp": mean + half,
    }


# {
#   "責務": {"keep": "最初の確定した判定を保存し、後の作り直しでは保存した値を返す"},
#   "引数": {"path": "判定の保存先", "found": "judgeの結果"},
#   "戻り値": {"kept": "固定された判定、まだ確定が無ければfound"},
#   "副作用": ["保存先を書きます"],
#   "エラー": {"ValueError": "保存が読めないか知らない状態の時は上書きしません"}
# }
def keep(path: Path, found: dict) -> dict:
    return settle_early.keep_first(path, found, STATES)
