# {
#   "責務": {"allocation.cards": "流れ(規則×銘柄)ごとのカードを、区切りより前に決済した取引だけから作る"},
#   "補足": [
#     "配分器はカードの値だけを使います。設計: docs/features/risk-budget-allocator.md",
#     "取引表の列: ts, exit, rule, sym, net(費用後bp), gross(費用の前bp), cost_ref, day, 荒さ, JST時間帯, 強さ"
#   ]
# }
import math

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import newey_west_variance
from fx_trader.integration.reliability_axes import axes_at


# {
#   "責務": {"day_cluster_se": "1取引の平均の標準誤差を、日でまとめた自己相関に強い分散で出す"},
#   "処理": ["日ごとに平均からのずれを合計する(取引のない日は0)", "Newey-Westの分散を件数で割る"],
#   "引数": {"net": "取引の値", "day": "取引の日の番号"},
#   "戻り値": ["標準誤差。2日未満はinf"]
# }
def day_cluster_se(net, day) -> float:
    net = np.asarray(net, dtype=float)
    day = np.asarray(day, dtype=np.int64)
    if len(net) < 2 or day.max() == day.min():
        return math.inf
    sums = np.bincount(day - day.min(), weights=net - net.mean())
    return float(math.sqrt(max(newey_west_variance(sums), 0.0) * len(sums)) / len(net))


# {
#   "責務": {"shrink_weight": "値幅を0の側へ縮める重みを返す"},
#   "引数": {
#     "mean": "1取引の平均", "se": "標準誤差", "halves_agree": "前半と後半の符号が同じか",
#     "disagree_factor": "符号が違う時に掛ける値"
#   },
#   "戻り値": ["0から1の重み"]
# }
def shrink_weight(mean: float, se: float, halves_agree: bool, disagree_factor: float) -> float:
    if not mean > 0 or not math.isfinite(se):
        return 0.0
    weight = max(0.0, 1.0 - (se / mean) ** 2)
    return weight if halves_agree else weight * disagree_factor


# {
#   "責務": {"_regime": "局面の名前(荒さと日本時間の区切り)を返す"},
#   "引数": {"t": "取引表", "hours": "区切りの時間数"},
#   "戻り値": ["局面の名前の配列"]
# }
def _regime(t: pd.DataFrame, hours: int) -> np.ndarray:
    block = (t["JST時間帯"].astype(int) // hours).astype(str)
    return (t["荒さ"].astype(str) + "|" + block).to_numpy()


# {
#   "責務": {"_open_at_entry": "建てた時点で開いている件数(自分を含む)を返す"},
#   "引数": {"ts": "建てた時刻", "end": "決済の時刻"},
#   "戻り値": ["件数の配列"]
# }
def _open_at_entry(ts: np.ndarray, end: np.ndarray) -> np.ndarray:
    started = np.searchsorted(np.sort(ts), ts, side="right")
    finished = np.searchsorted(np.sort(end), ts, side="right")
    return (started - finished).astype(float)


# {
#   "責務": {"build_cards": "区切りより前に決済した取引から、全部の流れのカードを作る"},
#   "処理": [
#     "流れごとに、費用後の平均・日でまとめた誤差・縮めの重み・不利な動きの分位を出す",
#     "局面ごとの建てた時点の同時件数の平均を出す",
#     "他の流れとの日の損益の相関と、信頼の多軸の値を添える"
#   ],
#   "引数": {"t": "取引表", "until_ms": "この時刻までに決済した取引だけを使う", "cfg": "固定値"},
#   "戻り値": ["{cards, 局面の同時件数, 同時件数の全体の平均, 区切り}"],
#   "エラー": ["区切りより前の取引がない時(ValueError)"]
# }
def build_cards(t: pd.DataFrame, until_ms: int, cfg: dict) -> dict:
    inside = (t["exit"] <= until_ms).to_numpy()
    past = t[inside]
    if past.empty:
        raise ValueError("区切りより前に決済した取引がありません")
    concurrency = _open_at_entry(t["ts"].to_numpy(), t["exit"].to_numpy())[inside]
    regimes = _regime(past, cfg["session_hours"])
    by_regime = pd.Series(concurrency).groupby(regimes).mean()
    names = (past["rule"] + "|" + past["sym"]).to_numpy()
    daily = past.assign(flow=names).pivot_table(
        index="day", columns="flow", values="net", aggfunc="sum", fill_value=0.0
    )
    corr = daily.corr() if len(daily.columns) > 1 else None
    cards = {}
    for name in sorted(set(names)):
        at = names == name
        g = past[at].sort_values(["ts", "exit"], kind="stable")
        net = g["net"].to_numpy(dtype=float)
        mean = float(net.mean())
        se = day_cluster_se(net, g["day"].to_numpy())
        half = len(net) // 2
        agree = half > 0 and bool(np.sign(net[:half].mean()) == np.sign(net[half:].mean()))
        weight = shrink_weight(mean, se, agree, cfg["sign_disagree_factor"])
        if len(net) < cfg["min_trades"]:
            weight = 0.0
        cost = float(g["cost_ref"].mean())
        low = float(np.quantile(g["gross"].to_numpy(), 1 - cfg["adverse_quantile"]))
        related = {}
        if corr is not None:
            others = corr[name].drop(name).dropna()
            related = {
                k: round(float(others[k]), 3)
                for k in others.abs().sort_values(ascending=False).index[:3]
            }
        axes = axes_at(
            {
                "decided": g["exit"].to_numpy(),
                "net": net,
                "conf": g["強さ"].to_numpy(dtype=float),
            },
            until_ms,
        )
        found = math.isfinite(se)
        cards[name] = {
            "段": "研究",
            "件数": len(net),
            "取引のあった日数": int(g["day"].nunique()),
            "値幅bp": mean,
            "標準誤差bp": se if found else None,
            "95%区間bp": [mean - 1.96 * se, mean + 1.96 * se] if found else None,
            "前半後半の符号が同じ": agree,
            "縮めの重み": weight,
            "縮めた値幅bp": weight * mean,
            "過去の平均の費用bp": cost,
            "縮めた費用の前の値幅bp": weight * mean + cost,
            "不利な動き99%bp": max(float(cfg["adverse_floor_bp"]), -low),
            "保有ms": int((g["exit"] - g["ts"]).median()),
            "同時件数の平均": float(concurrency[at].mean()),
            "同時件数の95%点": float(np.quantile(concurrency[at], 0.95)),
            "相関の大きい流れ": related,
            "信頼の軸": axes,
            "局面ごとの値幅bp": {
                str(k): float(v) for k, v in g.groupby("荒さ")["net"].mean().items()
            },
        }
    return {
        "cards": cards,
        "局面の同時件数": {str(k): float(v) for k, v in by_regime.items()},
        "同時件数の全体の平均": float(concurrency.mean()),
        "区切り": int(until_ms),
    }


# {
#   "責務": {"expected_concurrency": "取引ごとの見込みの同時件数を、カードの局面の表から引く"},
#   "引数": {"t": "取引表", "built": "build_cardsの結果", "cfg": "固定値"},
#   "戻り値": ["件数の配列。未知の局面は全体の平均、下限1"]
# }
def expected_concurrency(t: pd.DataFrame, built: dict, cfg: dict) -> np.ndarray:
    table = built["局面の同時件数"]
    overall = built["同時件数の全体の平均"]
    found = [table.get(k, overall) for k in _regime(t, cfg["session_hours"])]
    return np.maximum(1.0, np.array(found, dtype=float))


# {
#   "責務": {"card_inputs": "取引ごとに、配分器へ渡す値幅と不利な動きをカードから引く"},
#   "処理": ["重みが0の流れとカードのない流れは値幅0にして、配らない"],
#   "引数": {"t": "取引表", "built": "build_cardsの結果", "cfg": "固定値"},
#   "戻り値": ["費用の前の値幅bpの配列", "不利な動きの割合の配列"]
# }
def card_inputs(t: pd.DataFrame, built: dict, cfg: dict):
    edge = np.zeros(len(t))
    adverse = np.full(len(t), cfg["adverse_floor_bp"] / 1e4)
    for i, name in enumerate(t["rule"] + "|" + t["sym"]):
        card = built["cards"].get(name)
        if card is None:
            continue
        adverse[i] = card["不利な動き99%bp"] / 1e4
        if card["縮めの重み"] > 0:
            edge[i] = card["縮めた費用の前の値幅bp"]
    return edge, adverse
