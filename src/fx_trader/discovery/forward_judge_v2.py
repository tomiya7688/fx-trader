"""3規則の局面の仮説の判定の版2。見る日を固定し、毎日実行しても見る回数が増えない(発注はしない)。

版1(forward_judge.py)は変えません。版2は開始日より後の取引だけを使います。
設計: docs/features/discovery-forward.md
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fx_trader.costs.canonical import canonical_net_bp, load_cost_model
from fx_trader.discovery.forward3 import COST_BP
from fx_trader.discovery.forward_judge import HYPOTHESES, MIN_GROUP_N, MIN_RULE_N

HOLD_MIN = {"disc_spike60": 60, "disc_bounce60": 60, "disc_crowd240": 240}
TABLE_COST_BP = COST_BP  # 取引表が引いている往復の費用(取引表の作成元の定数)
NOTIONAL_JPY = 10_000.0


# {
#   "責務": {"with_canonical": "取引表に、正本の費用の後の損益(net_canonical)の列を足す"},
#   "処理": ["銘柄・時刻・保有から正本の費用を引き、表が引いていた往復2bpと置き換える"],
#   "引数": {"t": "取引表(sym, ts, rule, net)"},
#   "戻り値": ["列を足した写し"]
# }
def with_canonical(t: pd.DataFrame) -> pd.DataFrame:
    out = t.reset_index(drop=True).copy()
    if out.empty:
        out["net_canonical"] = pd.Series(dtype=float)
        return out
    cost = load_cost_model().table(
        out["sym"].tolist(),
        out["ts"].to_numpy(),
        out["rule"].map(HOLD_MIN).to_numpy() * 60_000,
        NOTIONAL_JPY,
    )
    out["net_canonical"] = canonical_net_bp(out["net"], TABLE_COST_BP, cost["total_bp"])
    return out


# {
#   "責務": {"load_config": "版2の固定の設定を読み、開始日を日の番号にする"},
#   "処理": ["TOMLを読み、開始日(UTC)をエポックからの日数にする"],
#   "引数": {"path": "config/disc3_judge_v2.toml"},
#   "戻り値": ["{start_day, alpha, rule}"]
# }
def load_config(path: Path) -> dict:
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    start = pd.Timestamp(cfg["start_date"], tz="UTC")
    return {
        "start_day": int(start.timestamp()) // 86_400,
        "alpha": float(cfg["alpha"]),
        "rule": dict(cfg["rule"]),
    }


# {
#   "責務": {"daily_arrays": "取引を、日ごとの(内の件数, 内の合計, 外の件数, 外の合計)にする"},
#   "引数": {"y": "損益(bp)", "inside": "仮説の局面の真偽", "day": "0始まりの日の番号", "n_days": "日の数"},
#   "戻り値": ["長さn_daysの配列4本"]
# }
def daily_arrays(y: np.ndarray, inside: np.ndarray, day: np.ndarray, n_days: int):
    inside = np.asarray(inside, dtype=bool)
    out = []
    for m in (inside, ~inside):
        out.append(np.bincount(day[m], minlength=n_days).astype(float))
        out.append(np.bincount(day[m], weights=y[m], minlength=n_days).astype(float))
    return tuple(out)


# {
#   "責務": {"cum_stats": "日ごとの集計から、各日の終わりまでの件数・平均・日クラスタt値を返す"},
#   "処理": [
#     "最後の軸(日)で累積する",
#     "残差の日の合計の二乗和を、累積の和だけで計算する",
#     "t0は補正なし(版1と同じ)、t1は日の数Gの小標本の補正(sqrt((G-1)/G)倍)"
#   ],
#   "引数": {"n_in": "内の件数", "s_in": "内の合計", "n_out": "外の件数", "s_out": "外の合計"},
#   "戻り値": ["{n_in, n_out, mean_in, mean_out, g(内の取引がある日の数), t0, t1}"]
# }
def cum_stats(n_in, s_in, n_out, s_out) -> dict:
    n1, s1 = np.cumsum(n_in, axis=-1), np.cumsum(s_in, axis=-1)
    n2, s2 = np.cumsum(n_out, axis=-1), np.cumsum(s_out, axis=-1)
    g = np.cumsum(np.asarray(n_in) > 0, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m1, m2 = s1 / n1, s2 / n2
        ss = (
            np.cumsum(np.square(s_in), axis=-1)
            - 2 * m1 * np.cumsum(np.multiply(s_in, n_in), axis=-1)
            + m1**2 * np.cumsum(np.square(n_in), axis=-1)
        )
        se = np.sqrt(np.clip(ss, 0, None)) / n1
        t0 = np.where((n1 >= 2) & (se > 1e-12), m1 / se, np.nan)
        t1 = t0 * np.sqrt(np.clip(g - 1, 0, None) / np.maximum(g, 1))
    return {"n_in": n1, "n_out": n2, "mean_in": m1, "mean_out": m2, "g": g, "t0": t0, "t1": t1}


# {
#   "責務": {"critical_t": "取引日gで合格に要るt値を返す"},
#   "処理": [
#     "daily: 固定の値",
#     "looks: 水準を見る回数で等分し、自由度g-1のt分布の片側の点",
#     "obf: c*sqrt(max_days/g)。cは連続監視で一度でも超える確率がalphaになる値"
#   ],
#   "引数": {"rule": "候補の辞書", "g": "取引日", "alpha": "1規則の片側の水準"},
#   "戻り値": ["必要なt値"]
# }
def critical_t(rule: dict, g: int, alpha: float) -> float:
    if rule["kind"] == "daily":
        return float(rule["t"])
    if rule["kind"] == "looks":
        return float(stats.t.ppf(1 - alpha / len(rule["days"]), max(g - 1, 1)))
    c = stats.norm.ppf(1 - alpha / 2)
    return float(c * np.sqrt(rule["max_days"] / g))


# {
#   "責務": {"pass_days": "各日の終わりに合格の条件を満たすかを返す(見ない日は偽)"},
#   "処理": [
#     "全体150件以上・内と外が各30件以上・内の平均が正で外より大きい",
#     "候補の見る日だけで、t値が必要な値以上かを見る",
#     "dailyは版1と同じ補正なしのt値、ほかは小標本の補正のあるt値"
#   ],
#   "引数": {"s": "cum_statsの結果", "rule": "候補の辞書", "alpha": "1規則の片側の水準", "need_better": "外より大きい条件を使うか"},
#   "戻り値": ["真偽の配列"]
# }
def pass_days(s: dict, rule: dict, alpha: float, need_better: bool = True) -> np.ndarray:
    g = s["g"]
    base = (
        (s["n_in"] + s["n_out"] >= MIN_RULE_N)
        & (s["n_in"] >= MIN_GROUP_N)
        & (s["n_out"] >= MIN_GROUP_N)
        & (s["mean_in"] > 0)
    )
    if need_better:
        base &= s["mean_in"] > s["mean_out"]
    prev = np.concatenate([np.zeros_like(g[..., :1]), g[..., :-1]], axis=-1)
    if rule["kind"] == "daily":
        return base & (g >= rule["min_days"]) & (s["t0"] >= rule["t"])
    if rule["kind"] == "looks":
        out = np.zeros(g.shape, dtype=bool)
        for d in rule["days"]:
            out |= base & (g == d) & (prev < d) & (s["t1"] >= critical_t(rule, d, alpha))
        return out
    look = (g >= rule["min_days"]) & (g <= rule["max_days"]) & (g > prev)
    need = np.full(g.shape, np.inf)
    for d in range(rule["min_days"], rule["max_days"] + 1):
        need[g == d] = critical_t(rule, d, alpha)
    return base & look & (s["t1"] >= need)


# {
#   "責務": {"judge_v2": "1規則を、版2の事前固定の基準で判定する"},
#   "処理": [
#     "開始日より前の取引を捨てる",
#     "仮説の局面の取引がある日がGに届き、その後の日の取引がある時だけ、G日目までの値で1回見る",
#     "前に見た結果は書き換えない。前の結果があるのに、前の条件(開始日・alpha・見る日)と今の条件が違えば、読み直さずエラーにする",
#     "合格が出れば合格、最後の見る日でも出なければ不合格、それ以外は継続",
#     "戻り値に、今回使った条件を「条件」として入れる(次回の照合に使う)"
#   ],
#   "引数": {"fwd": "前向きの取引(rule, net, day, 局面の列)", "rule": "規則名", "cfg": "{start_day, alpha, rule}", "previous": "前回の同じ規則の結果(条件を含む)"},
#   "戻り値": ["判定の辞書(条件を含む)"],
#   "エラー": [
#     "候補の種類がlooksでない時(ValueError)",
#     "前の結果が空でなく、前の条件が無い、または今の条件と違う時(ValueError、新しい出力ファイルが必要)"
#   ]
# }
def judge_v2(fwd: pd.DataFrame, rule: str, cfg: dict, previous: dict | None = None) -> dict:
    if cfg["rule"]["kind"] != "looks":
        raise ValueError("版2の判定は、固定の見る日(looks)だけに対応します")
    cond = {
        "start_day": cfg["start_day"],
        "alpha": cfg["alpha"],
        "days": list(cfg["rule"]["days"]),
    }
    stored = (previous or {}).get("見た結果", [])
    # 前の結果を流用するのは、事前に固定した条件が同じ時だけにする
    if stored and (previous or {}).get("条件") != cond:
        raise ValueError(
            "事前に固定した条件(開始日・alpha・見る日)が変わったため、前の結果は使えません。"
            "新しい出力ファイルが必要です"
        )
    name, col, vals = HYPOTHESES[rule]
    g = fwd[(fwd["rule"] == rule) & (fwd["day"] >= cfg["start_day"])]
    inside = g[col].astype(str).isin(vals).to_numpy()
    in_days = np.unique(g["day"].to_numpy()[inside])
    seen = {r["取引日"]: r for r in stored}
    results = []
    for d in cfg["rule"]["days"]:
        if d in seen:
            results.append(seen[d])
            continue
        if len(in_days) < d or int(g["day"].max()) <= in_days[d - 1]:
            break
        last = in_days[d - 1]
        m = g["day"].to_numpy() <= last
        day = g["day"].to_numpy()[m] - cfg["start_day"]
        s = cum_stats(*daily_arrays(g["net"].to_numpy()[m], inside[m], day, int(day.max()) + 1))
        ok = bool(pass_days(s, cfg["rule"], cfg["alpha"])[-1])
        results.append(
            {
                "取引日": d,
                "最後の日": int(last),
                "内": {"n": int(s["n_in"][-1]), "平均bp": float(s["mean_in"][-1])},
                "外": {"n": int(s["n_out"][-1]), "平均bp": float(s["mean_out"][-1])},
                "t": float(s["t1"][-1]),
                "必要なt": critical_t(cfg["rule"], d, cfg["alpha"]),
                "合格": ok,
            }
        )
    passed = any(r["合格"] for r in results)
    done = len(results) == len(cfg["rule"]["days"])
    nxt = None if passed or done else cfg["rule"]["days"][len(results)]
    return {
        "仮説": name,
        "仮説の局面の取引日": int(len(in_days)),
        "次に見る取引日": nxt,
        "見た結果": results,
        "条件": cond,
        "state": "合格" if passed else "不合格" if done else "継続",
    }
