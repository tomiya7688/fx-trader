"""主要な結論の統計監査(選択バイアス、独立の証拠、劣化、費用、検出力、前向き判定の動作特性、目標の算術)。

入力: results/discovery/disc3_trades_all.csv と、発見に使わなかった銘柄の取引表(--oos)。
出力: results/analysis/audit/audit.json と標準出力。
設計と判定の基準: docs/verification/20261204-statistics-audit.md
"""

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis import audit
from fx_trader.analysis import inference_overfit as io
from fx_trader.discovery.forward_judge import HYPOTHESES
from fx_trader.integration.expected_profit import SPREAD_BP

DISC = ["BTC", "ETH", "SOL", "XRP"]
CUT = "2026-11-01"  # これ以後は気配の足が混ざった入力なので除く
RULES = ["disc_spike60", "disc_bounce60", "disc_crowd240"]
SEARCH_TRIALS = 1_103_951  # docs/features/discovery-log.md の記録


# {
#   "責務": {"daily": "取引表を、日の通し番号の全ての日に並べた日の損益合計と件数にする"},
#   "処理": ["日で合計する", "取引のない日を0で埋める"],
#   "引数": {"g": "列 net と day の表", "days": "日番号の配列"},
#   "戻り値": {"result": "(合計, 件数)"}
# }
def daily(g: pd.DataFrame, days: np.ndarray):
    s = g.groupby("day")["net"].sum().reindex(days).fillna(0.0).to_numpy()
    n = g.groupby("day")["net"].size().reindex(days).fillna(0).to_numpy(float)
    return s, n


# {
#   "責務": {"per_trade": "取引1件あたりの平均を、銘柄をまたいで日でまとめた比推定量とHACの標準誤差で返す"},
#   "処理": ["平均=合計/件数", "残差の日系列にNewey-Westを当てる"],
#   "引数": {"g": "取引表"},
#   "戻り値": {"result": "n、mean(bp)、se、t。件数0は n=0 のみ"}
# }
def per_trade(g: pd.DataFrame) -> dict:
    if g.empty:
        return {"n": 0}
    days = np.arange(g["day"].min(), g["day"].max() + 1)
    s, n = daily(g, days)
    mean = float(s.sum() / n.sum())
    se = float(math.sqrt(len(s) * io.newey_west_variance(s - mean * n)) / n.sum())
    return {"n": int(n.sum()), "days": len(s), "mean": mean, "se": se, "t": mean / se}


# {
#   "責務": {"describe_daily": "日の損益の列の要約(日シャープ、歪度、尖度、HAC t、必要な日数)を返す"},
#   "処理": ["日シャープと高次の積率を出す", "試行数ごとに偶然の最大を引いた残りの日シャープを出す"],
#   "引数": {"x": "日の損益"},
#   "戻り値": {"result": "要約の辞書"}
# }
def describe_daily(x: np.ndarray) -> dict:
    sr = io.sharpe_ratio(x)
    sk, ku = io.moments(x)
    out = {"days": len(x), "daily_sharpe": sr, "annual_sharpe": sr * math.sqrt(365),
           "skew": sk, "kurt": ku, "hac_t": io.hac_tstat(x)["t"],
           "win_rate_active": float((x[x != 0] > 0).mean()),
           "win_rate_all_days": float((x > 0).mean()),
           "min_trl_days": io.min_track_record_length(sr, 0.0, sk, ku)}  # fmt: skip
    # 選択の後の日シャープ: 試行 N の帰無の最大(日シャープ換算 E[max z]/√T)を引く
    out["selection_adjusted_annual_sharpe"] = {
        str(n): max(sr - io.expected_max_sharpe(n, 1.0) / math.sqrt(len(x)), 0.0) * math.sqrt(365)
        for n in (3, 100, 1000, 10000, SEARCH_TRIALS)
    }
    out["power"] = {
        f"縮め{int(h * 100)}%": {
            "days_80power": audit.days_for_power(sr * (1 - h)),
            **{f"power_{d}d": audit.power_one_sided(sr * (1 - h), d) for d in (30, 60, 90, 365)},
        }
        for h in (0.0, 0.5)
    }
    return out


# {
#   "責務": {"gate_blocks": "前向き判定の再抽出に使う、日ごとの(損益, 局面内)のかたまりを作る"},
#   "処理": ["規則の取引を日に分ける", "帰無の型に応じて損益の平均を置き換える"],
#   "引数": {"g": "規則の取引表", "rule": "規則名", "scenario": "history / no_regime / no_edge"},
#   "戻り値": {"blocks": "日の順の一覧"}
# }
def gate_blocks(g: pd.DataFrame, rule: str, scenario: str):
    _, col, vals = HYPOTHESES[rule]
    inside = g[col].astype(str).isin(vals).to_numpy()
    y = g["net"].to_numpy(float).copy()
    if scenario != "history":  # 局面の差を消す。no_edge は平均も0にする
        target = 0.0 if scenario == "no_edge" else y.mean()
        for m in (inside, ~inside):
            y[m] += target - y[m].mean()
    day = g["day"].to_numpy()
    out = []
    for d in range(day.min(), day.max() + 1):
        m = day == d
        out.append((y[m], inside[m]))
    return out


# {
#   "責務": {"sharpe_diff_size": "シャープ差の検定が、実際の日の損益の形(裾・依存)で名目の水準を守るかを測る"},
#   "処理": ["2系列の組を日シャープが同じになるようにずらす", "組のまま再抽出した標本で検定し、棄却の割合を数える"],
#   "引数": {"a": "日の損益", "b": "日の損益", "n_days": "標本の日数", "reps": "繰り返し"},
#   "戻り値": {"rate": "片側5%の棄却の割合"}
# }
def sharpe_diff_size(a: np.ndarray, b: np.ndarray, n_days: int, reps: int = 400) -> float:
    common = (io.sharpe_ratio(a) + io.sharpe_ratio(b)) / 2
    a = a - a.mean() + common * a.std(ddof=1)
    b = b - b.mean() + common * b.std(ddof=1)
    rng = np.random.default_rng(0)
    idx = io.stationary_bootstrap_indices(len(a), 10.0, reps, rng)
    hit = 0
    for k in range(reps):
        start = rng.integers(0, len(a))
        i = idx[k][:n_days] if n_days <= len(a) else np.resize(idx[k], n_days)
        i = (i + start) % len(a)
        hit += io.sharpe_diff_test(a[i], b[i], b=500, seed=k)["p_one_sided"] < 0.05
    return hit / reps


# {
#   "責務": {"canonical_cost": "往復2bpの仮定を、銘柄のスプレッドと手数料に置き換えた時の1件の平均と日の検定値を返す"},
#   "処理": ["往復2bpを足し戻し、銘柄のスプレッドと片道手数料の2倍を引く", "規則別と全部をまとめて測る"],
#   "引数": {"t": "遅れ5分の取引表", "days": "日番号の配列"},
#   "戻り値": {"result": "{費用の版: {mean_roundtrip_bp、規則別の比推定量、all11の日シャープとHAC t}}"}
# }
def canonical_cost(t: pd.DataFrame, days: np.ndarray) -> dict:
    with open("config/gmo_symbols.toml", "rb") as f:
        fee = tomllib.load(f)["fee_oneway_bp"]
    widest = max(SPREAD_BP.values())  # 未測定の銘柄には、測った銘柄の最大を置く
    # BCH・LTC は別の測定(docs/features/cross-venue-lag.md、直近約5日の中央値)がある
    versions = {"未測定は最大": SPREAD_BP, "BCH・LTCも実測": SPREAD_BP | {"BCH": 16.8, "LTC": 21.9}}
    out = {}
    for name, spread in versions.items():
        cost = t["sym"].map(spread).fillna(widest) + 2 * t["sym"].map(fee)
        g = t.assign(net=t["net"] + 2.0 - cost)
        x, _ = daily(g, days)
        out[name] = {
            "mean_roundtrip_bp": float(cost.mean()),
            "all": per_trade(g),
            **{rule: per_trade(g[g["rule"] == rule]) for rule in RULES},
            "daily_hac_t": io.hac_tstat(x)["t"],
            "annual_sharpe": io.sharpe_ratio(x) * math.sqrt(365),
        }
    return out


# {
#   "責務": {"main": "監査の全項目を計算して表示・保存する"},
#   "処理": ["取引表を読み込む", "規則別の証拠、まとめた日の損益、前向き判定、目標の算術を順に計算する"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    ap.add_argument("--oos", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/analysis/audit/audit.json"))
    ap.add_argument("--paths", type=int, default=1000)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[t["ts"] < pd.Timestamp(CUT, tz="UTC").value // 10**6]
    delayed = t[t["delay"] == "20分"]
    t = t[t["delay"] == "5分"].copy()
    t["year"] = pd.to_datetime(t["ts"], unit="ms", utc=True).dt.year
    days = np.arange(t["day"].min(), t["day"].max() + 1)
    res: dict = {"rows": int(len(t)), "symbols": sorted(t["sym"].unique())}

    # 1. 規則ごとの証拠
    res["rules"] = {}
    for rule in RULES:
        g = t[t["rule"] == rule]
        d, c = g[g["sym"].isin(DISC)], g[~g["sym"].isin(DISC)]
        span = np.arange(g["day"].min(), g["day"].max() + 1)
        sd, _ = daily(d, span)
        sc, _ = daily(c, span)
        r = {"disc": per_trade(d), "conf": per_trade(c), "all": per_trade(g),
             "disc_delay20": per_trade(delayed[(delayed["rule"] == rule) & delayed["sym"].isin(DISC)]),
             "disc_daily_sum_t": io.hac_tstat(sd)["t"],
             "conf_daily_sum_t": io.hac_tstat(sc)["t"],
             "conf_alpha_over_disc": audit.alpha_over_factor(sc, sd),
             "years": {str(y): per_trade(h) for y, h in g.groupby("year")}}  # fmt: skip
        early, late = per_trade(g[g["year"] <= 2023]), per_trade(g[g["year"] >= 2024])
        if early["n"] and late["n"]:
            diff = late["mean"] - early["mean"]
            r["late_minus_early"] = {
                "diff_bp": diff,
                "t": diff / math.hypot(early["se"], late["se"]),
            }
        a = r["all"]
        r["breakeven_cost_bp"] = {
            "point": a["mean"] + 2.0,
            "lower95": a["mean"] - 1.96 * a["se"] + 2.0,
        }
        r["effective_trials_explaining_disc_t"] = audit.effective_trials_for_z(
            r["disc_daily_sum_t"]
        )
        res["rules"][rule] = r
    res["expected_max_z"] = {str(n): io.expected_max_sharpe(n, 1.0)
                             for n in (3, 100, 1000, 10000, SEARCH_TRIALS)}  # fmt: skip

    # 2. まとめた日の損益(1取引の建玉を固定)
    allx, _ = daily(t, days)
    conf, _ = daily(t[~t["sym"].isin(DISC)], days)
    disc, _ = daily(t[t["sym"].isin(DISC)], days)
    res["portfolio"] = {"all11": describe_daily(allx), "disc4": describe_daily(disc),
                        "conf7": describe_daily(conf),
                        "conf7_alpha_over_disc4": audit.alpha_over_factor(conf, disc)}  # fmt: skip

    # 3. 円(全取引、1取引4,167円)で、平均を縮めた時の1年の分布
    yen = allx * 1e-4 * 4167
    idx = io.stationary_bootstrap_indices(len(yen), 10.0, 5000, np.random.default_rng(0))[:, :365]
    res["yen_year"] = {}
    for h in (0.0, 0.5, 1.0):
        z = yen - h * yen.mean()
        year = z[idx].sum(1)
        res["yen_year"][f"縮め{int(h * 100)}%"] = {
            "mean": float(year.mean()), "q05": float(np.quantile(year, 0.05)),
            "p_loss": float((year < 0).mean())}  # fmt: skip

    # 4. 前向き判定の動作特性(発見の4銘柄 = 前向きで実際に使う銘柄)
    res["forward_gate"] = {}
    for rule in RULES:
        g = t[(t["rule"] == rule) & t["sym"].isin(DISC)].sort_values("ts")
        res["forward_gate"][rule] = {
            sc: {str(h): audit.simulate_gate(gate_blocks(g, rule, sc), h, args.paths)
                 for h in (90, 365)}
            for sc in ("no_edge", "no_regime", "history")}  # fmt: skip
        print(rule, "前向き判定の模擬が終了", flush=True)

    # 4b. 先行遅行の前向きの門(30日で停止、60日でt>=1.5)を毎日見る時の動作特性(帰無は正規の独立な日)
    null = np.random.default_rng(1).standard_normal(5000)
    null -= null.mean()
    res["xlag_daily_gate_null"] = {
        str(h): audit.simulate_daily_gate(null, h, stop_days=30, pass_days=60, min_t=1.5)
        for h in (60, 90, 180, 365)
    }

    # 5. シャープ差の検定の大きさ(名目5%)
    two = [daily(t[t["rule"] == r], days)[0] for r in ("disc_spike60", "disc_bounce60")]
    res["sharpe_diff_size"] = {str(n): sharpe_diff_size(*two, n) for n in (90, 365, 1500)}

    # 6. 目標の算術
    s80, s60 = audit.sharpe_from_win_rate(0.8), audit.sharpe_from_win_rate(0.6)
    res["goal"] = {
        "daily_sharpe_80": s80, "annual_sharpe_80": s80 * math.sqrt(365),
        "streams_needed_from_60pct": {str(r): audit.streams_needed(s60, s80, r)
                                      for r in (0.0, 0.03, 0.06, 0.09, 0.12)},
        "win_rate_ceiling": {str(r): float(__import__("scipy").stats.norm.cdf(s60 / math.sqrt(r)))
                             for r in (0.12, 0.2, 0.33)},
        "annual_sharpe_for_11x": {str(f): audit.required_sharpe_for_multiple(11.0, f)
                                  for f in (1.0, 0.5, 0.25)},
    }  # fmt: skip

    # 7. 費用を銘柄ごとのスプレッドと手数料に置き換えた時
    res["canonical_cost"] = canonical_cost(t, days)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(res, ensure_ascii=False, indent=1, default=float)
    args.out.write_text(text.replace("Infinity", '"inf"').replace("NaN", "null"), encoding="utf-8")
    print(text.replace(" ", ""))


if __name__ == "__main__":
    main()
