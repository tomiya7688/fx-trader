# {
#   "責務": {"xrp_forward_power": "急落後の反発の前向き記録が、判定できる強さを持つかを測る"},
#   "補足": [
#     "損益の判定: R38の過去の取引表(同時に1本)を日の塊で引き直し、通る割合を数えます",
#     "費用の判定: 受け取った気配と1分足から、合図に関係なく全部の時刻の実行の費用を測ります",
#     "気配の期間の損益は集計しません。向きは両方を同じ重みで数え、費用だけを見ます"
#   ]
# }
import argparse
import json
import sqlite3
import sys
import tomllib
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import xrp_forward_run as run

from fx_trader.predict import capitulation_forward as cf

DAY_MS = cf.DAY_MS
MIN_MS = 60_000
FIRST_TEST = "2022-01-01"
LAST_TEST = "2026-09-06"
HORIZONS = (182, 365, 730, 1825)


# {
#   "責務": {"history": "R38の取引表から、同時に1本の取引を暦の日の列にする"},
#   "引数": {"path": "取引表", "rule": "固定した条件", "cost_bp": "往復の費用"},
#   "戻り値": ["日ごとの損益の和、日ごとの件数、取引の時刻、費用後の値"]
# }
def history(path: Path, rule: dict, cost_bp: float):
    table = np.genfromtxt(path, delimiter=",", names=True)
    ok = np.isfinite(table["next_leverage"])
    ts = table["ts_ms"][ok].astype(np.int64)
    gross = table["next_leverage"][ok]
    keep = cf.one_at_a_time(ts, rule["horizon_min"] * MIN_MS)
    ts, net = ts[keep], gross[keep] - cost_bp
    first, last = run._day_ms(FIRST_TEST) // DAY_MS, run._day_ms(LAST_TEST) // DAY_MS
    size = int(last - first + 1)
    at = (ts // DAY_MS - first).astype(int)
    day_sum, count = np.zeros(size), np.zeros(size, dtype=int)
    np.add.at(day_sum, at, net)
    np.add.at(count, at, 1)
    return day_sum, count, ts, net


# {
#   "責務": {"power_table": "稼ぎの3つの水準と期間ごとに、損益の判定が通る割合と円を出す"},
#   "引数": {"day_sum": "日ごとの和", "count": "日ごとの件数", "net": "取引の値", "level_2026": "弱い年の水準", "yen": "1bpの円"},
#   "戻り値": ["水準と期間ごとの対応"]
# }
def power_table(day_sum, count, net, level_2026, yen):
    mean = float(net.mean())
    found = {}
    for name, target in (("全期間の水準", mean), ("2026年の水準", level_2026), ("稼ぎなし", 0.0)):
        rows = {}
        for horizon in HORIZONS:
            one = cf.pnl_power(
                day_sum, count, horizon=horizon, shift_bp=target - mean, draws=4000, seed=0
            )
            one["total_yen_q"] = [v * yen for v in one.pop("total_bp_q")]
            rows[str(horizon)] = one
        found[name] = {"mean_net_bp": target, "by_days": rows}
    return found


# {
#   "責務": {"quote_costs": "受け取った気配の期間の全部の時刻で、実行の費用を測る"},
#   "処理": [
#     "step分の格子の時刻ごとに、両方の向きの費用(1分足の次の始値の損益 - 気配の損益)を求める",
#     "直前の持つ長さの値動きの大きさで分け、平均と1件のばらつきを出す"
#   ],
#   "引数": {"db": "価格の保存先", "quotes": "気配の保存先", "rule": "固定した条件", "latency_ms": "遅れ"},
#   "戻り値": ["時刻の数と、全体と大きく動いた直後の費用の対応"]
# }
def quote_costs(db: Path, quotes: Path, rule: dict, latency_ms: int, step_min: int):
    hold = rule["horizon_min"] * MIN_MS
    uri = f"file:{quotes.resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as link:
        low, high = link.execute(
            "SELECT min(recv_ms), max(recv_ms) FROM tops WHERE symbol=?", (rule["quote_symbol"],)
        ).fetchone()
    step = step_min * MIN_MS
    with closing(sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        bars = run.ready_ms(link, rule["source"], (rule["quote_symbol"],))
    # 1分足がまだ届いていない時刻は、測れないので数えない
    high = min(high, bars)
    times = np.arange((low // step + 1) * step, high - hold - 10 * MIN_MS, step, dtype=np.int64)
    cost, move, spread, kept = [], [], [], []
    skipped = Counter()
    with closing(sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        for ts in times:
            rows = [
                run.trade_row(link, quotes, rule, int(ts), side, 0.0, latency_ms)
                for side in (1, -1)
            ]
            before = run._open_after(
                link, rule["source"], rule["quote_symbol"], int(ts) - hold, 5 * MIN_MS
            )
            now = run._open_after(link, rule["source"], rule["quote_symbol"], int(ts), 5 * MIN_MS)
            if rows[0]["status"] != "約定":
                skipped[rows[0]["status"]] += 1
                continue
            if before is None or now is None:
                skipped["直前の足なし"] += 1
                continue
            cost.append([r["cost_bp"] for r in rows])
            spread.append((rows[0]["entry_spread_bp"] + rows[0]["exit_spread_bp"]) / 2)
            move.append(abs(np.log(now / before)) * 1e4)
            kept.append(ts)
    cost, move, spread = np.array(cost), np.array(move), np.array(spread)
    day = np.array(kept) // DAY_MS

    def part(mask):
        both = cost[mask]
        return {
            "times": int(mask.sum()),
            "mean_cost_bp": float(both.mean()),
            "sd_one_side_bp": float(both.ravel().std(ddof=1)),
            "q90_cost_bp": float(np.percentile(both, 90)),
            "mean_spread_bp": float(spread[mask].mean()),
            "median_move_bp": float(np.median(move[mask])),
        }

    edges = np.percentile(move, [50, 90, 96])
    return {
        "first_ms": int(kept[0]),
        "last_ms": int(kept[-1]),
        "days": int(len(np.unique(day))),
        "requested": int(len(times)),
        "skipped": dict(skipped),
        "all": part(np.ones(len(move), dtype=bool)),
        "calm_half": part(move <= edges[0]),
        "top10_move": part(move > edges[1]),
        "top4_move": part(move > edges[2]),
    }


# {
#   "責務": {"cost_power": "費用の判定が通る割合と不合格になる割合を、仮の真の値ごとに求める"},
#   "処理": ["40件の平均を正規分布とし、片側の限界が固定した値を越える割合を数える"],
#   "引数": {"rule": "固定した条件", "sd": "1件のばらつき(bp)", "truths": "仮の真の平均"},
#   "戻り値": ["真の値ごとの割合"],
#   "補足": ["日の塊の相関は入れていないので、上の側の見積もりです"]
# }
def cost_power(rule: dict, sd: float, truths=(6.8, 10.0, 12.7, 20.0, 28.1, 40.0)):
    rng = np.random.default_rng(0)
    gate = rule["rule"]
    n, z = gate["min_trades"], gate["z"]
    found = {}
    for truth in truths:
        mean = rng.normal(truth, sd / np.sqrt(n), 100_000)
        error = z * sd / np.sqrt(n)
        found[str(truth)] = {
            "pass": float((mean + error <= gate["pass_upper_bp"]).mean()),
            "fail": float((mean - error > gate["fail_lower_bp"]).mean()),
        }
    return {"sd_bp": sd, "trades": n, "by_true_cost": found}


# {
#   "責務": {"main": "測ってJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="急落後の反発の前向き記録の力を測ります")
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--quotes", type=Path, default=Path("data/leadlag.sqlite3"))
    parser.add_argument("--config", type=Path, default=Path("config/xrp_forward.toml"))
    parser.add_argument(
        "--trades", type=Path, default=Path("results/analysis/r38_trades_share0.05.csv")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rule = tomllib.loads(args.config.read_text(encoding="utf-8"))
    yen = rule["notional_jpy"] / 1e4
    day_sum, count, ts, net = history(args.trades, rule, 6.8)
    year = ts.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    late = ts >= run._day_ms(rule["train_end"])
    result = {
        "history": {
            "trades": int(len(net)),
            "days": int(len(count)),
            "trades_per_year": float(count.sum() / len(count) * 365),
            "mean_net_bp": float(net.mean()),
            "sd_net_bp": float(net.std(ddof=1)),
            "yen_per_year": float(net.sum() * yen / len(count) * 365),
            "mean_net_2026_bp": float(net[year == 2026].mean()),
            "trades_on_or_after_train_end": int(late.sum()),
            "mean_net_before_train_end_bp": float(net[~late].mean()),
        },
    }
    result["pnl_judge"] = power_table(day_sum, count, net, float(net[year == 2026].mean()), yen)
    costs = {
        str(latency): quote_costs(args.db, args.quotes, rule, latency, 5)
        for latency in (rule["latency_ms"], *rule["sensitivity_latency_ms"])
    }
    result["quote_costs"] = costs
    main_costs = costs[str(rule["latency_ms"])]
    result["cost_judge"] = {
        name: cost_power(rule, main_costs[name]["sd_one_side_bp"]) for name in ("all", "top4_move")
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["history"], ensure_ascii=False))


if __name__ == "__main__":
    main()
