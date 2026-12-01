# {
#   "責務": {"flow_xlag_latency_run": "取引所間の形を、ミリ秒の遅れ、帰無、過学習の面から測る"},
#   "補足": ["条件は config/flow_xlag_latency.toml と、その base の条件です。発注はしません"]
# }
import argparse
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy import stats

from fx_trader.analysis.inference_overfit import (
    cscv_pbo,
    dsr,
    hac_tstat,
    min_track_record_length,
)
from fx_trader.flows import capital, xlag

_spec = importlib.util.spec_from_file_location("hist", Path(__file__).with_name("flow_xlag_run.py"))
_hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hist)

DAY_S = _hist.DAY_S


# {
#   "責務": {"_collect": "全部の条件、遅れ、ずらしの取引を、銘柄と月ごとに作る"},
#   "処理": [
#     "追随側の約定と秒の格子を作る",
#     "ずらしの日数ごとに先行側を円にして、条件ごとの合図を1回作る",
#     "合図を遅れごとに建て、入りがその月の取引だけを残す"
#   ],
#   "引数": {"data": "追試の記録", "db": "価格の保存先", "base": "基の条件", "extra": "追加の条件"},
#   "戻り値": {"found": "(銘柄, 平均, 閾値, 保有, 遅れ, ずらし)から(入りの秒, 損益, 価格)"}
# }
def _collect(data: Path, db: Path, base: dict, extra: dict) -> dict:
    first, last = (dt.date.fromisoformat(base[k]) for k in ("start", "end"))
    months = _hist._months(first, last)
    farthest = max(extra["null"]["shift_days"], default=0) * DAY_S
    usd_t, usd_c = _hist._usdjpy(
        db, base["usdjpy_source"], months[0][0] - farthest, months[-1][1] + _hist.TAIL_S
    )
    grid, wait = base["grid"], base["grid"]["max_wait_s"]
    plan = {0: extra["latency_ms"]}
    plan.update({d: extra["null"]["latency_ms"] for d in extra["null"]["shift_days"]})
    found: dict = {}
    for item in base["symbols"]:
        name = item["name"]
        for low, high in months:
            start = low - _hist.WARM_S
            count = high - low + _hist.WARM_S + _hist.TAIL_S
            trades = _hist._trades(data / "gmo" / item["follow"], start, count)
            if trades is None:
                continue
            book = xlag.book(*trades, start, count)
            sides = xlag.by_side(trades, start, count)
            for shift, latencies in plan.items():
                # ずらしは、先行側と換算を指定の日数だけ前の値にします
                origin = start - shift * DAY_S
                lead, read = _hist._lead(data / "bn" / item["lead"], origin, count)
                if read == 0:
                    continue
                lead = lead * xlag.usdjpy_by_second(usd_t, usd_c, origin, count)
                for look in grid["lookback_s"]:
                    for th in grid["threshold_bp"]:
                        index, way = xlag.signals(lead, book.mid, look, th)
                        for hold in grid["hold_s"]:
                            for latency in latencies:
                                entry, pnl = xlag.fills_ms(
                                    index, way, sides, start, count, hold, latency, wait
                                )
                                when = entry + start
                                keep = (when >= low) & (when < high)
                                key = (name, look, th, hold, latency, shift)
                                found.setdefault(key, []).append(
                                    (when[keep], pnl[keep], book.mid[entry[keep]])
                                )
            month = dt.date(1970, 1, 1) + dt.timedelta(days=low // DAY_S)
            print(f"done {name} {month}", flush=True)
    return {k: tuple(np.concatenate([p[i] for p in v]) for i in range(3)) for k, v in found.items()}


# {
#   "責務": {"_summary": "日ごとの列の合計とt値と、勝ちと負けの日を返す"},
#   "引数": {"daily": "日ごとの値(bp)"},
#   "戻り値": {"found": "辞書"}
# }
def _summary(daily: np.ndarray) -> dict:
    ordered = np.sort(daily)
    return {
        "total_bp": float(daily.sum()),
        "t_hac": hac_tstat(daily)["t"],
        "positive_days": int((daily > 0).sum()),
        "negative_days": int((daily < 0).sum()),
        "without_best10_bp": float(ordered[:-10].sum()),
    }


# {
#   "責務": {"_account": "元手の口座の条件の取引を1つずつ建てた、日ごとの値(bp)を作る"},
#   "引数": {
#     "merged": "取引", "base": "基の条件", "latency": "遅れ", "slip": "滑り", "days": "日の番号"
#   },
#   "戻り値": ["日ごとの値", "建てた件数"]
# }
def _account(merged: dict, base: dict, latency: int, slip: float, days: np.ndarray):
    rule = base["account"]
    cell = (rule["lookback_s"], rule["threshold_bp"], rule["hold_s"], latency, 0)
    keys = [k for k in merged if k[1:] == cell]
    units = {s["name"]: s["min_units"] for s in base["symbols"]}
    when = np.concatenate([merged[k][0] for k in keys])
    pnl = np.concatenate([merged[k][1] for k in keys])
    able = np.concatenate([rule["notional_jpy"] / merged[k][2] >= units[k[0]] for k in keys])
    when, pnl = when[able], pnl[able]
    held = xlag.one_at_a_time(when, when + rule["hold_s"] + base["grid"]["max_wait_s"])
    fee = base["cost"]["fee_bp_round"]
    return _hist._daily(when[held], pnl[held] - fee - slip, days), int(held.sum())


# {
#   "責務": {"main": "追加の測定を実行し、束、推定の分布、口座、帰無、過学習を書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="取引所間の形の遅れと過学習を測ります")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_xlag_latency.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_latency.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    extra = tomllib.loads(args.config.read_text(encoding="utf-8"))
    base = tomllib.loads(Path(extra["base"]).read_text(encoding="utf-8"))
    merged = _collect(args.data, args.db, base, extra)
    first, last = (dt.date.fromisoformat(base[k]) for k in ("start", "end"))
    days = np.arange(
        (_hist._epoch(first) + _hist.DAY_SHIFT_S) // DAY_S, (_hist._epoch(last) + DAY_S) // DAY_S
    )
    fee = base["cost"]["fee_bp_round"]
    rule = base["account"]
    multiple = rule["notional_jpy"] / rule["capital_jpy"]
    mixture = {int(k): v for k, v in extra["mixture"].items()}

    # (遅れ, ずらし)の36本を、条件の順にそろえた日ごとの表にする
    def table(latency: int, shift: int, slip: float) -> np.ndarray:
        keys = sorted(k for k in merged if k[4] == latency and k[5] == shift)
        return np.stack(
            [_hist._daily(merged[k][0], merged[k][1] - fee - slip, days) for k in keys], axis=1
        )

    # 日ごとの値(bp)を、元手の円の成績にする
    def yen(daily: np.ndarray) -> dict:
        return capital.yen_summary(days, daily, rule["capital_jpy"], multiple)

    result: dict = {"registered": extra["registered"], "days": int(days.size)}
    result.update({"basket": {}, "account": {}, "mixture": {}, "null": {}})
    for slip in extra["slippage_bp"]:
        for latency in extra["latency_ms"]:
            label = f"lat{latency}_slip{slip:g}"
            result["basket"][label] = _summary(table(latency, 0, slip).mean(axis=1))
            daily, held = _account(merged, base, latency, slip, days)
            result["account"][label] = {
                **yen(daily),
                "trades": held,
                "t_hac": hac_tstat(daily)["t"],
            }
        blend = sum(w * table(ms, 0, slip).mean(axis=1) for ms, w in mixture.items())
        account = sum(w * _account(merged, base, ms, slip, days)[0] for ms, w in mixture.items())
        result["mixture"][f"slip{slip:g}"] = {"basket": _summary(blend), "account": yen(account)}
    for shift in extra["null"]["shift_days"]:
        for latency in extra["null"]["latency_ms"]:
            found = table(latency, shift, 0.0).mean(axis=1)
            result["null"][f"shift{shift}_lat{latency}"] = _summary(found)
    over = extra["overfit"]
    cells = table(over["latency_ms"], 0, over["slip_bp"])
    spread = cells.std(axis=0, ddof=1)
    sharpe = np.divide(cells.mean(axis=0), spread, out=np.zeros_like(spread), where=spread > 0)
    best = int(np.argmax(sharpe))
    trials = cells.shape[1] * len(extra["latency_ms"]) + over["prior_trials"]
    basket = cells.mean(axis=1)
    basket_sharpe = float(basket.mean() / basket.std(ddof=1))
    pbo = cscv_pbo(cells, n_splits=over["splits"])
    result["overfit"] = {
        # 組合せごとの値の列は大きいので、要約だけを残します
        "pbo": {k: v for k, v in pbo.items() if not isinstance(v, np.ndarray)},
        "best_sharpe_daily": float(sharpe[best]),
        "best_dsr": dsr(
            float(sharpe[best]),
            trials,
            float(sharpe.var(ddof=1)),
            int(days.size),
            float(stats.skew(cells[:, best])),
            float(stats.kurtosis(cells[:, best], fisher=False)),
        ),
        "trials": trials,
        "basket_sharpe_daily": basket_sharpe,
        "basket_min_days": min_track_record_length(
            basket_sharpe,
            0.0,
            float(stats.skew(basket)),
            float(stats.kurtosis(basket, fisher=False)),
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for section in ("basket", "account", "mixture", "null", "overfit"):
        for key, row in result[section].items():
            print(section, key, json.dumps(row, ensure_ascii=False)[:230], flush=True)


if __name__ == "__main__":
    main()
