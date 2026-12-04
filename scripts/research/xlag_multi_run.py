# {
#   "責務": {"xlag_multi_run": "10銘柄の先行遅行の追随を、事前に固定した条件で測り、銘柄ごとと口座の成績を出す"},
#   "補足": [
#     "条件は config/xlag_multi_symbol.toml。合図と建て方は flow_xlag_run と xlag.run_ms を使います",
#     "手数料は銘柄ごとの往復(bp)。遅れはミリ秒。発注はしません",
#     "結果は数値だけを results/flows/xlag_multi_symbol.json に書きます(取引の一覧は書きません)"
#   ]
# }
import argparse
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.analysis import inference_overfit as io
from fx_trader.flows import capital, xlag

_spec = importlib.util.spec_from_file_location("hist", Path(__file__).with_name("flow_xlag_run.py"))
_hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hist)

DAY_S = _hist.DAY_S
DAY_SHIFT_S = _hist.DAY_SHIFT_S
WARM_S = _hist.WARM_S
TAIL_S = _hist.TAIL_S
WINDOWS = (90, 180, 365)
YEAR_DAYS = 365


# {
#   "責務": {"_symbol_cells": "1銘柄の全条件の取引を、月ごとに測って期間内の入りだけ集める"},
#   "処理": [
#     "月ごとに、先行側と追随側の格子を作る",
#     "窓・保有・遅れの組ごとに、ミリ秒の遅れの取引を作る(閾値は固定の24bp)",
#     "入りがその月の中の取引だけを残す"
#   ],
#   "引数": {
#     "setup": "設定", "item": "銘柄の設定", "data": "データの場所", "months": "月の区切り",
#     "usd": "米ドル円の(時刻ミリ秒, 終値)"
#   },
#   "戻り値": {"found": "(窓, 保有, 遅れ)ごとの(入りの秒, 費用前の損益bp, 価格)"}
# }
def _symbol_cells(setup: dict, item: dict, data: Path, months: list, usd: tuple) -> dict:
    grid = setup["grid"]
    cells: dict = {}
    for low, high in months:
        start, count = low - WARM_S, high - low + WARM_S + TAIL_S
        lead, read = _hist._lead(data / "bn" / item["lead"], start, count)
        trades = _hist._trades(data / "gmo" / item["follow"], start, count)
        if trades is None or read == 0:
            continue
        follow = xlag.book(*trades, start, count)
        lead_yen = lead * xlag.usdjpy_by_second(usd[0], usd[1], start, count)
        for look in grid["lookback_s"]:
            for hold in grid["hold_s"]:
                for delay in grid["delay_ms"]:
                    entry, pnl = xlag.run_ms(
                        lead_yen,
                        follow,
                        trades,
                        start,
                        look,
                        grid["threshold_bp"][0],
                        hold,
                        delay,
                        grid["max_wait_s"],
                    )
                    when = entry + start
                    keep = (when >= low) & (when < high)
                    cells.setdefault((look, hold, delay), []).append(
                        (when[keep], pnl[keep], follow.mid[entry[keep]])
                    )
    return {k: tuple(np.concatenate([p[i] for p in v]) for i in range(3)) for k, v in cells.items()}


# {
#   "責務": {"_account": "複数銘柄の取引を、時刻順に1件ずつ建てる口座の日ごとの損益を返す"},
#   "処理": [
#     "銘柄ごとの費用(往復の手数料と滑り)を引く",
#     "最小の注文数量に届かない価格の取引は建てない",
#     "建玉のある間に始まる取引は除く(保有と最大待ちの後まで)"
#   ],
#   "引数": {
#     "parts": "銘柄ごとの取引の辞書の列", "days": "日の番号", "hold": "保有の秒", "wait": "最大待ちの秒",
#     "capital_jpy": "元手(円)", "multiple": "建玉÷元手", "slip": "往復の滑り(bp)"
#   },
#   "戻り値": {"found": "(日ごとの損益bp, 建てた数, 小さすぎて除いた数, 建てた時刻の秒)"}
# }
def _account(
    parts: list,
    days: np.ndarray,
    hold: int,
    wait: int,
    capital_jpy: float,
    multiple: float,
    slip: float,
):
    when = np.concatenate([p["when"] for p in parts])
    net = np.concatenate([p["pnl"] - p["fee"] - slip for p in parts])
    price = np.concatenate([p["price"] for p in parts])
    units = np.concatenate([np.full(p["when"].size, p["min_units"]) for p in parts])
    able = capital_jpy * multiple / price >= units
    when, net = when[able], net[able]
    held = xlag.one_at_a_time(when, when + hold + wait + 2)
    daily = _hist._daily(when[held], net[held], days)
    return daily, int(held.sum()), int((~able).sum()), when[held]


# {
#   "責務": {"_window": "日ごとの損益から、窓ごとの円の成績と再投資の年換算を出す"},
#   "処理": [
#     "窓の日を切り出し、円の成績(合計、最悪の日、最大の下落)を出す",
#     "再投資の複利で窓の倍率を出し、365日に換算する",
#     "上位10日が合計の何割かを出す"
#   ],
#   "引数": {
#     "days": "日の番号", "daily": "日ごとの損益(bp)", "held_day": "建てた日の番号",
#     "capital_jpy": "元手(円)", "multiple": "建玉÷元手", "n": "窓の日数"
#   },
#   "戻り値": {"found": "窓の成績の辞書"},
#   "補足": ["窓がデータの日数より長い時は、全期間と同じ値になります"]
# }
def _window(days, daily, held_day, capital_jpy: float, multiple: float, n: int) -> dict:
    lo = max(days.size - n, 0)
    dd, d = days[lo:], daily[lo:]
    summary = capital.yen_summary(dd, d, capital_jpy, multiple)
    yen = d * capital_jpy * multiple * 1e-4
    equity = float(np.prod(np.maximum(1.0 + d * multiple * 1e-4, 0.0)))
    annual = equity ** (YEAR_DAYS / dd.size) if equity > 0 else 0.0
    total = float(yen.sum())
    top10 = float(np.sort(yen)[-10:].sum()) / total if total > 0 else None
    inside = (held_day >= dd[0]) & (held_day <= dd[-1])
    return {
        "days": int(dd.size),
        "yen_total": summary["total_jpy"],
        "worst_day_yen": summary["worst_day_jpy"],
        "max_drawdown_yen": summary["max_drawdown_jpy"],
        "top10_share": top10,
        "trades": int(inside.sum()),
        "trades_per_day": float(inside.sum() / dd.size),
        "compounded_multiple": equity,
        "annualized_multiple": annual,
        "reaches_10x_per_year": bool(annual >= 10.0),
    }


# {
#   "責務": {"_windows": "直近90・180・365日と全期間の成績を出す(データは334日なので365日は全期間と同じ)"},
#   "引数": {
#     "days": "日の番号", "daily": "日ごとの損益(bp)", "held_day": "建てた日の番号",
#     "capital_jpy": "元手(円)", "multiple": "建玉÷元手"
#   },
#   "戻り値": {"found": "窓ごとの成績の辞書"}
# }
def _windows(days, daily, held_day, capital_jpy: float, multiple: float) -> dict:
    out = {str(n): _window(days, daily, held_day, capital_jpy, multiple, n) for n in WINDOWS}
    out["full"] = _window(days, daily, held_day, capital_jpy, multiple, days.size)
    return out


# {
#   "責務": {"_trial_stats": "試した形の日ごとの系列から、DSRとPBOを出す"},
#   "処理": ["列ごとに日のシャープを出し、最良の列のDSRを出す", "CSCVでPBOを出す"],
#   "引数": {"matrix": "日 x 試行", "n_trials": "試した数"},
#   "戻り値": {"found": "最良の列、そのシャープ、DSR、PBO"}
# }
def _trial_stats(matrix: np.ndarray, n_trials: int) -> dict:
    mean, std = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
    safe = np.where(std > 0, std, 1.0)
    sr = np.where(std > 0, mean / safe, 0.0)
    best = int(sr.argmax())
    var_sr = float(np.var(sr, ddof=1))
    sk, ku = io.moments(matrix[:, best])
    return {
        "trials": int(n_trials),
        "columns": int(matrix.shape[1]),
        "best_index": best,
        "best_sharpe_daily": float(sr[best]),
        "DSR": io.dsr(float(sr[best]), n_trials, var_sr, matrix.shape[0], sk, ku),
        "PBO": io.cscv_pbo(matrix, 16)["pbo"],
    }


# {
#   "責務": {"_cfg_key": "条件の組を、結果の辞書の鍵にする"},
#   "引数": {
#     "look": "偏差の窓(秒)", "hold": "保有(秒)", "delay": "遅れ(ミリ秒)",
#     "slip": "滑り(bp)", "mult": "倍率"
#   },
#   "戻り値": {"found": "鍵の文字列"}
# }
def _cfg_key(look: int, hold: int, delay: int, slip: float, mult: float) -> str:
    return f"look{look}_hold{hold}_delay{delay}_slip{slip:g}_lev{mult:g}"


# {
#   "責務": {"_per_day_count": "建てた数を、期間の日ごとに数える(期間の外は除く)"},
#   "引数": {"held_day": "建てた日の番号", "days": "日の番号"},
#   "戻り値": {"found": "日ごとの建てた数"}
# }
def _per_day_count(held_day: np.ndarray, days: np.ndarray) -> list:
    inside = (held_day >= days[0]) & (held_day <= days[-1])
    counts = np.bincount(held_day[inside] - days[0], minlength=days.size)
    return counts[: days.size].astype(int).tolist()


# {
#   "責務": {"main": "10銘柄と3銘柄の測定を行い、結果のJSONを書く"},
#   "処理": [
#     "銘柄ごとに全条件の取引を作る(月ごと)",
#     "銘柄ごとの1取引の平均と、単独の口座の成績を出す",
#     "3銘柄・10銘柄・残した銘柄の口座を出し、試した数(銘柄 x 条件)でDSRとPBOを出す"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="10銘柄の先行遅行の追試を測ります")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/xlag_multi_symbol.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_multi_symbol.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    first = dt.date.fromisoformat(setup["start"])
    last = dt.date.fromisoformat(setup["end"])
    grid, cost, main_cfg = setup["grid"], setup["cost"], setup["main"]
    capital_jpy = setup["account"]["capital_jpy"]
    wait = grid["max_wait_s"]
    months = _hist._months(first, last)
    days = np.arange(
        (_hist._epoch(first) + DAY_SHIFT_S) // DAY_S, (_hist._epoch(last) + DAY_S) // DAY_S
    )
    usd_t, usd_c = _hist._usdjpy(
        args.db, setup["usdjpy_source"], months[0][0], months[-1][1] + TAIL_S
    )
    usd = (usd_t, usd_c)

    items = {s["name"]: s for s in setup["symbols"]}
    cells: dict = {}
    for name, item in items.items():
        cells[name] = _symbol_cells(setup, item, args.data, months, usd)
        print(f"done {name}", flush=True)

    main_delay, main_slip = main_cfg["delay_ms"], main_cfg["slippage_bp"]
    main_mult = main_cfg["leverage"]
    slips = cost["slippage_bp"]
    mults = setup["leverage"]["multiple"]
    configs = [
        (look, hold, delay, slip, mult)
        for look in grid["lookback_s"]
        for hold in grid["hold_s"]
        for delay in grid["delay_ms"]
        for slip in slips
        for mult in mults
    ]

    def part(name: str, key: tuple) -> dict:
        when, pnl, price = cells[name][key]
        return {
            "when": when,
            "pnl": pnl,
            "price": price,
            "fee": items[name]["fee_bp_round"],
            "min_units": items[name]["min_units"],
        }

    result: dict = {
        "registered": setup["registered"],
        "days": int(days.size),
        "trials": len(configs) * len(items),
        "main": {"delay_ms": main_delay, "slippage_bp": main_slip, "leverage": main_mult},
        "symbols": {},
        "basket": {},
        "daily_main": {},
    }

    # 銘柄ごとの1取引の平均(窓と保有の4組を合わせた、主の遅れと滑り)と、単独の口座の成績
    daily_store: dict[tuple, np.ndarray] = {}
    for name, item in items.items():
        fee = item["fee_bp_round"]
        pooled, cell_rows = [], {}
        for look in grid["lookback_s"]:
            for hold in grid["hold_s"]:
                key = (look, hold, main_delay)
                gross = cells[name][key][1]
                pooled.append(gross - fee - main_slip)
                cell_rows[f"look{look}_hold{hold}"] = {
                    "trades": int(gross.size),
                    **{
                        f"mean_bp_slip{s:g}": float((gross - fee - s).mean())
                        if gross.size
                        else None
                        for s in slips
                    },
                }
        pool = np.concatenate(pooled)
        mean_main = float(pool.mean()) if pool.size else 0.0
        row = {
            "group": item["group"],
            "fee_bp_round": fee,
            "pooled_main": {"trades": int(pool.size), "mean_bp": mean_main},
            "kept": bool(mean_main > 0),
            "cells": cell_rows,
            "configs": {},
        }
        for look, hold, delay, slip, mult in configs:
            key = (look, hold, delay)
            daily, n, skipped, held_when = _account(
                [part(name, key)], days, hold, wait, capital_jpy, mult, slip
            )
            row["configs"][_cfg_key(look, hold, delay, slip, mult)] = {
                "trades": n,
                "skipped_small": skipped,
                "mean_bp_per_trade": float(np.mean(part(name, key)["pnl"] - fee - slip)),
                "windows": _windows(
                    days, daily, (held_when + DAY_SHIFT_S) // DAY_S, capital_jpy, mult
                ),
            }
            daily_store[(name, look, hold, delay, slip, mult)] = daily
        result["symbols"][name] = row
        print(f"symbol {name} mean_bp={mean_main:+.2f} kept={row['kept']}", flush=True)

    kept = [n for n, row in result["symbols"].items() if row["kept"]]
    groups = {
        "all10": list(items),
        "original3": [n for n in items if items[n]["group"] == "original3"],
        "kept": kept,
    }

    # 銘柄をまとめた口座(時刻順に1件ずつ建てる)。残す銘柄が無ければ空
    basket_daily: dict[str, dict[tuple, np.ndarray]] = {}
    for gname, members in groups.items():
        rows: dict = {}
        if not members:
            result["basket"][gname] = rows
            continue
        basket_daily[gname] = {}
        for look, hold, delay, slip, mult in configs:
            key = (look, hold, delay)
            parts = [part(n, key) for n in members]
            daily, n, skipped, held_when = _account(
                parts, days, hold, wait, capital_jpy, mult, slip
            )
            held_day = (held_when + DAY_SHIFT_S) // DAY_S
            rows[_cfg_key(look, hold, delay, slip, mult)] = {
                "trades": n,
                "skipped_small": skipped,
                "trades_per_day_full": float(n / days.size),
                "t_hac": io.hac_tstat(daily)["t"],
                "mean_bp_per_day": float(daily.mean()),
                "windows": _windows(days, daily, held_day, capital_jpy, mult),
            }
            basket_daily[gname][(look, hold, delay, slip, mult)] = daily
            if (delay, slip, mult) == (main_delay, main_slip, main_mult):
                yen = daily * capital_jpy * mult * 1e-4
                result["daily_main"].setdefault(gname, {})[f"look{look}_hold{hold}"] = {
                    "yen_per_day": [round(float(v), 2) for v in yen],
                    "trades_per_day": _per_day_count(held_day, days),
                }
        result["basket"][gname] = rows

    # 試した数: 銘柄 x 条件(窓・保有・遅れ・滑り・倍率)。DSRとPBOは日ごとの損益(bp)の列で出す
    trials = result["trials"]
    result["multiplicity"] = {}
    sym_matrix = np.stack([daily_store[(n, *c)] for n in items for c in configs], axis=1)
    result["multiplicity"]["per_symbol"] = _trial_stats(sym_matrix, trials)
    basket_matrix = np.stack(list(basket_daily["all10"].values()), axis=1)
    result["multiplicity"]["basket_all10"] = _trial_stats(basket_matrix, trials)

    # 判定: 費用の後で正の銘柄だけ残し、10銘柄の口座が年10倍に届く窓があるか
    hits = []
    for gname, rows in result["basket"].items():
        for k, row in rows.items():
            for w, v in row["windows"].items():
                if v["reaches_10x_per_year"]:
                    hits.append({"group": gname, "config": k, "window": w})
    result["judgement"] = {
        "kept_symbols": kept,
        "dropped_symbols": [n for n in items if n not in kept],
        "reaches_10x_year_any_window": hits,
        "rule": "1取引の平均bp(主: 遅れ500ms、滑り1bp、4組の合計)が費用の後で正の銘柄だけ残す。"
        "年換算は再投資の複利の倍率を365日へ換算したもの",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    print("trials", trials, "kept", kept, flush=True)


if __name__ == "__main__":
    main()
