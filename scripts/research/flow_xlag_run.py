# {
#   "責務": {"flow_xlag_run": "固定した条件で、取引所間の価格差を追う形を測る"},
#   "補足": ["条件は config/flow_xlag.toml です。取得は scripts/collect/xlag_ticks.py です。発注はしません"]
# }
import argparse
import datetime as dt
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.flows import capital, xlag

DAY_S = 86_400
# 日の区切りは日本時間7:00(UTC22:00)
DAY_SHIFT_S = 2 * 3600
WARM_S = 3 * 3600
TAIL_S = 3600


# {
#   "責務": {"_epoch": "UTCの日の始まりの秒を返す"},
#   "引数": {"day": "日"},
#   "戻り値": {"seconds": "秒"}
# }
def _epoch(day: dt.date) -> int:
    return int(dt.datetime.combine(day, dt.time(), dt.UTC).timestamp())


# {
#   "責務": {"_months": "期間を月ごとに区切る"},
#   "引数": {"first": "最初の日", "last": "最後の日"},
#   "戻り値": {"found": "(開始秒, 終了秒)の列"}
# }
def _months(first: dt.date, last: dt.date) -> list[tuple[int, int]]:
    found, day = [], first
    while day <= last:
        following = (day.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        end = min(following, last + dt.timedelta(days=1))
        found.append((_epoch(day), _epoch(end)))
        day = following
    return found


# {
#   "責務": {"_days": "秒の範囲を覆うUTCの日の列を返す"},
#   "引数": {"low": "開始秒", "high": "終了秒"},
#   "戻り値": {"found": "日の列"}
# }
def _days(low: int, high: int) -> list[dt.date]:
    base = dt.date(1970, 1, 1)
    return [base + dt.timedelta(days=d) for d in range(low // DAY_S, high // DAY_S + 1)]


# {
#   "責務": {"_lead": "Binanceの日ごとの1秒の終値を、秒の格子にする"},
#   "引数": {"folder": "銘柄のフォルダ", "start": "最初の秒", "count": "秒数"},
#   "戻り値": ["終値の格子(無い秒はNaN)", "読めた日数"]
# }
def _lead(folder: Path, start: int, count: int) -> tuple[np.ndarray, int]:
    grid = np.full(count, np.nan)
    read = 0
    for day in _days(start, start + count - 1):
        path = folder / f"{day}.npz"
        if not path.exists():
            continue
        with np.load(path) as saved:
            at = int(saved["t0"]) - start
            close = saved["close"].astype(np.float64)
        low, high = max(at, 0), min(at + close.size, count)
        if high > low:
            grid[low:high] = close[low - at : high - at]
            read += 1
    return grid, read


# {
#   "責務": {"_follow": "GMOコインの約定を、期間でつないで秒の格子にする"},
#   "引数": {"folder": "銘柄のフォルダ", "start": "最初の秒", "count": "秒数"},
#   "戻り値": {"found": "Book。約定が無ければNone"}
# }
def _follow(folder: Path, start: int, count: int):
    trades = _trades(folder, start, count)
    return None if trades is None else xlag.book(*trades, start, count)


# {
#   "責務": {"_trades": "GMOコインの日ごとの約定を、期間でつないで時刻順に返す"},
#   "引数": {"folder": "銘柄のフォルダ", "start": "最初の秒", "count": "秒数"},
#   "戻り値": {"found": "(時刻ミリ秒, 価格, 向き)。ファイルが無ければNone"}
# }
def _trades(folder: Path, start: int, count: int):
    parts = []
    # GMOの日のファイルは日本時間6時始まりなので、前後の日も読みます
    for day in _days(start - DAY_S, start + count + DAY_S):
        path = folder / f"{day}.npz"
        if path.exists():
            with np.load(path) as saved:
                parts.append((saved["t_ms"], saved["price"], saved["side"]))
    if not parts:
        return None
    t_ms, price, side = (np.concatenate([p[k] for p in parts]) for k in range(3))
    order = np.argsort(t_ms, kind="stable")
    t_ms, price, side = t_ms[order], price[order], side[order]
    inside = (t_ms >= start * 1000) & (t_ms < (start + count) * 1000)
    return t_ms[inside], price[inside], side[inside]


# {
#   "責務": {"_usdjpy": "換算に使う米ドル円の1分足の中値の終値を読む"},
#   "引数": {"db": "価格の保存先", "source": "取得元", "low": "開始秒", "high": "終了秒"},
#   "戻り値": ["足の始まりの時刻(ミリ秒)", "中値"]
# }
def _usdjpy(db: Path, source: str, low: int, high: int) -> tuple[np.ndarray, np.ndarray]:
    sides = {}
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        for side in ("bid", "ask"):
            rows = link.execute(
                "SELECT start_ms, CAST(close AS REAL) FROM bars WHERE source=? AND symbol='USD_JPY' "
                "AND timeframe='1m' AND price_type=? AND start_ms>=? AND start_ms<? "
                "ORDER BY start_ms",
                (source, side, (low - 7 * DAY_S) * 1000, high * 1000),
            )
            sides[side] = np.fromiter(rows, dtype=[("t", np.int64), ("c", np.float64)])
    t, left, right = np.intersect1d(
        sides["bid"]["t"], sides["ask"]["t"], assume_unique=True, return_indices=True
    )
    return t, (sides["bid"]["c"][left] + sides["ask"]["c"][right]) / 2


# {
#   "責務": {"_daily": "取引の損益を、期間の全部の日の列に足す。取引の無い日は0"},
#   "引数": {"entry": "入りの秒", "value": "損益", "days": "日の番号の列"},
#   "戻り値": {"found": "日ごとの合計"}
# }
def _daily(entry: np.ndarray, value: np.ndarray, days: np.ndarray) -> np.ndarray:
    place = (entry + DAY_SHIFT_S) // DAY_S - days[0]
    inside = (place >= 0) & (place < days.size)
    return np.bincount(place[inside], weights=value[inside], minlength=days.size)


# {
#   "責務": {"_after_fixing": "結果を見た後の内訳。偏差16bpの条件の束と、上位の日への偏りを出す"},
#   "補足": ["合否には使いません。選んだ条件は、結果を見た後のものです"],
#   "引数": {
#     "merged": "条件ごとの(入り, 損益, 価格)", "days": "日の番号", "fee": "手数料",
#     "slips": "滑りの列", "delays": "遅れの列"
#   },
#   "戻り値": {"found": "束と偏りの辞書"}
# }
def _after_fixing(merged: dict, days: np.ndarray, fee: float, slips: list, delays: list) -> dict:
    found = {}
    for label, keep in (
        ("all", lambda k: True),
        ("th16", lambda k: k[2] == 16.0),
        ("th16_h900", lambda k: k[2] == 16.0 and k[3] == 900),
    ):
        for delay in delays:
            chosen = [(k, v) for k, v in merged.items() if k[4] == delay and keep(k)]
            for slip in slips:
                daily = np.stack([_daily(v[0], v[1] - fee - slip, days) for _, v in chosen]).mean(
                    axis=0
                )
                ordered = np.sort(daily)
                found[f"{label}_delay{delay}_slip{slip:g}"] = {
                    "cells": len(chosen),
                    "total_bp": float(daily.sum()),
                    "t_hac": hac_tstat(daily)["t"],
                    "top10_days_bp": float(ordered[-10:].sum()),
                    "bottom10_days_bp": float(ordered[:10].sum()),
                    "without_best10_bp": float(ordered[:-10].sum()),
                    "positive_days": int((daily > 0).sum()),
                    "negative_days": int((daily < 0).sum()),
                }
    return found


# {
#   "責務": {"main": "月ごとに全部の条件を測り、束、口座、内訳を書く"},
#   "処理": [
#     "銘柄と月ごとに、先行側と追随側の格子を作り、格子の全条件と遅れの取引を作る",
#     "入りがその月の取引だけを残す",
#     "遅れと滑りごとに、全部の条件の日ごとの平均の束と、HACのt値を出す",
#     "元手の口座は、固定した条件の取引を時刻順に1つずつ建てる"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="取引所間の追試を測ります")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_xlag.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    first = dt.date.fromisoformat(setup["start"])
    last = dt.date.fromisoformat(setup["end"])
    grid = setup["grid"]
    cells = [
        (look, th, hold)
        for look in grid["lookback_s"]
        for th in grid["threshold_bp"]
        for hold in grid["hold_s"]
    ]
    months = _months(first, last)
    usd_t, usd_c = _usdjpy(args.db, setup["usdjpy_source"], months[0][0], months[-1][1] + TAIL_S)
    trades: dict = {}
    coverage: dict = {}
    for item in setup["symbols"]:
        name = item["name"]
        info = coverage.setdefault(name, {"lead_days": 0, "spread_bp": [], "months": 0})
        for low, high in months:
            start, count = low - WARM_S, high - low + WARM_S + TAIL_S
            lead, read = _lead(args.data / "bn" / item["lead"], start, count)
            follow = _follow(args.data / "gmo" / item["follow"], start, count)
            if follow is None or read == 0:
                continue
            info["months"] += 1
            info["lead_days"] += int(np.isfinite(lead[WARM_S:-TAIL_S]).sum() // DAY_S)
            both = np.isfinite(follow.buy_first) & np.isfinite(follow.sell_first)
            if both.any():
                gap = (follow.buy_first[both] / follow.sell_first[both] - 1) * 1e4
                info["spread_bp"].append(float(np.median(gap)))
            lead_yen = lead * xlag.usdjpy_by_second(usd_t, usd_c, start, count)
            price = follow.mid
            for look, th, hold in cells:
                for delay in grid["delay_s"]:
                    entry, pnl = xlag.run(
                        lead_yen, follow, look, th, hold, delay, grid["max_wait_s"]
                    )
                    when = entry + start
                    keep = (when >= low) & (when < high)
                    store = trades.setdefault((name, look, th, hold, delay), [])
                    store.append((when[keep], pnl[keep], price[entry[keep]]))
            print(
                f"done {name} {dt.date(1970, 1, 1) + dt.timedelta(days=low // DAY_S)}", flush=True
            )
    merged = {
        k: tuple(np.concatenate([p[i] for p in v]) for i in range(3)) for k, v in trades.items()
    }
    days = np.arange((_epoch(first) + DAY_SHIFT_S) // DAY_S, (_epoch(last) + DAY_S) // DAY_S)
    fee = setup["cost"]["fee_bp_round"]
    slips = setup["cost"]["extra_slippage_bp"]
    result = {"registered": setup["registered"], "days": int(days.size), "coverage": coverage}
    result["cells"] = []
    for key, (when, pnl, _) in sorted(merged.items()):
        name, look, th, hold, delay = key
        row = {"symbol": name, "lookback": look, "threshold": th, "hold": hold, "delay": delay}
        row["trades"] = int(pnl.size)
        row["mean_bp"] = float((pnl - fee).mean()) if pnl.size else 0.0
        row["total_bp"] = float((pnl - fee).sum())
        result["cells"].append(row)
    result["basket"] = {}
    for delay in grid["delay_s"]:
        for slip in slips:
            chosen = [(k, v) for k, v in merged.items() if k[4] == delay]
            table = np.stack([_daily(v[0], v[1] - fee - slip, days) for _, v in chosen])
            daily = table.mean(axis=0)
            month = np.array(
                [(dt.date(1970, 1, 1) + dt.timedelta(days=int(d))).month for d in days]
            )
            result["basket"][f"delay{delay}_slip{slip:g}"] = {
                "cells": len(chosen),
                "total_bp": float(daily.sum()),
                "mean_bp": float(daily.mean()),
                "t_hac": hac_tstat(daily)["t"],
                "months": {str(m): float(daily[month == m].sum()) for m in np.unique(month)},
                "symbols": {
                    s["name"]: float(
                        np.mean(
                            [
                                row
                                for (k, _), row in zip(chosen, table, strict=True)
                                if k[0] == s["name"]
                            ],
                            axis=0,
                        ).sum()
                    )
                    for s in setup["symbols"]
                },
            }
    result["after_fixing"] = _after_fixing(merged, days, fee, slips, grid["delay_s"])
    rule = setup["account"]
    result["account"] = {}
    units = {s["name"]: s["min_units"] for s in setup["symbols"]}
    for delay in grid["delay_s"]:
        keys = [
            k
            for k in merged
            if k[1:] == (rule["lookback_s"], rule["threshold_bp"], rule["hold_s"], delay)
        ]
        when = np.concatenate([merged[k][0] for k in keys])
        pnl = np.concatenate([merged[k][1] for k in keys])
        # 最小の数量に届かない価格の取引は建てられません
        able = np.concatenate([rule["notional_jpy"] / merged[k][2] >= units[k[0]] for k in keys])
        when, pnl = when[able], pnl[able]
        held = xlag.one_at_a_time(when, when + rule["hold_s"] + grid["max_wait_s"])
        for slip in slips:
            daily = _daily(when[held], pnl[held] - fee - slip, days)
            yen = capital.yen_summary(
                days, daily, rule["capital_jpy"], rule["notional_jpy"] / rule["capital_jpy"]
            )
            yen["trades"] = int(held.sum())
            yen["skipped_small"] = int((~able).sum())
            yen["t_hac"] = hac_tstat(daily)["t"]
            yen["win_days"] = float((daily[daily != 0] > 0).mean()) if (daily != 0).any() else 0.0
            result["account"][f"delay{delay}_slip{slip:g}"] = yen
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, row in result["basket"].items():
        print(f"basket {key}: total={row['total_bp']:+.1f}bp t={row['t_hac']:+.2f}", flush=True)
    for key, row in result["account"].items():
        print(
            f"account {key}: yen={row['total_jpy']:+.0f} dd={row['max_drawdown_jpy']:.0f} "
            f"worst={row['worst_day_jpy']:.0f} trades={row['trades']} t={row['t_hac']:+.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
