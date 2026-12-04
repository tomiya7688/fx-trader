# {
#   "責務": {"r28_forward_exit": "記録した気配で、返しがすぐできた取引と遅れた取引を分けて、件数、理由、1件の損益を出す"},
#   "補足": [
#     "記述の集計です。合否には使いません。判定は scripts/research/flow_xlag_forward_run.py です",
#     "固定の日(--first)より前の日も数えます。発注はしません"
#   ]
# }
import argparse
import datetime as dt
import importlib.util
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.costs import load_cost_model
from fx_trader.flows import xlag

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("forward", HERE / "flow_xlag_forward_run.py")
forward = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(forward)

DAY_S = 86_400


# {
#   "責務": {"_reason": "返しが上限より遅れた取引の理由を返す"},
#   "処理": [
#     "上限の秒の間、どの銘柄の気配の変化も無ければ、記録の欠けです",
#     "数量を問わない気配が返しの側にあれば、最良気配の数量の不足です",
#     "どちらでもなければ、この銘柄の気配が古いままです"
#   ],
#   "引数": {"alive": "秒ごとの記録の生存", "top": "数量を問わないBook", "way": "向き", "leave": "返しを始める秒", "wait": "上限の秒"},
#   "戻り値": ["理由の名前"]
# }
def _reason(alive: np.ndarray, top: xlag.Book, way: float, leave: int, wait: int) -> str:
    window = slice(leave, leave + wait + 1)
    if not alive[window].any():
        return "記録の欠け"
    side = top.sell_first if way > 0 else top.buy_first
    return "最良気配の数量の不足" if np.isfinite(side[window]).any() else "気配が古いまま"


# {
#   "責務": {"_summary": "取引の列を、件数と1件の平均にまとめる"},
#   "引数": {"rows": "取引の対応の列"},
#   "戻り値": ["件数、費用の前と後の1件の平均(bp)、後の合計(円)"]
# }
def _summary(rows: list[dict], notional: float) -> dict:
    if not rows:
        return {"trades": 0}
    gross = np.array([r["gross_bp"] for r in rows])
    net = np.array([r["net_bp"] for r in rows])
    return {
        "trades": len(rows),
        "gross_bp": float(gross.mean()),
        "net_bp": float(net.mean()),
        "net_slip_bp": float(np.mean([r["slip_bp"] for r in rows])),
        "net_yen": float(net.sum() * notional / 1e4),
        "median_lag_s": float(np.median([r["lag_s"] for r in rows])),
        "max_lag_s": int(max(r["lag_s"] for r in rows)),
    }


# {
#   "責務": {"_cut": "読んだ範囲より後の秒の気配を消したBookを返す"},
#   "引数": {"book": "Book", "keep": "残す秒の数"},
#   "戻り値": ["Book"],
#   "補足": ["記録は動き続けます。消さないと、同じ指定でも実行した時刻で結果が変わります"]
# }
def _cut(book: xlag.Book, keep: int) -> xlag.Book:
    buy, sell, mid = book.buy_first.copy(), book.sell_first.copy(), book.mid.copy()
    buy[keep:] = sell[keep:] = mid[keep:] = np.nan
    return xlag.Book(buy, sell, mid, xlag.next_valid(buy), xlag.next_valid(sell))


# {
#   "責務": {"main": "条件ごとに、日の範囲の取引を作り、返しの早い遅いで分けて書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="返しの遅れた取引を分けて数えます")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--configs", type=Path, nargs="+", required=True)
    parser.add_argument("--first", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--last", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--until-ms", type=int, help="この時刻より後の記録を使いません")
    parser.add_argument("--out", type=Path, default=Path("results/analysis/r28_forward_exit.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    hist = forward._hist
    addendum = tomllib.loads(forward.ADDENDUM.read_text(encoding="utf-8"))
    model = load_cost_model()
    result = {"first": args.first.isoformat(), "last": args.last.isoformat(), "delay_s": args.delay}
    result["groups"] = {}
    with closing(sqlite3.connect(f"file:{args.records.as_posix()}?mode=ro", uri=True)) as link:
        # 読んだ範囲を後から分かるようにします
        until = args.until_ms or link.execute("SELECT MAX(recv_ms) FROM tops").fetchone()[0]
        result["records_until_ms"] = until
        for path in args.configs:
            setup = tomllib.loads(path.read_text(encoding="utf-8"))
            wait, notional = setup["max_age_s"], setup["notional_jpy"]
            found: dict[str, list[dict]] = {}
            open_left: dict[str, int] = {}
            # 元の形(返しの上限あり)で作った取引。待つ版とは、次の合図の取り方も違います
            before: dict[str, list[dict]] = {}
            for k in range((args.last - args.first).days + 1):
                day = args.first + dt.timedelta(days=k)
                low = hist._epoch(day)
                start, count = low - hist.WARM_S, DAY_S + hist.WARM_S + hist.TAIL_S
                usd_t, usd_c = hist._usdjpy(args.db, setup["usdjpy_source"], low, low + DAY_S)
                usd = xlag.usdjpy_by_second(usd_t, usd_c, start, count)
                times = np.fromiter(
                    (
                        r[0]
                        for r in link.execute(
                            "SELECT recv_ms FROM tops WHERE recv_ms>=? AND recv_ms<? ORDER BY recv_ms",
                            (start * 1000, (start + count) * 1000),
                        )
                    ),
                    dtype=np.int64,
                )
                if times.size == 0:
                    continue
                opens = (start + np.arange(count, dtype=np.int64)) * 1000
                at = np.searchsorted(times, opens, side="right") - 1
                alive = (at >= 0) & (opens - times[np.maximum(at, 0)] <= wait * 1000)
                for item in setup["symbols"]:
                    symbol = item["follow"]
                    follow = forward._follow(link, symbol, start, count, setup)
                    if follow is None:
                        continue
                    top = forward._follow(link, symbol, start, count, setup | {"notional_jpy": 0})
                    keep_s = int(np.clip(until // 1000 - start, 0, count))
                    follow, top = _cut(follow, keep_s), _cut(top, keep_s)
                    lead = forward._lead(link, item["lead"], start, count, setup["max_age_s"]) * usd
                    lead[keep_s:] = np.nan
                    for group, grid in setup["groups"].items():
                        if grid.get("symbols") and symbol not in grid["symbols"]:
                            continue
                        for look in grid["lookback_s"]:
                            for th in grid["threshold_bp"]:
                                for hold in grid["hold_s"]:
                                    keep = forward._rule2_keep(setup, grid, hold, lead, follow)
                                    index, side = xlag.signals(lead, follow.mid, look, th)
                                    if keep is not None:
                                        ok = np.asarray(keep(index, side), dtype=bool)
                                        index, side = index[ok], side[ok]
                                    got = xlag.trades_exit_wait(
                                        index, side, follow, follow, hold, args.delay, wait
                                    )
                                    net, slipped = forward._net(
                                        model, got, symbol, start, notional, addendum
                                    )
                                    open_left[group] = open_left.get(group, 0) + got.unresolved
                                    old = xlag.trades_exit_wait(
                                        index,
                                        side,
                                        follow,
                                        follow,
                                        hold,
                                        args.delay,
                                        wait,
                                        exit_wait=wait,
                                    )
                                    old_net, old_slip = forward._net(
                                        model, old, symbol, start, notional, addendum
                                    )
                                    for n in range(old.entry.size):
                                        if low <= old.entry[n] + start < low + DAY_S:
                                            before.setdefault(group, []).append(
                                                {
                                                    "hold": hold,
                                                    "lag_s": int(old.exit[n] - old.entry[n]) - hold,
                                                    "gross_bp": float(old.pnl[n]),
                                                    "net_bp": float(old_net[n]),
                                                    "slip_bp": float(old_slip[n]),
                                                }
                                            )
                                    for n in range(got.entry.size):
                                        if not low <= got.entry[n] + start < low + DAY_S:
                                            continue
                                        leave = int(got.entry[n]) + hold
                                        lag = int(got.exit[n]) - leave
                                        found.setdefault(group, []).append(
                                            {
                                                "day": day.isoformat(),
                                                "symbol": symbol,
                                                "hold": hold,
                                                "lag_s": lag,
                                                "reason": _reason(
                                                    alive, top, got.way[n], leave, wait
                                                )
                                                if lag > wait
                                                else "",
                                                "gross_bp": float(got.pnl[n]),
                                                "net_bp": float(net[n]),
                                                "slip_bp": float(slipped[n]),
                                            }
                                        )
            for group, rows in found.items():
                late = [r for r in rows if r["lag_s"] > wait]
                reasons = {}
                for r in late:
                    reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
                result["groups"][group] = {
                    "all": _summary(rows, notional),
                    "on_time": _summary([r for r in rows if r["lag_s"] <= wait], notional),
                    "late": _summary(late, notional),
                    "late_reasons": reasons,
                    "late_by_symbol": {
                        s: sum(r["symbol"] == s for r in late)
                        for s in sorted({r["symbol"] for r in late})
                    },
                    "unresolved": open_left.get(group, 0),
                    "days": sorted({r["day"] for r in rows}),
                    "legacy": _summary(before.get(group, []), notional),
                    # 保有の違う版は同じ場面の別の取り方なので、円は保有ごとに見ます
                    "by_hold": {
                        str(h): {
                            "wait": _summary([r for r in rows if r["hold"] == h], notional),
                            "legacy": _summary(
                                [r for r in before.get(group, []) if r["hold"] == h], notional
                            ),
                        }
                        for h in sorted({r["hold"] for r in rows})
                    },
                    "by_day": {
                        d: _summary([r for r in rows if r["day"] == d], notional)
                        for d in sorted({r["day"] for r in rows})
                    },
                }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
