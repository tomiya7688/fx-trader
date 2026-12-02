# {
#   "責務": {"flow_xlag_forward_run": "固定した条件を、受け取った時刻つきの気配の記録で前向きに測る"},
#   "補足": [
#     "条件は config/flow_xlag_forward.toml です。記録のある日が増えるだけで、何度実行しても同じです",
#     "発注はしません"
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

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.flows import xlag

_spec = importlib.util.spec_from_file_location("hist", Path(__file__).with_name("flow_xlag_run.py"))
_hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hist)

DAY_S = 86_400


# {
#   "責務": {"_lead": "先行側の約定を、各秒の終わりまでに受けた最後の価格の格子にする"},
#   "引数": {
#     "link": "記録の接続", "symbol": "銘柄", "start": "最初の秒", "count": "秒数",
#     "max_age": "使ってよい古さ(秒)"
#   },
#   "戻り値": {"found": "秒ごとの価格。無いか古ければNaN"}
# }
def _lead(link, symbol: str, start: int, count: int, max_age: int) -> np.ndarray:
    rows = link.execute(
        "SELECT recv_ms, price FROM ticks WHERE symbol=? AND recv_ms>=? AND recv_ms<? "
        "ORDER BY recv_ms",
        (symbol, start * 1000, (start + count) * 1000),
    )
    found = np.fromiter(rows, dtype=[("t", np.int64), ("p", np.float64)])
    closes = (start + np.arange(count, dtype=np.int64)) * 1000 + 999
    if found.size == 0:
        return np.full(count, np.nan)
    at = np.searchsorted(found["t"], closes, side="right") - 1
    pick = np.maximum(at, 0)
    fresh = (at >= 0) & (closes - found["t"][pick] <= max_age * 1000)
    return np.where(fresh, found["p"][pick], np.nan)


# {
#   "責務": {"_follow": "追随側の最良の気配の記録から、秒の格子を作る"},
#   "引数": {
#     "link": "記録の接続", "symbol": "銘柄", "start": "最初の秒", "count": "秒数",
#     "setup": "条件"
#   },
#   "戻り値": {"found": "Book。記録が無ければNone"}
# }
def _follow(link, symbol: str, start: int, count: int, setup: dict):
    rows = link.execute(
        "SELECT recv_ms, bid, bid_size, ask, ask_size FROM tops WHERE symbol=? AND recv_ms>=? "
        "AND recv_ms<? AND bid>0 AND ask>=bid ORDER BY recv_ms",
        (symbol, start * 1000, (start + count) * 1000),
    )
    names = ("t", "bid", "bs", "ask", "as")
    dtype = [("t", np.int64)] + [(n, np.float64) for n in names[1:]]
    found = np.fromiter(rows, dtype=dtype)
    if found.size == 0:
        return None
    return xlag.standing_book(
        found["t"],
        found["bid"],
        found["bs"],
        found["ask"],
        found["as"],
        start,
        count,
        setup["max_age_s"],
        setup["notional_jpy"],
    )


# {
#   "責務": {"_rule2_keep": "束が条件規則2を使う時、保有に対応する固定の閾値で、合図を絞る関数を返す"},
#   "引数": {"setup": "条件", "grid": "束の設定", "hold": "保有の秒", "lead": "先行側の円の価格", "follow": "Book"},
#   "戻り値": ["(合図の秒の番号, 向き)から通すかの真偽を返す関数。条件規則2でなければNone"],
#   "エラー": ["保有に対応する閾値が設定に無ければKeyError(固定していない保有は測らない)"]
# }
def _rule2_keep(setup: dict, grid: dict, hold: int, lead: np.ndarray, follow):
    if not grid.get("rule2"):
        return None
    fixed = {int(r["hold_s"]): r for r in setup["rule2"]}[int(hold)]
    return lambda index, side: xlag.rule2_keep(
        lead, follow.mid, index, side, fixed["vol1h_max"], fixed["lead_move60_min"]
    )


# {
#   "責務": {"main": "前向きの日ごとに全部の条件を測り、束の合計と判定の状況を書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書き直します"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="取引所間の形を前向きに確かめます")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_xlag_forward.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_forward.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    first = dt.date.fromisoformat(setup["first_day"])
    yesterday = dt.datetime.now(dt.UTC).date() - dt.timedelta(days=1)
    rows = []
    with closing(sqlite3.connect(f"file:{args.records.as_posix()}?mode=ro", uri=True)) as link:
        for k in range(max((yesterday - first).days + 1, 0)):
            day = first + dt.timedelta(days=k)
            low = _hist._epoch(day)
            start, count = low - _hist.WARM_S, DAY_S + _hist.WARM_S + _hist.TAIL_S
            usd_t, usd_c = _hist._usdjpy(args.db, setup["usdjpy_source"], low, low + DAY_S)
            usd = xlag.usdjpy_by_second(usd_t, usd_c, start, count)
            totals: dict = {}
            seconds = 0
            for item in setup["symbols"]:
                follow = _follow(link, item["follow"], start, count, setup)
                if follow is None:
                    continue
                lead = _lead(link, item["lead"], start, count, setup["max_age_s"]) * usd
                inside = slice(_hist.WARM_S, _hist.WARM_S + DAY_S)
                seconds += int((np.isfinite(lead[inside]) & np.isfinite(follow.mid[inside])).sum())
                for group, grid in setup["groups"].items():
                    if grid.get("symbols") and item["follow"] not in grid["symbols"]:
                        continue
                    for look in grid["lookback_s"]:
                        for th in grid["threshold_bp"]:
                            for hold in grid["hold_s"]:
                                keep = _rule2_keep(setup, grid, hold, lead, follow)
                                for delay in setup["delay_s"]:
                                    entry, pnl = xlag.run(
                                        lead,
                                        follow,
                                        look,
                                        th,
                                        hold,
                                        delay,
                                        setup["max_age_s"],
                                        keep=keep,
                                    )
                                    inday = (entry + start >= low) & (entry + start < low + DAY_S)
                                    cell = totals.setdefault((group, delay), [])
                                    cell.append((float(pnl[inday].sum()), int(inday.sum())))
            for (group, delay), cells in sorted(totals.items()):
                rows.append(
                    {
                        "day": day.isoformat(),
                        "group": group,
                        "delay": delay,
                        "mean_bp": float(np.mean([c[0] for c in cells])),
                        "trades": int(sum(c[1] for c in cells)),
                        # 記録がそろった秒の割合。欠けの多い日を見分けます
                        "coverage": seconds / (DAY_S * len(setup["symbols"])),
                    }
                )
    judge = setup["judge"]
    chosen = np.array(
        [
            r["mean_bp"]
            for r in rows
            if r["group"] == judge["group"] and r["delay"] == judge["delay_s"]
        ]
    )
    status = {"days": int(chosen.size), "total_bp": float(chosen.sum()) if chosen.size else 0.0}
    status["t_hac"] = hac_tstat(chosen)["t"] if chosen.size > 5 else 0.0
    status["stop"] = bool(chosen.size >= judge["stop_days"] and chosen.sum() < 0)
    status["pass"] = bool(
        chosen.size >= judge["pass_days"] and chosen.sum() > 0 and status["t_hac"] >= judge["min_t"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"status": status, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(status)


if __name__ == "__main__":
    main()
