# {
#   "責務": {"r37_xlag_capital": "先行遅行の判定の束を取引ごとに集め、元手10万円の円と費用と同時の建玉に分解する"},
#   "補足": [
#     "条件は渡した設定の判定の束と判定の遅れです。前向きの台本の読み取りと取引の関数をそのまま使います",
#     "前向きの開始日より前の日は参考の値です。条件を選ぶ材料にしません",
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

from fx_trader.flows import xlag

_spec = importlib.util.spec_from_file_location(
    "forward", Path(__file__).with_name("flow_xlag_forward_run.py")
)
_forward = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_forward)


# {
#   "責務": {"capped": "建玉の本数に上限を置き、建てた順に空きがある取引だけを残す"},
#   "引数": {"entry": "建てた秒(昇順)", "exit": "返した秒", "slots": "同時に持てる本数"},
#   "戻り値": ["残す取引の真偽の列"],
#   "補足": ["返した秒と同じ秒の建ては、空きがあるとみなします"]
# }
def capped(entry: np.ndarray, exit: np.ndarray, slots: int) -> np.ndarray:
    keep = np.zeros(entry.size, dtype=bool)
    held: list[int] = []
    for i in range(entry.size):
        held = [e for e in held if e > entry[i]]
        if len(held) < slots:
            held.append(int(exit[i]))
            keep[i] = True
    return keep


# {
#   "責務": {"peak": "同時に持っていた建玉の本数の最大を返す"},
#   "引数": {"entry": "建てた秒", "exit": "返した秒"},
#   "戻り値": ["本数"]
# }
def peak(entry: np.ndarray, exit: np.ndarray) -> int:
    if entry.size == 0:
        return 0
    times = np.concatenate([entry, exit])
    steps = np.concatenate([np.ones(entry.size), -np.ones(exit.size)])
    # 同じ秒は返しを先に数えます
    order = np.lexsort((steps, times))
    return int(np.cumsum(steps[order]).max())


# {
#   "責務": {"summary": "取引の表を、円の合計と費用の内訳にする"},
#   "引数": {"table": "取引の列の対応", "pick": "使う取引の真偽の列", "notional": "1本の建玉(円)"},
#   "戻り値": ["件数と円の対応"]
# }
def summary(table: dict, pick: np.ndarray, notional: float) -> dict:
    yen = notional / 1e4
    net = table["gross"][pick] - table["fee"][pick]
    ordered = np.sort(net)[::-1]
    return {
        "trades": int(pick.sum()),
        "gross_yen": float(table["gross"][pick].sum() * yen),
        "fee_carry_yen": float(table["fee"][pick].sum() * yen),
        "net_yen": float(net.sum() * yen),
        "net_slip_yen": float((net - table["slip"][pick]).sum() * yen),
        "win_rate": float((net > 0).mean()) if net.size else None,
        "net_without_top1_yen": float(ordered[1:].sum() * yen),
        "net_without_top5_yen": float(ordered[5:].sum() * yen),
        "median_hold_s": float(np.median(table["exit"][pick] - table["entry"][pick]))
        if net.size
        else None,
        "late_exits": int((table["exit"][pick] - table["entry"][pick] > table["limit"]).sum()),
    }


# {
#   "責務": {"collect": "期間の判定の束の取引を、全部の銘柄から建てた順に集める"},
#   "引数": {
#     "link": "記録の接続", "db": "足の保存先", "setup": "条件", "days": "UTCの日の列",
#     "addendum": "測り方の追記", "model": "費用の模型"
#   },
#   "戻り値": ["取引の列の対応(entry, exit, gross, fee, slip, symbol, day, limit)"]
# }
def collect(link, db: Path, setup: dict, days: list, addendum: dict, model) -> dict:
    hist = _forward._hist
    judge = setup["judge"]
    grid = setup["groups"][judge["group"]]
    names = ("entry", "exit", "gross", "fee", "slip", "symbol", "day")
    parts: dict = {name: [] for name in names}
    for day in days:
        low = hist._epoch(day)
        start, count = low - hist.WARM_S, _forward.DAY_S + hist.WARM_S + hist.TAIL_S
        usd_t, usd_c = hist._usdjpy(db, setup["usdjpy_source"], low, low + _forward.DAY_S)
        usd = xlag.usdjpy_by_second(usd_t, usd_c, start, count)
        for item in setup["symbols"]:
            if grid.get("symbols") and item["follow"] not in grid["symbols"]:
                continue
            books = _forward._follow(link, item["follow"], start, count, setup)
            if books is None:
                continue
            follow = books[0]
            lead = _forward._lead(link, item["lead"], start, count, setup["max_age_s"]) * usd
            for look in grid["lookback_s"]:
                for th in grid["threshold_bp"]:
                    for hold in grid["hold_s"]:
                        index, side = xlag.signals(lead, follow.mid, look, th)
                        keep = _forward._rule2_keep(setup, grid, hold, lead, follow)
                        if keep is not None:
                            ok = np.asarray(keep(index, side), dtype=bool)
                            index, side = index[ok], side[ok]
                        t = xlag.trades_exit_wait(
                            index,
                            side,
                            follow,
                            follow,
                            hold,
                            judge["delay_s"],
                            setup["max_age_s"],
                        )
                        net, slipped = _forward._net(
                            model,
                            t,
                            item["follow"],
                            start,
                            setup["notional_jpy"],
                            addendum,
                        )
                        own = (t.entry + start >= low) & (t.entry + start < low + _forward.DAY_S)
                        n = int(own.sum())
                        parts["entry"].append(t.entry[own] + start)
                        parts["exit"].append(t.exit[own] + start)
                        parts["gross"].append(t.pnl[own])
                        parts["fee"].append((t.pnl - net)[own])
                        parts["slip"].append((net - slipped)[own])
                        parts["symbol"].append(np.full(n, item["follow"]))
                        parts["day"].append(np.full(n, day.isoformat()))
    table = {name: np.concatenate(found) for name, found in parts.items()}
    order = np.argsort(table["entry"], kind="stable")
    table = {name: values[order] for name, values in table.items()}
    table["limit"] = max(grid["hold_s"]) + setup["max_age_s"]
    return table


# {
#   "責務": {"main": "分解した結果をJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="先行遅行の取引を円と費用と同時の建玉に分解します")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_xlag_forward_rule4.toml"))
    parser.add_argument("--first", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--last", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    addendum = tomllib.loads(_forward.ADDENDUM.read_text(encoding="utf-8"))
    model = _forward.load_cost_model()
    days = [args.first + dt.timedelta(days=k) for k in range((args.last - args.first).days + 1)]
    with closing(sqlite3.connect(f"file:{args.records.as_posix()}?mode=ro", uri=True)) as link:
        table = collect(link, args.db, setup, days, addendum, model)
    notional = setup["notional_jpy"]
    every = np.ones(table["entry"].size, dtype=bool)
    found = {
        "config": args.config.name,
        "group": setup["judge"]["group"],
        "delay_s": setup["judge"]["delay_s"],
        "notional_jpy": notional,
        "peak_positions": peak(table["entry"], table["exit"]),
        "all": summary(table, every, notional),
        "slots": {
            str(k): summary(table, capped(table["entry"], table["exit"], k), notional)
            for k in (1, 2)
        },
        "by_day": {
            d.isoformat(): summary(table, table["day"] == d.isoformat(), notional) for d in days
        },
        "by_symbol": {
            str(s): summary(table, table["symbol"] == s, notional)
            for s in sorted(set(table["symbol"].tolist()))
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(found, ensure_ascii=False))


if __name__ == "__main__":
    main()
