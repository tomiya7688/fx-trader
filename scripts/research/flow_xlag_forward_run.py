# {
#   "責務": {"flow_xlag_forward_run": "固定した条件を、受け取った時刻つきの気配の記録で前向きに測る"},
#   "補足": [
#     "条件は config/flow_xlag_forward*.toml、返しと費用の扱いは config/xlag_forward_addendum.toml です",
#     "記録のある日が増えるだけで、何度実行しても同じです",
#     "終わった日の行は保存し、設定、プログラム、日の材料が同じなら読み直しません",
#     "発注はしません"
#   ]
# }
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import sqlite3
import sys
import time
import tomllib
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.costs import CostModel, load_cost_model
from fx_trader.flows import daycache, xlag

_spec = importlib.util.spec_from_file_location("hist", Path(__file__).with_name("flow_xlag_run.py"))
_hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hist)

DAY_S = 86_400
ADDENDUM = Path(__file__).resolve().parents[2] / "config/xlag_forward_addendum.toml"
# 判定の値のほかに併せて出す、日ごとの値の名前
SIDE = ("legacy_mean_bp", "top_mean_bp", "slip_mean_bp")
CONFIG_DIR = ADDENDUM.parent
# 費用の模型が読む表。保存の鍵に入れます
COST_FILES = ("gmo_symbols.toml", "spread_profile_gmo_leverage.toml", "cost_model.toml")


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
#   "責務": {"_follow": "追随側の最良の気配の記録を1回読み、建玉の数量を満たす板と、数量を問わない板を作る"},
#   "引数": {
#     "link": "記録の接続", "symbol": "銘柄", "start": "最初の秒", "count": "秒数",
#     "setup": "条件"
#   },
#   "戻り値": {"found": "(建玉の数量を満たすBook, 数量を問わないBook)。記録が無ければNone"},
#   "補足": "前向きの時間の大半は記録の読み取りです。2つの板のために2回読みません"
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
    return tuple(
        xlag.standing_book(
            found["t"],
            found["bid"],
            found["bs"],
            found["ask"],
            found["as"],
            start,
            count,
            setup["max_age_s"],
            notional,
        )
        for notional in (setup["notional_jpy"], 0)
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
#   "責務": {"_net": "取引の損益から、費用の正本の費用を引く"},
#   "引数": {
#     "model": "費用の模型", "trades": "xlag.ExitTrades", "symbol": "追随側の銘柄",
#     "start": "格子の最初の秒", "notional": "建玉(円)", "addendum": "測り方の追記"
#   },
#   "戻り値": ["手数料と持ち越しを引いた損益(bp)", "さらに滑りの曲線の値を引いた損益(bp)"],
#   "補足": ["価格差は気配の値に入っているので引きません"]
# }
def _net(
    model: CostModel,
    trades: xlag.ExitTrades,
    symbol: str,
    start: int,
    notional: float,
    addendum: dict,
) -> tuple[np.ndarray, np.ndarray]:
    if trades.pnl.size == 0:
        return trades.pnl, trades.pnl
    parts = model.table(
        [symbol.split("_")[0]] * trades.pnl.size,
        (start + trades.entry) * 1000,
        (trades.exit - trades.entry) * 1000,
        notional,
        venue=addendum["cost"]["venue"],
        quantile=addendum["cost"]["quantile"],
        spread_in_price=True,
    )
    net = trades.pnl - (parts["fee_bp"] + parts["carry_bp"]).to_numpy()
    return net, net - parts["slip_bp"].to_numpy()


# {
#   "責務": {"_cell": "1銘柄・1条件の1日の合計を、判定の値と併せて出す値で返す"},
#   "処理": [
#     "返しを上限なしで待つ形に費用を引いた値が、判定の値です",
#     "併せて、元の形(返しの上限あり・費用の前)、数量を問わない返し、滑りを足した形を出します",
#     "建てた秒がその日の取引だけを数えます"
#   ],
#   "引数": {
#     "index": "合図の秒の番号", "side": "向き", "follow": "建玉の数量を満たす気配のBook",
#     "top": "数量を問わないBook", "hold": "保有の秒", "delay": "遅れの秒", "setup": "条件",
#     "addendum": "測り方の追記", "model": "費用の模型", "symbol": "追随側の銘柄",
#     "start": "格子の最初の秒", "low": "その日の最初の秒"
#   },
#   "戻り値": ["合計(bp)と件数の対応"]
# }
def _cell(
    index, side, follow, top, hold, delay, setup, addendum, model, symbol, start, low
) -> dict:
    wait = setup["max_age_s"]
    runs = {
        "main": xlag.trades_exit_wait(index, side, follow, follow, hold, delay, wait),
        "top": xlag.trades_exit_wait(index, side, follow, top, hold, delay, wait),
        "legacy": xlag.trades_exit_wait(
            index, side, follow, follow, hold, delay, wait, exit_wait=wait
        ),
    }
    day = {
        name: (t.entry + start >= low) & (t.entry + start < low + DAY_S) for name, t in runs.items()
    }
    net, slipped = _net(model, runs["main"], symbol, start, setup["notional_jpy"], addendum)
    top_net, _ = _net(model, runs["top"], symbol, start, setup["notional_jpy"], addendum)
    return {
        "mean_bp": float(net[day["main"]].sum()),
        "slip_mean_bp": float(slipped[day["main"]].sum()),
        "gross_mean_bp": float(runs["main"].pnl[day["main"]].sum()),
        "top_mean_bp": float(top_net[day["top"]].sum()),
        "legacy_mean_bp": float(runs["legacy"].pnl[day["legacy"]].sum()),
        "trades": int(day["main"].sum()),
        "legacy_trades": int(day["legacy"].sum()),
        "late_exits": int(
            ((runs["main"].exit - runs["main"].entry - hold > wait) & day["main"]).sum()
        ),
        "unresolved": runs["main"].unresolved,
    }


# {
#   "責務": {"_status": "判定の束の日の列から、止める・通るの状況を返す"},
#   "引数": {"rows": "日ごとの行", "judge": "判定の条件"},
#   "戻り値": ["状況の対応"],
#   "補足": ["未決の建玉がある間は、通過にしません"]
# }
def _status(rows: list[dict], judge: dict) -> dict:
    picked = [r for r in rows if r["group"] == judge["group"] and r["delay"] == judge["delay_s"]]
    chosen = np.array([r["mean_bp"] for r in picked])
    status = {"days": int(chosen.size), "total_bp": float(chosen.sum()) if chosen.size else 0.0}
    status["t_hac"] = hac_tstat(chosen)["t"] if chosen.size > 5 else 0.0
    for name in SIDE:
        status[name.replace("mean", "total")] = float(sum(r[name] for r in picked))
    status["unresolved"] = int(sum(r["unresolved"] for r in picked))
    status["stop"] = bool(chosen.size >= judge["stop_days"] and chosen.sum() < 0)
    status["pass"] = bool(
        chosen.size >= judge["pass_days"]
        and chosen.sum() > 0
        and status["t_hac"] >= judge["min_t"]
        and status["unresolved"] == 0
    )
    return status


# {
#   "責務": {"_day_rows": "1日分の全部の条件を測り、束と遅れごとの行を返す"},
#   "引数": {
#     "link": "記録の接続", "day": "UTCの日", "usd_t": "ドル円の足の時刻", "usd_c": "ドル円の値",
#     "setup": "条件", "addendum": "測り方の追記", "model": "費用の模型"
#   },
#   "戻り値": ["日の行の列。記録が無ければ空"]
# }
def _day_rows(link, day: dt.date, usd_t, usd_c, setup: dict, addendum: dict, model) -> list[dict]:
    low = _hist._epoch(day)
    start, count = low - _hist.WARM_S, DAY_S + _hist.WARM_S + _hist.TAIL_S
    usd = xlag.usdjpy_by_second(usd_t, usd_c, start, count)
    rows: list[dict] = []
    totals: dict = {}
    seconds = 0
    for item in setup["symbols"]:
        books = _follow(link, item["follow"], start, count, setup)
        if books is None:
            continue
        follow, top = books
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
                        index, side = xlag.signals(lead, follow.mid, look, th)
                        if keep is not None:
                            ok = np.asarray(keep(index, side), dtype=bool)
                            index, side = index[ok], side[ok]
                        for delay in setup["delay_s"]:
                            cell = _cell(
                                index,
                                side,
                                follow,
                                top,
                                hold,
                                delay,
                                setup,
                                addendum,
                                model,
                                item["follow"],
                                start,
                                low,
                            )
                            totals.setdefault((group, delay), []).append(cell)
    for (group, delay), cells in sorted(totals.items()):
        row = {"day": day.isoformat(), "group": group, "delay": delay}
        # 損益は銘柄と条件の平均、件数は合計です
        for name in cells[0]:
            values = [c[name] for c in cells]
            row[name] = float(np.mean(values)) if name.endswith("_bp") else int(sum(values))
        # 記録がそろった秒の割合。欠けの多い日を見分けます
        row["coverage"] = seconds / (DAY_S * len(setup["symbols"]))
        rows.append(row)
    return rows


# {
#   "責務": {"_run_key": "全部の日に共通の、保存の鍵を作る"},
#   "処理": [
#     "条件、測り方の追記、費用の表を足す",
#     "この台本、読み込む台本、読み込んだfx_traderのプログラムを足す",
#     "numpyとpandasの版を足す"
#   ],
#   "引数": {"config": "条件のファイル"},
#   "戻り値": ["鍵"]
# }
def _run_key(config: Path) -> str:
    files = [config, ADDENDUM, *(CONFIG_DIR / name for name in COST_FILES)]
    files += [Path(__file__), Path(_hist.__file__)]
    files += [
        Path(module.__file__)
        for name, module in list(sys.modules.items())
        if name.startswith("fx_trader") and getattr(module, "__file__", None)
    ]
    return daycache.digest(files, {"numpy": np.__version__, "pandas": version("pandas")})


# {
#   "責務": {"_day_key": "共通の鍵に、その日の材料を足した鍵を作る"},
#   "処理": ["銘柄ごとの記録の端の時刻と、ドル円の足の値を足す"],
#   "引数": {
#     "base": "共通の鍵", "link": "記録の接続", "day": "UTCの日",
#     "usd_t": "ドル円の足の時刻", "usd_c": "ドル円の値", "setup": "条件"
#   },
#   "戻り値": ["鍵"]
# }
def _day_key(base: str, link, day: dt.date, usd_t, usd_c, setup: dict) -> str:
    low = _hist._epoch(day)
    low_ms = (low - _hist.WARM_S) * 1000
    high_ms = (low + DAY_S + _hist.TAIL_S) * 1000
    ends = [
        [
            daycache.endpoints(link, "tops", item["follow"], low_ms, high_ms),
            daycache.endpoints(link, "ticks", item["lead"], low_ms, high_ms),
        ]
        for item in setup["symbols"]
    ]
    usd = hashlib.sha256(usd_t.tobytes() + usd_c.tobytes()).hexdigest()
    return daycache.digest([], {"base": base, "day": day.isoformat(), "ends": ends, "usd": usd})


# {
#   "責務": {"main": "前向きの日ごとに全部の条件を測り、束の合計と判定の状況を書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書き直し、終わった日の行を保存します"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="取引所間の形を前向きに確かめます")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_xlag_forward.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_forward.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/xlag_forward"))
    parser.add_argument("--no-cache", action="store_true", help="保存を読まず、書かない")
    parser.add_argument("--rebuild", action="store_true", help="全部の日を計算して保存し直す")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    first = dt.date.fromisoformat(setup["first_day"])
    yesterday = dt.datetime.now(dt.UTC).date() - dt.timedelta(days=1)
    addendum = tomllib.loads(ADDENDUM.read_text(encoding="utf-8"))
    if addendum["exit"]["rule"] != "wait":
        raise SystemExit(f"知らない返しの決まりです: {addendum['exit']['rule']}")
    model = load_cost_model()
    base = _run_key(args.config)
    rows: list[dict] = []
    reused = 0
    with closing(sqlite3.connect(f"file:{args.records.as_posix()}?mode=ro", uri=True)) as link:
        for k in range(max((yesterday - first).days + 1, 0)):
            day = first + dt.timedelta(days=k)
            low = _hist._epoch(day)
            start, count = low - _hist.WARM_S, DAY_S + _hist.WARM_S + _hist.TAIL_S
            usd_t, usd_c = _hist._usdjpy(args.db, setup["usdjpy_source"], low, low + DAY_S)
            if args.no_cache:
                rows += _day_rows(link, day, usd_t, usd_c, setup, addendum, model)
                continue
            path = args.cache / args.config.stem / f"{day.isoformat()}.json"
            # 保存してよいかは、読み始める前の時刻で決めます。計算の間に範囲が終わった日は保存しません
            began = time.time()
            key = _day_key(base, link, day, usd_t, usd_c, setup)
            found = None if args.rebuild else daycache.load(path, key)
            if found is None:
                found = _day_rows(link, day, usd_t, usd_c, setup, addendum, model)
                # 終えた日からすぐ保存します。途中で時間切れになっても次の実行が続きから進みます
                if daycache.sealed(start + count, began):
                    daycache.store(path, key, found)
            else:
                reused += 1
            rows += found
    if reused:
        print(f"保存した日を使いました: {reused}日")
    status = _status(rows, setup["judge"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"status": status, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(status)


if __name__ == "__main__":
    main()
