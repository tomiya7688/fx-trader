# {
#   "責務": {"r38_xrp_rebound_audit": "急落後の反発(XRP)の合図を作り直し、先読みと古い値の影響を測る"},
#   "補足": [
#     "合図は diagnose の capitulation_pool そのままです。最終確認の期間は読みません",
#     "条件と合否は config/r38_xrp_rebound_audit.toml に、値を見る前に固定しています",
#     "発注はしません"
#   ]
# }
import argparse
import json
import sqlite3
import sys
import time
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.predict import diagnose_command as command
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.diagnose_stages import DiagnoseOptions, Judge, summarize
from fx_trader.storage import Store

TRADE_COLUMNS = ("close", "next_spot", "next_leverage", "adverse_spot")
MIN_MS = 60_000
DAY_MS = 86_400_000


# {
#   "責務": {"next_trade": "判断の後の最初の約定の足で入り、時間幅の後の最初の約定の足で出る"},
#   "引数": {
#     "bars": "約定のある1分足(start, open, high, low)", "ts_ms": "判断の時刻",
#     "side": "向き(正が買い)", "horizon_min": "持つ分", "wait_min": "入りを待つ分の上限",
#     "adverse": "Trueなら、足の中の不利な端の値を使う"
#   },
#   "戻り値": ["費用の前の損益(bp)", "値が取れた行はTrue"]
# }
def next_trade(bars, ts_ms, side, horizon_min, wait_min, adverse=False):
    start = bars["start"]
    last = len(start) - 1
    entry = np.searchsorted(start, ts_ms)
    exit_ = np.searchsorted(start, ts_ms + horizon_min * MIN_MS)
    ok = (entry <= last) & (exit_ <= last)
    entry, exit_ = np.minimum(entry, last), np.minimum(exit_, last)
    ok &= start[entry] - ts_ms < wait_min * MIN_MS
    long = side > 0
    if adverse:
        buy_in = np.where(long, bars["high"][entry], bars["low"][entry])
        buy_out = np.where(long, bars["low"][exit_], bars["high"][exit_])
    else:
        buy_in, buy_out = bars["open"][entry], bars["open"][exit_]
    gross = np.sign(side) * np.log(buy_out / buy_in) * 1e4
    return np.where(ok, gross, np.nan), ok


# {
#   "責務": {"mismatch": "日付より前の行で、短いデータの予測が全部のデータの予測と同じかを数える"},
#   "引数": {
#     "full": "(時刻, 予測)全部のデータ", "short": "(時刻, 予測)短いデータ",
#     "before_ms": "比べる行の終わり", "tolerance": "許す差"
#   },
#   "戻り値": ["比べた行数、欠けた行数、違う行数の対応"]
# }
def mismatch(full, short, before_ms, tolerance):
    keep = full[0] < before_ms
    ts, score = full[0][keep], full[1][keep]
    if len(short[0]) == 0:
        return {"rows": int(len(ts)), "missing": int(len(ts)), "different": 0}
    pos = np.minimum(np.searchsorted(short[0], ts), len(short[0]) - 1)
    found = short[0][pos] == ts
    other = short[1][pos]
    same = (np.isnan(score) & np.isnan(other)) | (np.abs(score - other) <= tolerance)
    return {
        "rows": int(len(ts)),
        "missing": int((~found).sum()),
        "different": int((found & ~same).sum()),
    }


# {
#   "責務": {"one_at_a_time": "建玉を同時に1本にした時に建てる合図を選ぶ"},
#   "引数": {"ts_ms": "合図の時刻(昇順)", "horizon_min": "持つ分"},
#   "戻り値": ["建てる行はTrue"]
# }
def one_at_a_time(ts_ms, horizon_min):
    keep = np.zeros(len(ts_ms), dtype=bool)
    free = -1
    for i, when in enumerate(ts_ms):
        if when >= free:
            keep[i] = True
            free = when + horizon_min * MIN_MS
    return keep


# {
#   "責務": {"capital_path": "同時に1本、元手の全額で建てた場合の、日の円と複利と落ち込みを返す"},
#   "処理": [
#     "建てた日に損益を数え、取引のない日は0とする",
#     "20日の塊を引き直して1年の道を2000本作り、元手の複利で20%以上落ちる割合を数える"
#   ],
#   "引数": {
#     "net_bp": "費用後の損益(bp)", "ts_ms": "建てた時刻", "first_ms": "期間の最初",
#     "last_ms": "期間の最後", "capital": "元手(円)"
#   },
#   "戻り値": ["日数、円の合計と年あたり、年率シャープ、落ち込み、最悪日、複利、確率の対応"]
# }
def capital_path(net_bp, ts_ms, first_ms, last_ms, capital):
    start = first_ms // DAY_MS
    daily = np.zeros(int(last_ms // DAY_MS - start) + 1)
    factor = np.ones(len(daily))
    ok = np.isfinite(net_bp)
    at = (ts_ms[ok] // DAY_MS - start).astype(int)
    np.add.at(daily, at, net_bp[ok] / 1e4 * capital)
    np.multiply.at(factor, at, 1 + net_bp[ok] / 1e4)
    fixed = np.concatenate([[0.0], np.cumsum(daily)])
    grown = np.concatenate([[1.0], np.cumprod(factor)])
    sd = daily.std(ddof=1)
    block = min(20, len(factor))
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(factor) - block + 1, size=(2000, -(-365 // block)))
    drawn = factor[starts[:, :, None] + np.arange(block)].reshape(2000, -1)[:, :365]
    paths = np.cumprod(drawn, axis=1)
    peaks = np.maximum(np.maximum.accumulate(paths, axis=1), 1.0)
    return {
        "days": len(daily),
        "total_yen": float(daily.sum()),
        "yen_per_year": float(daily.mean() * 365),
        "annual_sharpe": float(daily.mean() / sd * np.sqrt(365)) if sd > 0 else None,
        "max_dd_yen": float((np.maximum.accumulate(fixed) - fixed).max()),
        "worst_day_yen": float(daily.min()),
        "compound_end_yen": float(capital * grown[-1]),
        "compound_annual": float(grown[-1] ** (365 / len(daily)) - 1),
        "compound_max_dd": float((1 - grown / np.maximum.accumulate(grown)).max()),
        "year_dd20_chance": float(((1 - paths / peaks).max(axis=1) >= 0.2).mean()),
    }


# {
#   "責務": {"_run": "diagnose の手法を1回走らせ、行と予測を取り出す"},
#   "処理": ["手法を capitulation_pool だけにする", "cut_ms があれば、全部の銘柄の足をそこで切る"],
#   "引数": {"store": "保存先", "config": "予測の設定", "setup": "監査の条件", "cut_ms": "切る時刻かNone"},
#   "戻り値": ["frame、予測、分け方"]
# }
def _run(store, config, setup, cut_ms=None):
    original, boundary = command.diagnose, command._boundary
    held = {}

    def capture(frame, **kwargs):
        kwargs |= {"methods": ["capitulation_pool"], "return_scores": True}
        result = original(frame, **kwargs)
        held["frame"] = frame
        held["scored"] = result.pop("_scores")["capitulation_pool"]
        result.pop("_folds")
        return result

    def limited(*args):
        end = boundary(*args)
        return end if cut_ms is None else min(end, cut_ms)

    command.diagnose, command._boundary = capture, limited
    try:
        command.run_diagnose(
            store,
            config,
            source=setup["source"],
            symbol=setup["symbol"],
            horizon_min=setup["horizon_min"],
            now_ms=int(time.time() * 1000),
            stages=("decile",),
            from_year=setup["from_year"],
            methods=("capitulation_pool",),
            options=DiagnoseOptions(shares=(setup["share"], *setup["report_shares"]), delays=(0,)),
        )
    finally:
        command.diagnose, command._boundary = original, boundary
    return held["frame"], held["scored"]


# {
#   "責務": {"_bars": "約定のある1分足を読む"},
#   "引数": {"db": "保存先", "source": "取得元", "symbol": "銘柄", "end_ms": "終わり(含まない)"},
#   "戻り値": ["列の対応(start, open, high, low)"],
#   "補足": ["保存先の約定の足は、取引のない分の行がありません"]
# }
def _bars(db: Path, source: str, symbol: str, end_ms: int) -> dict:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, CAST(open AS REAL), CAST(high AS REAL), CAST(low AS REAL) "
            "FROM bars WHERE source=? AND symbol=? AND timeframe='1m' AND price_type='trade' "
            "AND start_ms<? ORDER BY start_ms",
            (source, symbol, end_ms),
        ).fetchall()
    table = np.array(rows, dtype=float)
    return {
        "start": table[:, 0].astype(np.int64),
        "open": table[:, 1],
        "high": table[:, 2],
        "low": table[:, 3],
    }


# {
#   "責務": {"_row": "取引の値幅を、費用後のまとめと円にする"},
#   "引数": {
#     "gross": "費用の前の損益(bp)", "ts_ms": "時刻", "cost": "往復の費用(bp)",
#     "judge": "判定", "setup": "監査の条件", "span": "期間の最初と最後の時刻"
#   },
#   "戻り値": ["まとめ、1日あたりの円、年ごと、同時に1本の円の対応"]
# }
def _row(gross, ts_ms, cost, judge, setup, span):
    days = (span[1] - span[0]) / DAY_MS
    ok = np.isfinite(gross)
    gross, ts_ms = gross[ok], ts_ms[ok]
    if not len(gross):
        return {"n": 0}
    stamp = ts_ms.astype("datetime64[ms]")
    month = stamp.astype("datetime64[M]").astype(int)
    year = stamp.astype("datetime64[Y]").astype(int) + 1970
    found = summarize(gross, np.full(len(gross), cost), month, judge, 12)
    net = gross - cost
    yen = setup["notional_jpy"] / 1e4
    single = one_at_a_time(ts_ms, setup["horizon_min"])
    found["yen_per_day"] = float(net.sum() * yen / days)
    found["single"] = {
        "n": int(single.sum()),
        "net_bp": float(net[single].mean()),
        "yen_per_day": float(net[single].sum() * yen / days),
    }
    found["capital"] = capital_path(
        net[single], ts_ms[single], span[0], span[1], setup["capital_jpy"]
    )
    found["without_top10_bp"] = float(np.sort(net)[:-10].mean()) if len(net) > 10 else None
    found["by_year"] = {
        int(y): {
            "n": int((year == y).sum()),
            "net_bp": float(net[year == y].mean()),
            "yen": float(net[year == y].sum() * yen),
            "yen_single": float(net[single & (year == y)].sum() * yen),
        }
        for y in np.unique(year)
    }
    return found


# {
#   "責務": {"_evaluate": "両端の割合を1つ決めて、合図の取引と合否をまとめる"},
#   "引数": {
#     "share": "両端の合計の割合", "frame": "予測の行", "scored": "予測と学習の行の分布",
#     "truncation": "先読みの検査の件数", "db": "保存先", "config": "予想の設定", "setup": "監査の条件", "trades_path": "取引の表の名前の元"
#   },
#   "戻り値": ["件数、合否、費用ごとのまとめの対応"],
#   "副作用": ["合図ごとの費用の前の損益をCSVへ書きます"]
# }
def _evaluate(share, frame, scored, truncation, db, config, setup, trades_path):
    low, high = scored.row_quantile(share / 2), scored.row_quantile(1 - share / 2)
    score = scored.score
    signal = np.isfinite(score) & (score != 0) & ((score <= low) | (score >= high))
    chosen = signal & np.isfinite(frame.ret_bp)
    # 先の足が抜けて正解が作れない合図は、元の集計では黙って落ちます。件数を出します
    dropped = int((signal & ~np.isfinite(frame.ret_bp)).sum())
    ts, side = frame.ts_ms[signal], np.sign(score[signal])
    labelled = chosen[signal]
    series, pos = frame.series, frame.pos[signal]
    end_ms = int(series.ts_ms[-1]) + MIN_MS
    spot = _bars(db, setup["source"], setup["symbol"], end_ms)
    lever = _bars(db, setup["source"], setup["shortable_symbol"], end_ms)
    traded = np.isin(series.ts_ms[pos], spot["start"])
    after = np.minimum(pos + setup["horizon_min"], len(series.ts_ms) - 1)
    traded_exit = np.isin(series.ts_ms[after], spot["start"])
    base = np.where(labelled, side * frame.ret_bp[signal], np.nan)
    wait, horizon = setup["entry_wait_min"], setup["horizon_min"]
    variants = {
        "close": base,
        "next_spot": next_trade(spot, ts, side, horizon, wait)[0],
        "next_leverage": next_trade(lever, ts, side, horizon, wait)[0],
        "adverse_spot": next_trade(spot, ts, side, horizon, wait, adverse=True)[0],
        "long_only_spot": np.where(side > 0, next_trade(spot, ts, side, horizon, wait)[0], np.nan),
        "short_only_leverage": np.where(
            side < 0, next_trade(lever, ts, side, horizon, wait)[0], np.nan
        ),
    }
    tested = frame.ts_ms[scored.fold >= 0]
    days = float((tested[-1] - tested[0]) / DAY_MS)
    span = (int(tested[0]), int(tested[-1]))
    judge = Judge(config.guard, setup["trials"])
    costs = {
        str(cost): {
            name: _row(gross, ts, cost, judge, setup, span) for name, gross in variants.items()
        }
        for cost in setup["costs_bp"]
    }
    judged = costs[str(setup["judge_cost_bp"])]

    def passed(name):
        row = judged[name]
        return bool(row["n"] and row["net_bp"] > 0 and (row["lower_bp"] or -1) > 0)

    gates = {
        "truncation": truncation["missing"] == 0 and truncation["different"] == 0,
        "next_spot": passed("next_spot"),
        "next_leverage": passed("next_leverage"),
    }
    columns = np.column_stack([ts, side, *(variants[name] for name in TRADE_COLUMNS)])
    np.savetxt(
        trades_path.with_name(f"{trades_path.stem}_share{share}.csv"),
        columns,
        delimiter=",",
        header=",".join(["ts_ms", "side", *TRADE_COLUMNS]),
        comments="",
        fmt=["%d", "%d", *["%.4f"] * len(TRADE_COLUMNS)],
    )
    return {
        "share": share,
        "boundary_ms": end_ms,
        "test_days": days,
        "truncation": truncation,
        "signals": int(signal.sum()),
        "signals_long": int((side > 0).sum()),
        "dropped_without_label": dropped,
        "filled_entry_share": float((~traded).mean()),
        "filled_exit_share": float((~traded_exit).mean()),
        "z": judge.z,
        "gates": gates,
        "pass": all(gates.values()),
        "costs": costs,
    }


# {
#   "責務": {"main": "監査を実行してJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(
        description="急落後の反発(XRP)を、先読みと古い値の点で監査します"
    )
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--predict-config", type=Path, default=Path("config/predict.toml"))
    parser.add_argument("--config", type=Path, default=Path("config/r38_xrp_rebound_audit.toml"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    config = load_predict_config(args.predict_config)
    cut = int(np.datetime64(setup["cutoff"], "ms").astype("int64"))
    with Store(args.db) as store:
        frame, scored = _run(store, config, setup)
        print("全部のデータの予測が終わりました", flush=True)
        short_frame, short_scored = _run(store, config, setup, cut)
    before = cut - DAY_MS
    truncation = mismatch(
        (frame.ts_ms, scored.score),
        (short_frame.ts_ms, short_scored.score),
        before,
        setup["tolerance"],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trades = args.out.with_name("r38_trades")
    found = _evaluate(setup["share"], frame, scored, truncation, args.db, config, setup, trades)
    found["report"] = [
        _evaluate(share, frame, scored, truncation, args.db, config, setup, trades)
        for share in setup["report_shares"]
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    for item in (found, *found["report"]):
        head = {k: v for k, v in item.items() if k not in ("costs", "report")}
        print(json.dumps(head, ensure_ascii=False))
        for name, row in item["costs"][str(setup["judge_cost_bp"])].items():
            print(name, {k: v for k, v in row.items() if k != "by_year"})


if __name__ == "__main__":
    main()
