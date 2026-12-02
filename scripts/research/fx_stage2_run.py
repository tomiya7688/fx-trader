# {
#   "責務": {"fx_stage2_run": "固定した2段目の決まり(FX1・FX3・FX4)を全部測り、期間ごとの成績と合否を書く"},
#   "処理": [
#     "config/fx_stage2.toml を読む",
#     "銘柄ごとにFXCMの買値と売値の1分足を読み、合図を作り、損益を分解する",
#     "発見・確認・直近の期間ごとに成績を出し、事前の合否を当てる",
#     "results/fx_stage2/summary.json に書き、表を表示する"
#   ],
#   "引数": {"--db": "1分足の保存先", "--aux-db": "日足(yahoo_1d)の保存先", "--cache": "控えのフォルダ"},
#   "補足": ["設計: docs/features/fx-stage2-flows.md"]
# }
import argparse
import datetime as dt
import json
import sqlite3
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.events.calendar import load_events
from fx_trader.flows.analyze import bonferroni_t, summary
from fx_trader.flows.calendar import local_ms
from fx_trader.flows.prices import load_quotes
from fx_trader.flows.stage2 import (
    day_number,
    month_end_days,
    month_end_hedge_signals,
    release_drift_signals,
    signal_trades,
    tokyo_fade_signals,
)

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"_closes": "日足の終値を、日付と値の列で読む"},
#   "引数": {"db": "保存先", "symbol": "銘柄"},
#   "戻り値": ["日付の一覧", "終値の配列"]
# }
def _closes(db: Path, symbol: str) -> tuple[list[dt.date], np.ndarray]:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            # 取得元yahoo_1dの足は日足(足の長さの列は1mで保存されている)
            "SELECT start_ms, CAST(close AS REAL) FROM bars WHERE source='yahoo_1d' AND symbol=? "
            "ORDER BY start_ms",
            (symbol,),
        ).fetchall()
    dates = [dt.datetime.fromtimestamp(ms / 1000, dt.UTC).date() for ms, _ in rows]
    return dates, np.array([value for _, value in rows], dtype=np.float64)


# {
#   "責務": {"_by_period": "取引を期間に分け、各期間の成績と損益の分解を返す"},
#   "引数": {"trades": "Trades", "periods": "期間の名前→(始め, 終わり)"},
#   "戻り値": {"table": "期間の名前→成績"}
# }
def _by_period(trades, periods: dict[str, tuple[dt.date, dt.date]]) -> dict:
    table = {}
    for name, (start, end) in periods.items():
        keep = (trades.day >= (start - dt.date(1970, 1, 1)).days) & (
            trades.day < (end - dt.date(1970, 1, 1)).days
        )
        row = summary(trades.day[keep], trades.net[keep])
        if keep.any():
            row["gross"] = float(trades.gross[keep].mean())
            row["spread_cost"] = float(trades.spread[keep].mean())
            row["fee"] = float(trades.fee[keep].mean())
        table[name] = row
    both = np.zeros(trades.day.shape, dtype=bool)
    for name in ("confirm", "recent"):
        start, end = periods[name]
        both |= (trades.day >= (start - dt.date(1970, 1, 1)).days) & (
            trades.day < (end - dt.date(1970, 1, 1)).days
        )
    table["confirm+recent"] = summary(trades.day[both], trades.net[both])
    return table


# {
#   "責務": {"_verdict": "事前に固定した合否を当てる"},
#   "処理": ["確認と直近の平均が両方とも正で、合わせたt値が補正の値以上なら合格"],
#   "引数": {"table": "期間ごとの成績", "need_t": "補正したt値"},
#   "戻り値": {"passed": "合格ならTrue"}
# }
def _verdict(table: dict, need_t: float) -> bool:
    confirm, recent, both = table["confirm"], table["recent"], table["confirm+recent"]
    if not confirm.get("n") or not recent.get("n"):
        return False
    return confirm["mean"] > 0 and recent["mean"] > 0 and both.get("t", 0.0) >= need_t


# {
#   "責務": {"main": "全部の決まりを測って書く"},
#   "副作用": {"ファイル": "results/fx_stage2/summary.json と控え"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--aux-db", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "fx_stage2")
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config" / "fx_stage2.toml").read_text(encoding="utf-8"))
    periods = {
        name: (dt.date.fromisoformat(a), dt.date.fromisoformat(b))
        for name, (a, b) in config["periods"].items()
    }
    first, last = periods["discovery"][0], periods["recent"][1]
    start_ms = int(dt.datetime.combine(first, dt.time(), dt.UTC).timestamp() * 1000)
    end_ms = int(dt.datetime.combine(last, dt.time(), dt.UTC).timestamp() * 1000)
    fee = float(config["fee_bp"])
    need_t = bonferroni_t(int(config["trials"]))
    quotes = {}

    def q(pair: str):
        if pair not in quotes:
            quotes[pair] = load_quotes(
                args.db, config["source"], pair, start_ms, end_ms, args.cache
            )
        return quotes[pair]

    results: dict = {"need_t": need_t, "fixed_on": config["fixed_on"], "rules": {}}

    # FX1
    spec = config["month_end_hedge"]
    days = month_end_days(first, last)
    us = _closes(args.aux_db, spec["us_index"])
    for pair, index in spec["pairs"].items():
        foreign = _closes(args.aux_db, index)
        side, diff = month_end_hedge_signals(days, us, foreign, pair.startswith("USD_"))
        entry = local_ms(days, spec["entry"], spec["tz"])
        leave = local_ms(days, spec["exit"], spec["tz"])
        numbers = day_number(days)
        trades = signal_trades(q(pair), numbers, entry, leave, side, fee)
        # 対照: 条件なしでいつもドル売り
        always = np.full(len(days), -1 if pair.startswith("USD_") else 1)
        control = signal_trades(q(pair), numbers, entry, leave, always, fee)
        table = _by_period(trades, periods)
        results["rules"][f"FX1:{pair}"] = {
            "periods": table,
            "control_always_usd_sell": _by_period(control, periods),
            "passed": _verdict(table, need_t),
        }

    # FX3
    spec = config["release_drift"]
    events = load_events(ROOT / "config" / "events" / "calendar.csv")
    for kind in spec["kinds"]:
        times = np.array(
            [
                e.ts_ms
                for e in events
                if e.kind == kind and e.time_known and start_ms <= e.ts_ms < end_ms
            ],
            dtype=np.int64,
        )
        numbers = (times + 9 * 3_600_000) // 86_400_000
        for pair in spec["pairs"]:
            for hold in spec["hold_min"]:
                side, entry, leave = release_drift_signals(
                    q(pair), times, spec["observe_min"], spec["entry_delay_min"], hold
                )
                trades = signal_trades(q(pair), numbers, entry, leave, side, fee)
                table = _by_period(trades, periods)
                results["rules"][f"FX3:{kind}:{pair}:{hold}m"] = {
                    "periods": table,
                    "passed": _verdict(table, need_t),
                }

    # FX4
    spec = config["tokyo_fade"]
    skip = {
        dt.datetime.fromtimestamp((e.ts_ms + 9 * 3_600_000) / 1000, dt.UTC).date()
        for e in events
        if e.kind in spec["skip_kinds"]
    }
    weekdays = [
        first + dt.timedelta(days=i)
        for i in range((last - first).days)
        if (first + dt.timedelta(days=i)).weekday() < 5
    ]
    for pair in spec["pairs"]:
        side, entry, leave, _ = tokyo_fade_signals(
            q(pair),
            weekdays,
            spec["start"],
            spec["observe"],
            spec["entry"],
            spec["exit"],
            int(spec["lookback_days"]),
            skip,
        )
        trades = signal_trades(q(pair), day_number(weekdays), entry, leave, side, fee)
        table = _by_period(trades, periods)
        results["rules"][f"FX4:{pair}"] = {"periods": table, "passed": _verdict(table, need_t)}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"補正したt値の基準: {need_t:.2f}")
    for name, item in results["rules"].items():
        cells = []
        for period in ("discovery", "confirm", "recent", "confirm+recent"):
            row = item["periods"][period]
            if row.get("n"):
                cells.append(
                    f"{period} n={row['n']} 平均{row['mean']:+.2f}bp t={row['t']:.2f} "
                    f"日勝{row['day_win']:.0%}"
                )
            else:
                cells.append(f"{period} n=0")
        print(f"{name}: {'合格' if item['passed'] else '不合格'} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
