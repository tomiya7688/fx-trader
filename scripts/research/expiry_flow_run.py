# {
#   "責務": {"expiry_flow_run": "金曜の満期の時刻の前後の固定した3版を測り、合否と円を書く"},
#   "補足": ["設計と合否は docs/features/expiry-flow.md。固定値は config/expiry_flow.toml"]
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

from fx_trader.analysis import inference_overfit as io
from fx_trader.costs.canonical import load_cost_model
from fx_trader.flows import expiry

DAY_MS = 86_400_000
WINDOWS = (90, 180, 365)


# {
#   "責務": {"_ms": "日の始まり(UTC)のミリ秒"},
#   "引数": {"day": "日"},
#   "戻り値": ["ミリ秒"]
# }
def _ms(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"load_book": "1銘柄の1分足の始値を読む"},
#   "引数": {"db": "保存先", "rule": "固定値", "symbol": "銘柄"},
#   "戻り値": ["(分の開始ミリ秒, 始値)"]
# }
def load_book(db: Path, rule: dict, symbol: str):
    low = _ms(dt.date.fromisoformat(rule["first"]) - dt.timedelta(days=8))
    high = _ms(dt.date.fromisoformat(rule["last"]) + dt.timedelta(days=2))
    with closing(sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, open FROM bars WHERE source=? AND symbol=? AND timeframe='1m'"
            " AND price_type=? AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (rule["source"], symbol, rule["price_type"], low, high),
        ).fetchall()
    return (
        np.array([r[0] for r in rows], dtype=np.int64),
        np.array([float(r[1]) for r in rows]),
    )


# {
#   "責務": {"costs": "版と銘柄ごとの往復の費用(bp)を費用の正本から出す"},
#   "引数": {"rule": "固定値", "quantile": "価格差の分位"},
#   "戻り値": ["版→銘柄の順の費用の列"]
# }
def costs(rule: dict, quantile: str) -> dict:
    model = load_cost_model()
    coins = [s.split("_")[0] for s in rule["symbols"]]
    at = _ms(dt.date(2026, 11, 27)) + rule["hour_utc"] * expiry.HOUR_MS
    found = {}
    for name, spec in rule["variants"].items():
        start = at + spec["entry_min"] * expiry.MIN_MS
        hold = (spec["exit_min"] - spec["entry_min"]) * expiry.MIN_MS
        table = model.table(coins, at, 0, rule["notional_per_symbol_jpy"], quantile=quantile)
        carry = model.table(coins, start, hold, rule["notional_per_symbol_jpy"])["carry_bp"]
        found[name] = list((table["total_bp"] + carry).astype(float))
    return found


# {
#   "責務": {"placement": "1つの曜日と時刻の置き方の、日ごとの版別の費用の後の値"},
#   "引数": {"books": "銘柄ごとの足", "rule": "固定値", "cost": "版ごとの費用", "weekday": "曜日", "hour": "時"},
#   "戻り値": ["基準の時刻、日×版の値"]
# }
def placement(books: list, rule: dict, cost: dict, weekday: int, hour: int):
    at = expiry.anchors(
        dt.date.fromisoformat(rule["first"]),
        dt.date.fromisoformat(rule["last"]),
        weekday=weekday,
        hour=hour,
    )
    wait = rule["max_wait_min"] * expiry.MIN_MS
    columns = [
        expiry.combine([expiry.gross_bp(b, at, spec, wait) for b in books], cost[name])
        for name, spec in rule["variants"].items()
    ]
    return at, np.column_stack(columns)


# {
#   "責務": {"simple_t": "欠けを除いた列ごとの平均のt値"},
#   "引数": {"values": "日×版"},
#   "戻り値": ["版ごとのt値"]
# }
def simple_t(values: np.ndarray) -> np.ndarray:
    found = []
    for column in values.T:
        v = column[np.isfinite(column)]
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        found.append(float(v.mean() / sd * np.sqrt(len(v))) if sd > 0 else 0.0)
    return np.array(found)


# {
#   "責務": {"money": "週次の値の列を、元手の円と危険の指標にする"},
#   "引数": {"at": "基準の時刻", "net": "費用の後(bp)", "capital": "元手(円)", "years": "期間の年数"},
#   "戻り値": ["指標の対応"],
#   "補足": ["破産の確率は、週の値を塊で引き直した1年の道で、元手の2割を失う割合です"]
# }
def money(at: np.ndarray, net: np.ndarray, capital: float, years: float) -> dict:
    have = np.isfinite(net)
    at, net = at[have], net[have]
    ret = net / 1e4
    equity = capital * np.cumprod(1 + ret)
    peak = np.maximum.accumulate(np.maximum(equity, capital))
    down = ret[ret < 0]
    per_year = len(ret) / years
    sd = ret.std(ddof=1)
    downside = np.sqrt((np.minimum(ret, 0) ** 2).mean())
    rng = np.random.default_rng(0)
    paths = ret[io.stationary_bootstrap_indices(len(ret), 4.0, 10_000, rng)][:, : int(per_year)]
    lowest = (capital * np.cumprod(1 + paths, axis=1)).min(axis=1)
    age = (at.max() - at) / DAY_MS
    weight = 0.5 ** (age / 365)
    end = _ms(dt.date(2026, 12, 1))
    windows = {}
    for days in WINDOWS:
        v = net[at >= end - days * DAY_MS]
        windows[str(days)] = {
            "n": int(len(v)),
            "mean_bp": float(v.mean()),
            "total_yen": float(v.sum() * capital / 1e4),
        }
    calendar_year = at.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    return {
        "n": int(len(net)),
        "mean_bp": float(net.mean()),
        "sd_bp": float(net.std(ddof=1)),
        "hit_rate": float((net > 0).mean()),
        "yen_per_year": float(net.sum() * capital / 1e4 / years),
        "compound_per_year": float((equity[-1] / capital) ** (1 / years) - 1),
        "max_drawdown_yen": float((peak - equity).max()),
        "worst_yen": float(net.min() * capital / 1e4),
        "sharpe": float(ret.mean() / sd * np.sqrt(per_year)),
        "sortino": float(ret.mean() / downside * np.sqrt(per_year)) if len(down) else None,
        "p_lose_20pct_1y": float((lowest <= capital * 0.8).mean()),
        "halflife365_mean_bp": float((net * weight).sum() / weight.sum()),
        "windows": windows,
        "by_year_yen": {
            str(y): float(net[calendar_year == y].sum() * capital / 1e4)
            for y in np.unique(calendar_year)
        },
    }


# {
#   "責務": {"reversal_corr": "7:30から8:00の値動きと、その後1時間の値動きの相関"},
#   "引数": {"books": "足", "rule": "固定値", "weekdays": "曜日の列"},
#   "戻り値": ["件数と相関"]
# }
def reversal_corr(books: list, rule: dict, weekdays) -> dict:
    wait = rule["max_wait_min"] * expiry.MIN_MS
    before, after = [], []
    for weekday in weekdays:
        at = expiry.anchors(
            dt.date.fromisoformat(rule["first"]),
            dt.date.fromisoformat(rule["last"]),
            weekday=weekday,
            hour=rule["hour_utc"],
        )
        for book in books:
            before.append(
                expiry.gross_bp(book, at, {"side": 1, "entry_min": -30, "exit_min": 0}, wait)
            )
            after.append(
                expiry.gross_bp(book, at, {"side": 1, "entry_min": 1, "exit_min": 61}, wait)
            )
    x, y = np.concatenate(before), np.concatenate(after)
    have = np.isfinite(x) & np.isfinite(y)
    return {
        "n": int(have.sum()),
        "corr": float(np.corrcoef(x[have], y[have])[0, 1]),
        "abs_move_before_bp": float(np.abs(x[have]).mean()),
    }


# {
#   "責務": {"measure": "固定した版の測定と合否をまとめる"},
#   "引数": {"books": "銘柄ごとの足", "rule": "固定値"},
#   "戻り値": ["結果の対応"]
# }
def measure(books: list, rule: dict) -> dict:
    cost = costs(rule, "median")
    names = list(rule["variants"])
    capital = rule["capital_jpy"]
    first, last = (dt.date.fromisoformat(rule[k]) for k in ("first", "last"))
    years = ((last - first).days + 1) / 365.25
    t = np.zeros((168, len(names)))
    for weekday in range(7):
        for hour in range(24):
            t[weekday * 24 + hour] = simple_t(placement(books, rule, cost, weekday, hour)[1])
    at, net = placement(books, rule, cost, rule["weekday"], rule["hour_utc"])
    wide = placement(books, rule, costs(rule, "p75"), rule["weekday"], rule["hour_utc"])[1]
    full = net[np.isfinite(net).all(axis=1)]
    wolf = io.romano_wolf(full, b=10_000, mean_block=4.0, seed=0)
    calendar = expiry.calendar_p(t, rule["weekday"] * 24 + rule["hour_utc"])
    days = [dt.datetime.fromtimestamp(v / 1000, dt.UTC).date() for v in at]
    month_end = expiry.is_last_of_month(days)
    quarter_end = month_end & np.array([d.month % 3 == 0 for d in days])
    split = at >= _ms(dt.date(rule["split_year"], 1, 1))
    others = [
        placement(books, rule, cost, w, rule["hour_utc"])[1]
        for w in range(7)
        if w != rule["weekday"]
    ]
    sr = np.array([np.nanmean(c) / np.nanstd(c, ddof=1) for c in net.T])
    found = {}
    for k, name in enumerate(names):
        column = net[:, k]
        one = money(at, column, capital, years)
        clean = column[np.isfinite(column)]
        moments = (clean - clean.mean()) / clean.std()
        early, late = np.nanmean(column[~split]), np.nanmean(column[split])
        recent = one["windows"][str(rule["gate"]["recent_days"])]["mean_bp"]
        checks = {
            "romano_wolf": bool(
                clean.mean() > 0 and wolf["adj_p"][k] < rule["gate"]["p_romano_wolf"]
            ),
            "calendar": bool(calendar[k] < rule["gate"]["p_calendar"]),
            "both_halves": bool(early > 0 and late > 0),
            "recent": bool(recent > 0),
        }
        one.update(
            {
                "cost_bp": cost[name],
                "gross_mean_bp": float(clean.mean() + np.mean(cost[name])),
                "t": float(simple_t(net)[k]),
                "hac": io.hac_tstat(clean),
                "romano_wolf_adj_p": float(wolf["adj_p"][k]),
                "calendar_p": float(calendar[k]),
                "placements_t_above": int(
                    (t[:, k] >= t[rule["weekday"] * 24 + rule["hour_utc"], k]).sum()
                ),
                "dsr_3_trials": float(
                    io.dsr(
                        sr[k],
                        3,
                        float(sr.var(ddof=1)),
                        len(clean),
                        float((moments**3).mean()),
                        float((moments**4).mean()),
                    )
                ),
                "mean_before_split_bp": float(early),
                "mean_after_split_bp": float(late),
                "p75_spread_mean_bp": float(np.nanmean(wide[:, k])),
                "month_end": {
                    "n": int(np.isfinite(column[month_end]).sum()),
                    "mean_bp": float(np.nanmean(column[month_end])),
                },
                "quarter_end": {
                    "n": int(np.isfinite(column[quarter_end]).sum()),
                    "mean_bp": float(np.nanmean(column[quarter_end])),
                },
                "other_weekdays_mean_bp": float(
                    np.nanmean(np.concatenate([o[:, k] for o in others]))
                ),
                "gate": checks,
                "passed": all(checks.values()),
            }
        )
        found[name] = one
    return {
        "first": rule["first"],
        "last": rule["last"],
        "weeks": int(len(at)),
        "variants": found,
        "reversal_corr": {
            "friday": reversal_corr(books, rule, [rule["weekday"]]),
            "other_weekdays": reversal_corr(
                books, rule, [w for w in range(7) if w != rule["weekday"]]
            ),
        },
        "best_placements": {
            name: [
                {"weekday": int(i // 24), "hour": int(i % 24), "t": float(t[i, k])}
                for i in np.argsort(-t[:, k])[:5]
            ]
            for k, name in enumerate(names)
        },
    }


# {
#   "責務": {"main": "測ってJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="金曜の満期の時刻の前後を測ります")
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--config", type=Path, default=Path("config/expiry_flow.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/expiry_flow.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rule = tomllib.loads(args.config.read_text(encoding="utf-8"))
    books = [load_book(args.db, rule, symbol) for symbol in rule["symbols"]]
    result = measure(books, rule)
    result["bars"] = {s: int(len(b[0])) for s, b in zip(rule["symbols"], books, strict=True)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, one in result["variants"].items():
        print(
            name,
            one["n"],
            round(one["mean_bp"], 2),
            round(one["yen_per_year"]),
            round(one["romano_wolf_adj_p"], 4),
            round(one["calendar_p"], 4),
            one["passed"],
        )


if __name__ == "__main__":
    main()
