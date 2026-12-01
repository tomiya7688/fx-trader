# ruff: noqa: E501
# {
#   "責務": {"flow_windows_run": "設定した時刻の流れを全部測り、分解、条件、時刻の形、条件つきの建て方をresults/flows/へ書く"},
#   "補足": ["設計は docs/features/flow-windows.md。評価用で、発注はしません"]
# }
import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows import analyze, calendar, conditional, features, prices, windows

EPOCH = dt.date(1970, 1, 1)
FEATURES = (
    "runup_60",
    "runup_180",
    "move_1d",
    "move_5d",
    "range_1d",
    "range_ratio",
    "spread",
    "gotobi",
    "month_end",
    "monday",
    "friday",
    "fiscal_month",
    "us_holiday",
    "runup_x_gotobi",
)


# {
#   "責務": {"_ms": "ISOの日付をUTCの0時のミリ秒にする"},
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def _ms(text: str) -> int:
    return int(dt.datetime.fromisoformat(text).replace(tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"_period_of": "日の番号に期間の名前を付ける"},
#   "引数": {"days": "日の番号", "periods": "名前→[開始, 終了]"},
#   "戻り値": {"found": "名前の列。どれでもなければ空"}
# }
def _period_of(days: np.ndarray, periods: dict) -> np.ndarray:
    found = np.full(days.shape, "", dtype="<U12")
    for name, (a, b) in periods.items():
        low = (dt.date.fromisoformat(a) - EPOCH).days
        high = (dt.date.fromisoformat(b) - EPOCH).days
        found[(days >= low) & (days <= high)] = name
    return found


# {
#   "責務": {"_day_flags": "日の番号ごとの暦の条件を作る"},
#   "引数": {"days": "日の番号", "market": "基準の市場"},
#   "戻り値": {"found": "名前→0か1の列"}
# }
def _day_flags(days: np.ndarray, market: str) -> dict[str, np.ndarray]:
    dates = [EPOCH + dt.timedelta(days=int(d)) for d in days]
    first, last = min(dates), max(dates)
    sets = {
        "gotobi": calendar.gotobi_days(first, last),
        "month_end": calendar.month_end_days(first, last, market),
        "us_holiday": calendar.holiday_dates(first, last, "US"),
    }
    found = {name: np.array([float(d in s) for d in dates]) for name, s in sets.items()}
    found["monday"] = np.array([float(d.weekday() == 0) for d in dates])
    found["friday"] = np.array([float(d.weekday() == 4) for d in dates])
    found["fiscal_month"] = np.array([float(d.month in (3, 9)) for d in dates])
    return found


# {
#   "責務": {"_rule_rows": "1つの決まりと1つの組の、取引と条件と時刻の形を作る"},
#   "引数": {"quotes": "Quotes", "spec": "設定の決まり", "start": "開始日", "end": "終了日", "fee": "片道の手数料(bp)", "offsets": "時刻の形のずれ"},
#   "戻り値": {"found": "列の辞書。取引が無ければNone"}
# }
def _rule_rows(
    quotes, spec: dict, start: dt.date, end: dt.date, fee: float, offsets
) -> dict | None:
    rule = windows.Rule(
        spec["name"], spec["anchor"], spec["tz"], spec["entry"], spec["exit"], spec["side"]
    )
    days = calendar.business_days(start, end, spec["market"])
    done = windows.trades(quotes, rule, days, fee_bp=fee)
    if done.net.size == 0:
        return None
    late = windows.trades(quotes, rule, days, delay_min=1, fee_bp=fee)
    delayed = dict(zip(late.day.tolist(), late.net.tolist(), strict=True))
    row = {
        "day": done.day,
        "entry_ms": done.entry_ms,
        "gross": done.gross,
        "spread_cost": done.spread,
        "fee": done.fee,
        "net": done.net,
        "net_late": np.array([delayed.get(int(d), np.nan) for d in done.day]),
    }
    row.update(features.entry_features(quotes, done.entry_ms))
    row.update(_day_flags(done.day, spec["market"]))
    row["runup_x_gotobi"] = row["runup_60"] * row["gotobi"]
    dates = [EPOCH + dt.timedelta(days=int(d)) for d in done.day]
    anchors = calendar.local_ms(dates, spec["anchor"], spec["tz"])
    row["path"] = windows.path_profile(quotes, anchors, offsets)
    return row


# {
#   "責務": {"_table": "期間ごとの、粗利、費用、差し引き、遅れた場合の成績を作る"},
#   "引数": {"row": "取引の列", "period": "期間の名前の列", "mask": "対象の行"},
#   "戻り値": {"found": "期間→成績"}
# }
def _table(row: dict, period: np.ndarray, mask: np.ndarray) -> dict:
    found = {}
    for name in dict.fromkeys(period[mask].tolist()):
        if not name:
            continue
        part = mask & (period == name)
        cell = analyze.summary(row["day"][part], row["net"][part])
        if cell["n"]:
            cell["gross"] = float(np.nanmean(row["gross"][part]))
            cell["spread_cost"] = float(np.nanmean(row["spread_cost"][part]))
            cell["fee"] = float(np.nanmean(row["fee"][part]))
            cell["gross_t"] = analyze.summary(row["day"][part], row["gross"][part])["t"]
            cell["net_late"] = float(np.nanmean(row["net_late"][part]))
        found[name] = cell
    return found


# {
#   "責務": {"_stack": "同じ決まりの組ごとの取引を、日の順に1つにする"},
#   "引数": {"rows": "組→取引の列"},
#   "戻り値": {"found": "まとめた列(pairの列つき)"}
# }
def _stack(rows: dict) -> dict:
    names = [k for k in next(iter(rows.values())) if k != "path"]
    found = {k: np.concatenate([r[k] for r in rows.values()]) for k in names}
    found["pair"] = np.concatenate([np.full(r["day"].size, p) for p, r in rows.items()])
    order = np.argsort(found["day"], kind="stable")
    return {k: v[order] for k, v in found.items()}


# {
#   "責務": {"_past_scale": "各日より前の正の期待の平均を返す(建てる量の基準)"},
#   "引数": {"edge": "期待(費用を引いた値)", "day": "日の番号(昇順)"},
#   "戻り値": {"scale": "基準の列"}
# }
def _past_scale(edge: np.ndarray, day: np.ndarray) -> np.ndarray:
    positive = np.where(np.isfinite(edge) & (edge > 0), edge, 0.0)
    count = np.cumsum(positive > 0)
    total = np.cumsum(positive)
    before = np.searchsorted(day, day, side="left") - 1
    found = np.where(before >= 0, total[before] / np.maximum(count[before], 1), 0.0)
    return np.where(found > 0, found, 1.0)


# {
#   "責務": {"_book": "選んだ取引を日ごとに足し、元本100万円あたりの円の成績にする"},
#   "引数": {"day": "日の番号", "pnl": "量を掛けた損益(bp)", "size": "量", "slots": "同時に持てる組の数"},
#   "戻り値": {"found": "成績"}
# }
def _book(day: np.ndarray, pnl: np.ndarray, size: np.ndarray, slots: int) -> dict:
    active = size > 0
    cell = analyze.summary(day[active], pnl[active] / slots)
    if cell["n"]:
        span = np.unique(day).size
        cell["active_share"] = float(cell["days"] / span)
        # 1bp は100万円で100円
        cell["yen_per_day_per_million"] = float(cell["total"] * 100 / span)
    return cell


# {
#   "責務": {"_slot_costs": "取引する場の、決まりと組ごとの価格差の費用の中央値を返す"},
#   "引数": {"venue_rows": "決まり→組→取引"},
#   "戻り値": {"found": "(決まり,組)→bp"}
# }
def _slot_costs(venue_rows: dict) -> dict:
    return {
        (rule, pair): float(np.nanmedian(row["spread_cost"] + row["fee"]))
        for rule, rows in venue_rows.items()
        for pair, row in rows.items()
    }


# {
#   "責務": {"main": "全部の決まりを測り、JSONと要約を書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["控えと結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="実需の時刻の流れを測ります")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_windows.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/flow_windows.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    periods = config["periods"]
    low, high, step = config["path_offsets"]
    offsets = np.arange(low, high + 1, step)

    loaded: dict = {}

    def quotes(side: str, pair: str):
        if (side, pair) not in loaded:
            m = config[side]
            loaded[side, pair] = prices.load_quotes(
                args.db, m["source"], pair, _ms(m["start"]), _ms(m["end"]), args.cache
            )
            print(f"loaded {m['source']} {pair} {loaded[side, pair].ts.size}", flush=True)
        return loaded[side, pair]

    def collect(side: str, spec: dict, pairs: list[str]) -> dict:
        m = config[side]
        start = dt.date.fromisoformat(m["start"])
        end = dt.date.fromisoformat(m["end"]) - dt.timedelta(days=1)
        found = {}
        for pair in pairs:
            row = _rule_rows(quotes(side, pair), spec, start, end, m["fee_bp"], offsets)
            if row is not None:
                found[pair] = row
        return found

    history = {spec["name"]: collect("history", spec, spec["pairs"]) for spec in config["rules"]}
    venue = {
        spec["name"]: collect("venue", spec, spec["pairs"] + spec.get("extra", []))
        for spec in config["rules"]
    }
    costs = _slot_costs(venue)
    result: dict = {"config_version": config["version"], "rules": {}}
    tests = 0
    book: dict = {
        k: []
        for k in (
            "day",
            "rule",
            "pair",
            "base",
            "pick",
            "sized",
            "venue_base",
            "venue_pick",
            "venue_sized",
            "venue_ok",
            "pick_size",
            "sized_size",
            "placebo",
        )
    }

    rng = np.random.default_rng(0)
    for spec in config["rules"]:
        name = spec["name"]
        out: dict = {"history": {}, "venue": {}, "best_window": {}, "conditions": {}}
        for pair, row in history[name].items():
            period = _period_of(row["day"], periods)
            masks = {
                "all": np.ones(period.size, bool),
                "gotobi": row["gotobi"] > 0,
                "non_gotobi": row["gotobi"] == 0,
                "month_end": row["month_end"] > 0,
            }
            if spec["market"] != "JP":
                masks = {k: v for k, v in masks.items() if k in ("all", "month_end")}
            out["history"][pair] = {k: _table(row, period, v) for k, v in masks.items()}
            tests += len(masks)
            # 時刻の選び直し: 発見の期間だけで選び、ほかの期間は同じ時刻を約定の価格で測る
            for kind, mask in masks.items():
                best = analyze.best_window(
                    row["path"], offsets, mask & (period == "discovery"), *config["best_len"]
                )
                if best["entry"] is None:
                    continue
                moved = dict(spec, entry=best["entry"], exit=best["exit"], side=best["side"])
                m = config["history"]
                again = _rule_rows(
                    quotes("history", pair),
                    moved,
                    dt.date.fromisoformat(m["start"]),
                    dt.date.fromisoformat(m["end"]) - dt.timedelta(days=1),
                    m["fee_bp"],
                    offsets,
                )
                vm = config["venue"]
                live = _rule_rows(
                    quotes("venue", pair),
                    moved,
                    dt.date.fromisoformat(vm["start"]),
                    dt.date.fromisoformat(vm["end"]) - dt.timedelta(days=1),
                    vm["fee_bp"],
                    offsets,
                )
                pick = {"gotobi": "gotobi", "month_end": "month_end"}.get(kind)
                keep = (
                    np.ones(again["day"].size, bool)
                    if kind == "all"
                    else (again["gotobi"] == 0 if kind == "non_gotobi" else again[pick] > 0)
                )
                cell = {
                    "chosen": best,
                    "history": _table(again, _period_of(again["day"], periods), keep),
                }
                if live is not None:
                    kept = (
                        np.ones(live["day"].size, bool)
                        if kind == "all"
                        else (live["gotobi"] == 0 if kind == "non_gotobi" else live[pick] > 0)
                    )
                    cell["venue"] = _table(live, np.full(live["day"].size, "venue"), kept).get(
                        "venue"
                    )
                out["best_window"].setdefault(pair, {})[kind] = cell
        for pair, row in venue[name].items():
            period = np.full(row["day"].size, "venue")
            masks = {"all": np.ones(period.size, bool)}
            if spec["market"] == "JP":
                masks["gotobi"] = row["gotobi"] > 0
                masks["non_gotobi"] = row["gotobi"] == 0
            masks["month_end"] = row["month_end"] > 0
            out["venue"][pair] = {k: _table(row, period, v).get("venue") for k, v in masks.items()}

        # 条件の表と、歩進の条件つきの建て方(組をまとめて学ぶ)
        pooled = _stack(history[name])
        period = _period_of(pooled["day"], periods)
        for feature in FEATURES:
            if feature in ("gotobi", "month_end", "monday", "friday", "fiscal_month", "us_holiday"):
                cells = {}
                for value in (0, 1):
                    part = pooled[feature] == value
                    cells[str(value)] = {
                        p: analyze.summary(
                            pooled["day"][part & (period == p)],
                            pooled["gross"][part & (period == p)],
                        )
                        for p in periods
                    }
                out["conditions"][feature] = {"flag": cells}
            else:
                out["conditions"][feature] = analyze.condition_table(
                    pooled[feature], pooled["gross"], period, "discovery", bins=5
                )
            tests += 1
        x = np.column_stack([pooled[f] for f in FEATURES])
        pred = conditional.walk_forward(
            x, pooled["gross"], pooled["day"], config["warm_days"], config["step_days"]
        )
        shuffled = rng.permutation(pooled["gross"])
        fake = conditional.walk_forward(
            x, shuffled, pooled["day"], config["warm_days"], config["step_days"]
        )
        # 建てる判断: 予想の粗利 - 取引する場で見込む費用
        cost = np.array([costs.get((name, p), np.nan) for p in pooled["pair"]])
        edge = pred - cost
        net_venue_cost = pooled["gross"] - cost
        size = conditional.size_from_prediction(edge, _past_scale(edge, pooled["day"]))
        take = (np.nan_to_num(edge, nan=-1.0) > 0).astype(float)
        fake_take = (np.nan_to_num(fake - cost, nan=-1.0) > 0).astype(float)
        scored = np.isfinite(pred) & np.isfinite(cost)
        live = _stack(venue[name])
        live_net = {
            (int(d), p): n for d, p, n in zip(live["day"], live["pair"], live["net"], strict=True)
        }
        venue_net = np.array(
            [
                live_net.get((int(d), p), np.nan)
                for d, p in zip(pooled["day"], pooled["pair"], strict=True)
            ]
        )
        slots = len(spec["pairs"])
        compare = {}
        for p in periods:
            part = scored & (period == p)
            compare[p] = {
                "unconditional": _book(
                    pooled["day"][part], net_venue_cost[part], np.ones(part.sum()), slots
                ),
                "conditional": _book(
                    pooled["day"][part], (take * net_venue_cost)[part], take[part], slots
                ),
                "sized": _book(
                    pooled["day"][part], (size * net_venue_cost)[part], size[part], slots
                ),
                "placebo": _book(
                    pooled["day"][part], (fake_take * net_venue_cost)[part], fake_take[part], slots
                ),
            }
            tests += 1
        part = scored & np.isfinite(venue_net)
        compare["venue_executable"] = {
            "unconditional": _book(
                pooled["day"][part], venue_net[part], np.ones(part.sum()), slots
            ),
            "conditional": _book(pooled["day"][part], (take * venue_net)[part], take[part], slots),
            "sized": _book(pooled["day"][part], (size * venue_net)[part], size[part], slots),
        }
        out["conditional"] = compare
        out["venue_cost_bp"] = {p: costs.get((name, p)) for p in spec["pairs"]}
        result["rules"][name] = out
        for key, value in (
            ("day", pooled["day"]),
            ("rule", np.full(pooled["day"].size, name)),
            ("pair", pooled["pair"]),
            ("base", net_venue_cost),
            ("pick", take * net_venue_cost),
            ("sized", size * net_venue_cost),
            ("venue_base", venue_net),
            ("venue_pick", take * venue_net),
            ("venue_sized", size * venue_net),
            ("venue_ok", scored & np.isfinite(venue_net)),
            ("pick_size", take * scored),
            ("sized_size", size * scored),
            ("placebo", fake_take * scored),
        ):
            book[key].append(value)
        print(f"done {name}", flush=True)

    # 全部の決まりを束ねた日の損益。1枠は元本の1/組数の合計
    joined = {k: np.concatenate(v) for k, v in book.items()}
    slots = sum(len(spec["pairs"]) for spec in config["rules"])
    period = _period_of(joined["day"], periods)
    total: dict = {}
    for p in periods:
        part = (period == p) & np.isfinite(joined["base"])
        total[p] = {
            "conditional": _book(
                joined["day"][part], joined["pick"][part], joined["pick_size"][part], slots
            ),
            "sized": _book(
                joined["day"][part], joined["sized"][part], joined["sized_size"][part], slots
            ),
            "placebo": _book(
                joined["day"][part],
                (joined["placebo"] * joined["base"])[part],
                joined["placebo"][part],
                slots,
            ),
        }
    part = joined["venue_ok"].astype(bool)
    total["venue_executable"] = {
        "conditional": _book(
            joined["day"][part], joined["venue_pick"][part], joined["pick_size"][part], slots
        ),
        "sized": _book(
            joined["day"][part], joined["venue_sized"][part], joined["sized_size"][part], slots
        ),
    }
    result["book"] = total
    result["tests"] = tests
    result["bonferroni_t"] = analyze.bonferroni_t(tests)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out} tests={tests} t_needed={result['bonferroni_t']:.2f}")


if __name__ == "__main__":
    main()
