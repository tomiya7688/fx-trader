# {
#   "責務": {"flow_rollover_run": "暗号資産のレバレッジ手数料の時刻の前後を、費用と現物との差に分けて測る"},
#   "補足": ["決まり、期間、費用は config/flow_rollover.toml に固定してあります。発注はしません"]
# }
import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows import analyze, rollover
from fx_trader.flows.calendar import local_ms
from fx_trader.flows.windows import Rule, path_profile, trades

_BASKET = ("BTC", "ETH", "XRP")


# {
#   "責務": {"_periods": "日の番号に、期間の名前を付ける"},
#   "引数": {"day": "日の番号の列", "periods": "名前ごとの[開始, 終了]"},
#   "戻り値": {"found": "名前の列。どれにも入らなければ空文字"}
# }
def _periods(day: np.ndarray, periods: dict) -> np.ndarray:
    found = np.full(day.size, "", dtype=object)
    for name, (first, last) in periods.items():
        low = (dt.date.fromisoformat(first) - dt.date(1970, 1, 1)).days
        high = (dt.date.fromisoformat(last) - dt.date(1970, 1, 1)).days
        found[(day >= low) & (day <= high)] = name
    return found


# {
#   "責務": {"_split": "期間ごとの成績を出す"},
#   "引数": {"day": "日の番号", "value": "損益(bp)", "periods": "期間"},
#   "戻り値": {"found": "期間の名前ごとの成績"}
# }
def _split(day: np.ndarray, value: np.ndarray, periods: dict) -> dict:
    names = _periods(day, periods)
    return {n: analyze.summary(day[names == n], value[names == n]) for n in periods}


# {
#   "責務": {"_pool": "銘柄ごとの取引を、日ごとの平均の束にする"},
#   "引数": {"parts": "(日, 損益)の列"},
#   "戻り値": ["日の番号", "束の損益"]
# }
def _pool(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    day = np.concatenate([d for d, _ in parts])
    value = np.concatenate([v for _, v in parts])
    unique, place = np.unique(day, return_inverse=True)
    return unique, np.bincount(place, weights=value) / np.bincount(place)


# {
#   "責務": {"main": "銘柄ごとと束で、決まり、時刻の対照、条件、時刻の形を測って書く"},
#   "処理": [
#     "レバレッジと現物の始値を読み、差の列を作る",
#     "決まりごとに、費用を引いたレバレッジの損益と、費用の無い差の動きを測る",
#     "差の動きは、基準の時刻を0時から23時へ動かした対照と比べる",
#     "上乗せの正負で向きを決める版と、建てる前の値の区切りを測る"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果と、束の日の流れを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="レバレッジ手数料の時刻の前後を測ります")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_rollover.toml"))
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/flows/rollover.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    periods, tz, anchor = setup["periods"], setup["tz"], setup["anchor"]
    first, last = dt.date.fromisoformat(setup["start"]), dt.date.fromisoformat(setup["end"])
    days = [first + dt.timedelta(days=k) for k in range((last - first).days + 1)]
    low = int(local_ms([first], "00:00", tz)[0]) - rollover.DAY_MS * 40
    high = int(local_ms([last], "00:00", tz)[0]) + rollover.DAY_MS * 2
    rules = [Rule(r["name"], anchor, tz, r["entry"], r["exit"], r["side"]) for r in setup["rules"]]
    result = {"registered": setup["registered"], "symbols": {}, "basket": {}, "hours": {}}
    keep: dict = {}
    offsets = np.arange(-180, 181, 15)
    for item in setup["symbols"]:
        name = item["name"]
        leverage = rollover.load_trades(
            args.db, setup["source"], item["leverage"], low, high, args.cache
        )
        spot = rollover.load_trades(args.db, setup["source"], item["spot"], low, high, args.cache)
        priced = rollover.with_cost(*leverage, item["cost_bp"])
        ratio = rollover.basis(leverage, spot)
        cell = {"minutes": {"leverage": int(leverage[0].size), "basis": int(ratio.ts.size)}}
        stored = {"ratio": ratio}
        for rule in rules:
            own = trades(priced, rule, days)
            gap = trades(ratio, rule, days)
            stored[rule.name] = (own.day, own.net)
            stored[f"gap:{rule.name}"] = (gap.day, gap.gross)
            cell[rule.name] = {
                "net": _split(own.day, own.net, periods),
                "net_cost2x": _split(own.day, own.net - item["cost_bp"], periods),
                "gross": _split(own.day, own.gross, periods),
                "basis": _split(gap.day, gap.gross, periods),
            }
            if rule.side > 0:
                continue
            # 上乗せの正負で向きを決める版。上乗せは入りより前の分だけで測ります
            when = gap.entry_ms - setup["condition_lag_min"] * 60_000
            high_side = rollover.premium(ratio, when, setup["premium_days"])
            sign = np.where(high_side > 0, 1.0, -1.0)
            sign[~np.isfinite(high_side)] = np.nan
            signed_gap = sign * gap.gross
            at = np.searchsorted(own.day, gap.day)
            at = np.minimum(at, own.day.size - 1)
            match = own.day[at] == gap.day
            cost = np.full(gap.day.size, float(item["cost_bp"]))
            # own は売りの損益です。買いに直す時は、費用の前の値の符号を反転します
            signed_net = np.where(match, sign * own.gross[at] - cost, np.nan)
            stored[f"signed:{rule.name}"] = (gap.day, signed_net)
            stored[f"signed_gap:{rule.name}"] = (gap.day, signed_gap)
            cell[f"premium_signed_{rule.name}"] = {
                "net": _split(gap.day, signed_net, periods),
                "basis": _split(gap.day, signed_gap, periods),
                "premium_table": analyze.condition_table(
                    high_side, gap.gross, _periods(gap.day, periods), "discovery"
                ),
            }
        anchors = local_ms(days, anchor, tz)
        shape = path_profile(ratio, anchors, offsets)
        named = _periods(anchors // rollover.DAY_MS + 1, periods)
        cell["basis_path"] = {
            n: [round(float(v), 3) for v in np.nanmean(shape[named == n], axis=0)] for n in periods
        }
        result["symbols"][name] = cell
        keep[name] = stored
        print(f"done {name}", flush=True)
    result["offsets"] = offsets.tolist()
    keys = [k for k in keep[_BASKET[0]] if k != "ratio"]
    for key in keys:
        day, value = _pool([keep[n][key] for n in _BASKET])
        result["basket"][key] = _split(day, value, periods)
    # 時刻の対照: 同じ決まりを、毎時の基準に当てた時の、差の動きの束
    for hour in range(24):
        cell = {}
        for rule in rules:
            moved = Rule(rule.name, f"{hour:02d}:00", tz, rule.entry_min, rule.exit_min, rule.side)
            parts = []
            for name in _BASKET:
                gap = trades(keep[name]["ratio"], moved, days)
                parts.append((gap.day, gap.gross))
            cell[rule.name] = _split(*_pool(parts), periods)
        result["hours"][str(hour)] = cell
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, cell in result["basket"].items():
        line = " ".join(
            f"{n}:{c.get('mean', float('nan')):+.2f}({c.get('t', 0):+.1f})" for n, c in cell.items()
        )
        print(f"{key:24s} {line}")
    for rule in rules:
        order = sorted(
            range(24),
            key=lambda h: -result["hours"][str(h)][rule.name]["discovery"].get("mean", -1e9),
        )
        ranks = [
            sorted(
                range(24), key=lambda h: -result["hours"][str(h)][rule.name][n].get("mean", -1e9)
            ).index(6)
            + 1
            for n in periods
        ]
        print(f"{rule.name}: 6時の順位(24中、発見/確認/直近)={ranks} 発見の上位3時刻={order[:3]}")


if __name__ == "__main__":
    main()
