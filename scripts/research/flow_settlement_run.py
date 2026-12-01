# ruff: noqa: E501
# {
#   "責務": {"flow_settlement_run": "仲値の直後の戻り(決済日の売り)を、分と秒の形、遅れ、通貨の束、年ごとに崩れないか調べる"},
#   "補足": [
#     "窓(基準から0分で入り15分で出る、売り)は、flow_windows_runが2012-2018年のドル円の五十日だけで選んだものです",
#     "ほかの通貨へ広げることと束は、GMOの結果を見た後で決めたため、初めて見る値ではありません"
#   ]
# }
import argparse
import datetime as dt
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from fx_trader.flows import analyze, calendar, conditional, features, prices, windows

EPOCH = dt.date(1970, 1, 1)
JPY = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CHF_JPY", "CAD_JPY", "NZD_JPY")
FIRST = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY")
SPANS = {
    "discovery": ("fxcm", "2012-01-01", "2018-12-31", FIRST, 0.0),
    "confirm": ("fxcm", "2019-01-01", "2022-12-31", FIRST, 0.0),
    "recent": ("fxcm", "2023-01-01", "2026-11-30", FIRST, 0.0),
    "venue": ("gmo_fx", "2023-10-28", "2026-11-30", JPY, 0.2),
}
HOLDS = ((0, 5), (0, 15), (0, 30), (0, 60), (-1, 15), (1, 15), (2, 15), (3, 15))


# {
#   "責務": {"_ms": "日付の0時(UTC)をミリ秒にする"},
#   "引数": {"day": "日付"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def _ms(day: dt.date) -> int:
    return int(dt.datetime.combine(day, dt.time(), dt.UTC).timestamp() * 1000)


# {
#   "責務": {"_basket": "日ごとに、そろう通貨の差し引きを平均して1日1回の損益にする"},
#   "引数": {"parts": "通貨ごとのTrades", "pick": "使う通貨"},
#   "戻り値": ["日の番号", "束の差し引き"]
# }
def _basket(parts: dict, pick) -> tuple[np.ndarray, np.ndarray]:
    days = np.concatenate([parts[p].day for p in pick])
    net = np.concatenate([parts[p].net for p in pick])
    unique, place = np.unique(days, return_inverse=True)
    return unique, np.bincount(place, weights=net) / np.bincount(place)


# {
#   "責務": {"_seconds": "秒の気配の記録から、仲値の前後の中値の動きと価格差の平均を返す"},
#   "補足": ["日が少ないうちは値を出さず、日数だけを返します(公開する結果に実データを残さないためです)"],
#   "引数": {"db": "価格の保存先"},
#   "戻り値": {"found": "日数と、5日以上ある時の各秒の平均の動き(bp)と価格差(bp)"}
# }
def _seconds(db: Path) -> dict:
    marks = (-60, -10, 0, 2, 5, 10, 30, 60, 180, 300, 600, 900)
    found = {}
    zone = ZoneInfo("Asia/Tokyo")
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        span = link.execute(
            "SELECT min(ts_ms), max(ts_ms) FROM quotes WHERE source='gmo_fx' AND symbol='USD_JPY'"
        ).fetchone()
        day = dt.datetime.fromtimestamp(span[0] / 1000, zone).date()
        while _ms(day) <= span[1]:
            anchor = int(dt.datetime.combine(day, dt.time(9, 55), zone).timestamp() * 1000)
            rows = {}
            for mark in marks:
                at = anchor + mark * 1000
                hit = link.execute(
                    "SELECT CAST(bid AS REAL), CAST(ask AS REAL) FROM quotes WHERE source='gmo_fx' AND symbol='USD_JPY' "
                    "AND ts_ms<=? AND ts_ms>? ORDER BY ts_ms DESC LIMIT 1",
                    (at, at - 10_000),
                ).fetchone()
                if hit:
                    rows[mark] = hit
            if 0 in rows and len(rows) > 4:
                base = sum(rows[0]) / 2
                found[day.isoformat()] = {
                    str(m): [
                        round((sum(v) / 2 / base - 1) * 1e4, 2),
                        round((v[1] - v[0]) / base * 1e4, 2),
                    ]
                    for m, v in rows.items()
                }
            day += dt.timedelta(days=1)
    if len(found) < 5:
        return {"days": len(found)}
    mean = {}
    for m in map(str, marks):
        have = [v[m] for v in found.values() if m in v]
        if len(have) >= 5:
            mean[m] = [round(sum(c) / len(have), 2) for c in zip(*have, strict=True)]
    return {"days": len(found), "mean": mean}


# {
#   "責務": {"_conditions": "決済日の束の損益を、建てる前の値で区切り、条件つきの量が同じ量より良いかを調べる"},
#   "処理": [
#     "narrowの束(0分で入り15分で出る)の日ごとの損益に、ドル円の建てる前の値と暦を付ける",
#     "区切りは2012-2018年で決める",
#     "FXCMの2012年から順に、過去だけで期待損益を学び、量を決める。GMOの日は同じ予想を当てる",
#     "同じ量と条件つきの量を、量の平均をそろえて比べる"
#   ],
#   "引数": {"db": "価格の保存先", "cache": "控え"},
#   "戻り値": {"found": "区切りの表と比較"}
# }
def _conditions(db: Path, cache: Path) -> dict:
    rows = []
    for name, (source, a, b, pairs, fee) in SPANS.items():
        start, end = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
        whole = ("2012-01-01", "2026-12-01") if source == "fxcm" else ("2023-10-28", "2026-12-01")
        ends = calendar.month_end_days(start, end, "JP")
        gotobi = calendar.gotobi_days(start, end)
        closed = calendar.holiday_dates(start, end, "US")
        days = [d for d in calendar.business_days(start, end, "JP") if d in gotobi or d in ends]
        loaded = {
            p: prices.load_quotes(
                db,
                source,
                p,
                _ms(dt.date.fromisoformat(whole[0])),
                _ms(dt.date.fromisoformat(whole[1])),
                cache,
            )
            for p in pairs
            if p in ("USD_JPY", "EUR_JPY", "GBP_JPY", "CHF_JPY")
        }
        rule = windows.Rule("settle", "09:55", "Asia/Tokyo", 0, 15, -1)
        parts = {p: windows.trades(q, rule, days, fee_bp=fee) for p, q in loaded.items()}
        day, net = _basket(parts, tuple(parts))
        dates = [EPOCH + dt.timedelta(days=int(d)) for d in day]
        entry = calendar.local_ms(dates, "09:55", "Asia/Tokyo")
        found = features.entry_features(loaded["USD_JPY"], entry)
        found["weekday"] = np.array([d.weekday() for d in dates], dtype=float)
        found["month_end"] = np.array([float(d in ends) for d in dates])
        found["us_holiday"] = np.array([float(d in closed) for d in dates])
        found.update(day=day, net=net, span=np.full(day.size, name))
        rows.append(found)
    all_rows = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    names = ("runup_60", "runup_180", "move_1d", "move_5d", "range_1d", "range_ratio", "spread")
    history = all_rows["span"] != "venue"
    tables = {
        n: analyze.condition_table(
            all_rows[n], all_rows["net"], all_rows["span"], "discovery", bins=3
        )
        for n in names
    }
    for n, values in (("weekday", range(5)), ("month_end", (0, 1)), ("us_holiday", (0, 1))):
        tables[n] = {
            str(v): {
                s: analyze.summary(all_rows["day"][m], all_rows["net"][m])
                for s in SPANS
                for m in [(all_rows[n] == v) & (all_rows["span"] == s)]
            }
            for v in values
        }
    x = np.column_stack(
        [all_rows[n] for n in names + ("month_end", "us_holiday")]
        + [all_rows["weekday"] == v for v in range(5)]
    ).astype(float)
    pred = np.full(all_rows["net"].size, np.nan)
    pred[history] = conditional.walk_forward(
        x[history], all_rows["net"][history], all_rows["day"][history], 1095, 91
    )
    known = dict(zip(all_rows["day"][history].tolist(), pred[history].tolist(), strict=True))
    pred[~history] = [known.get(int(d), np.nan) for d in all_rows["day"][~history]]
    compare = {}
    for s in ("confirm", "recent", "venue"):
        m = (all_rows["span"] == s) & np.isfinite(pred)
        weight = np.clip(pred[m], 0, None)
        weight = np.minimum(weight / max(weight.mean(), 1e-9), 3.0)
        compare[s] = {
            "flat": analyze.summary(all_rows["day"][m], all_rows["net"][m]),
            "sized": analyze.summary(all_rows["day"][m], all_rows["net"][m] * weight),
            "rank_corr": float(
                np.corrcoef(pred[m].argsort().argsort(), all_rows["net"][m].argsort().argsort())[
                    0, 1
                ]
            ),
        }
    # 統合に渡す日の流れ。取引する場の価格がある日はそれを使い、前の日はFXCMの買値と売値を使う
    first_live = all_rows["day"][~history].min()
    use = np.where(history, all_rows["day"] < first_live, True)
    stream = sorted(zip(all_rows["day"][use].tolist(), all_rows["net"][use].tolist(), strict=True))
    return {"tables": tables, "compare": compare, "stream": stream}


# {
#   "責務": {"main": "分の形、保有と遅れの表、束の成績、年ごと、秒の形を書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["控えと結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="決済日の仲値の戻りを調べます")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/flows/settlement.json"))
    parser.add_argument("--stream", type=Path, default=Path("results/streams/flow_settlement.csv"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    offsets = np.array([-30, -15, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 15, 20, 30, 45, 60])
    result: dict = {"offsets": offsets.tolist(), "spans": {}}
    for name, (source, a, b, pairs, fee) in SPANS.items():
        start, end = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
        whole = ("2012-01-01", "2026-12-01") if source == "fxcm" else ("2023-10-28", "2026-12-01")
        days = calendar.business_days(start, end, "JP")
        gotobi = calendar.gotobi_days(start, end)
        ends = calendar.month_end_days(start, end, "JP")
        groups = {
            "settle": [d for d in days if d in gotobi or d in ends],
            "month_end": [d for d in days if d in ends],
            "gotobi_only": [d for d in days if d in gotobi and d not in ends],
            "other": [d for d in days if d not in gotobi and d not in ends],
        }
        loaded = {
            p: prices.load_quotes(
                args.db,
                source,
                p,
                _ms(dt.date.fromisoformat(whole[0])),
                _ms(dt.date.fromisoformat(whole[1])),
                args.cache,
            )
            for p in pairs
        }
        span: dict = {"path": {}, "holds": {}, "basket": {}}
        for group, chosen in groups.items():
            anchors = calendar.local_ms(chosen, "09:55", "Asia/Tokyo")
            span["path"][group] = {}
            for p, q in loaded.items():
                path = windows.path_profile(q, anchors, offsets)
                span["path"][group][p] = [round(float(v), 3) for v in np.nanmean(path, axis=0)]
            for enter, leave in HOLDS:
                rule = windows.Rule("settle", "09:55", "Asia/Tokyo", enter, leave, -1)
                parts = {p: windows.trades(q, rule, chosen, fee_bp=fee) for p, q in loaded.items()}
                key = f"{group}:{enter}:{leave}"
                span["holds"][key] = {p: analyze.summary(t.day, t.net) for p, t in parts.items()}
                for p, t in parts.items():
                    span["holds"][key][p]["gross"] = float(t.gross.mean())
                    span["holds"][key][p]["spread_cost"] = float(t.spread.mean())
                baskets = {
                    "all": tuple(loaded),
                    "narrow": tuple(
                        p for p in ("USD_JPY", "EUR_JPY", "GBP_JPY", "CHF_JPY") if p in loaded
                    ),
                    "usd": ("USD_JPY",),
                }
                span["basket"][key] = {}
                for label, pick in baskets.items():
                    day, net = _basket(parts, pick)
                    cell = analyze.summary(day, net)
                    years = {}
                    year = day.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
                    for y in np.unique(year):
                        one = analyze.summary(day[year == y], net[year == y])
                        years[str(int(y))] = {k: one[k] for k in ("n", "mean", "day_win", "total")}
                    cell["years"] = years
                    span["basket"][key][label] = cell
        result["spans"][name] = span
        print(f"done {name}", flush=True)
    result["seconds"] = _seconds(args.db)
    result["conditions"] = _conditions(args.db, args.cache)
    stream = result["conditions"].pop("stream")
    lines = [f"flow:settle_fix_sell,fxflow,{day},{net:.6f},1\n" for day, net in stream]
    args.stream.write_text("stream,group,day,pnl_bp,trades\n" + "".join(lines), encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
