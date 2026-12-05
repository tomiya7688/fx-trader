"""決済日の仲値の後の売りが、遅れと分の中の不利な約定にどこまで耐えるかを測ります(R32)。

固定値は config/r32_gotobi_execution.toml です。過去の1分足の再計算で、注文は出しません。
"""

import argparse
import datetime as dt
import json
import math
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from fx_trader.analysis.inference_overfit import (
    hac_tstat,
    stationary_bootstrap_ci,
    stationary_bootstrap_indices,
)
from fx_trader.flows import calendar

MIN_MS = 60_000
EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"trade_bp": "1組の1回の売りと買い戻しを、手数料の後のbpで返す"},
#   "処理": ["建ての分の買値の足と、返しの分の売値の足を取る", "不利な割合か4本値の平均で約定値を決める", "手数料を引く"],
#   "引数": {"bid": "分の開始ミリ秒→買値の[始値,高値,安値,終値]", "ask": "同じ形の売値", "entry_ms": "建ての分", "exit_ms": "返しの分", "mode": "不利な割合0〜1、または \"typical\"", "fee_bp": "往復の手数料"},
#   "戻り値": ["bp。どちらかの分の足が無ければNaN"]
# }
def trade_bp(bid: dict, ask: dict, entry_ms: int, exit_ms: int, mode, fee_bp: float) -> float:
    sell, buy = bid.get(entry_ms), ask.get(exit_ms)
    if sell is None or buy is None:
        return math.nan
    if mode == "typical":
        price_in, price_out = float(np.mean(sell)), float(np.mean(buy))
    else:
        price_in = sell[0] - mode * (sell[0] - sell[2])
        price_out = buy[0] + mode * (buy[1] - buy[0])
    return float((price_in / price_out - 1) * 1e4 - fee_bp)


# {
#   "責務": {"break_even": "平均が0になる不利な割合を、格子の間の直線で返す"},
#   "引数": {"fractions": "昇順の割合", "means": "各割合の平均bp"},
#   "戻り値": ["割合。最初から0以下なら0.0、最後まで正ならNone"]
# }
def break_even(fractions: list, means: list) -> float | None:
    if means[0] <= 0:
        return 0.0
    for i in range(1, len(means)):
        if means[i] <= 0:
            share = means[i - 1] / (means[i - 1] - means[i])
            return fractions[i - 1] + share * (fractions[i] - fractions[i - 1])
    return None


# {
#   "責務": {"load_side": "1組の片側の1分足の4本値を、分の開始時刻の辞書で返す"},
#   "引数": {"db": "読み取り専用で開くDB", "source": "取得元", "pair": "組", "side": "bidかask", "start": "開始ミリ秒", "end": "終了ミリ秒"},
#   "戻り値": ["分の開始ミリ秒→[始値,高値,安値,終値]"]
# }
def load_side(db: Path, source: str, pair: str, side: str, start: int, end: int) -> dict:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, CAST(open AS REAL), CAST(high AS REAL), CAST(low AS REAL), "
            "CAST(close AS REAL) FROM bars WHERE source=? AND symbol=? AND timeframe='1m' "
            "AND price_type=? AND start_ms>=? AND start_ms<?",
            (source, pair, side, start, end),
        )
        return {r[0]: np.array(r[1:], dtype=float) for r in rows}


# {
#   "責務": {"basket": "日ごとに組の単純平均を作る"},
#   "引数": {"data": "組→(買値の足, 売値の足)", "anchors": "基準時刻のミリ秒", "entry": "建ての遅れ分", "leave": "返しの基準からの分", "mode": "約定の決め方", "fee": "往復の手数料bp"},
#   "戻り値": ["値のある日の基準時刻と、その日の平均bp"]
# }
def basket(data: dict, anchors, entry: int, leave: int, mode, fee: float) -> tuple:
    stamps, values = [], []
    for at in anchors:
        at = int(at)
        found = [
            trade_bp(b, a, at + entry * MIN_MS, at + leave * MIN_MS, mode, fee)
            for b, a in data.values()
        ]
        found = [v for v in found if math.isfinite(v)]
        if found:
            stamps.append(at)
            values.append(float(np.mean(found)))
    return np.array(stamps), np.array(values)


# {
#   "責務": {"year_span": "測定期間のうち、その暦年に入る長さを年の単位で返す"},
#   "引数": {"year": "暦年", "start": "期間の初日", "end": "期間の終わり(含まない)"},
#   "戻り値": ["年数"]
# }
def year_span(year: int, start: dt.date, end: dt.date) -> float:
    first = max(start, dt.date(year, 1, 1))
    last = min(end, dt.date(year + 1, 1, 1))
    return (last - first).days / 365.25


# {
#   "責務": {"pair_counts": "建てと返しの値がそろった組の数ごとに、日の数を数える"},
#   "引数": {"data": "組ごとの買値と売値の足", "anchors": "基準の時刻", "hold": "持つ分", "fee": "往復の手数料bp"},
#   "戻り値": ["{組の数: 日数}(0組の日は結果に入りません)"]
# }
def pair_counts(data: dict, anchors, hold: int, fee: float) -> dict:
    counts: dict = {}
    for at in anchors:
        at = int(at)
        n = sum(
            math.isfinite(trade_bp(b, a, at, at + hold * MIN_MS, 0.0, fee))
            for b, a in data.values()
        )
        counts[str(n)] = counts.get(str(n), 0) + 1
    return counts


# {
#   "責務": {"describe": "日の列を、1回の平均と区間、元手に対する円の成績にまとめる"},
#   "引数": {"x": "日の平均bp", "years": "期間の年数", "cfg": "固定値"},
#   "戻り値": ["辞書"]
# }
def describe(x: np.ndarray, years: float, cfg: dict) -> dict:
    boot = stationary_bootstrap_ci(
        x, mean_block=cfg["bootstrap_block"], b=cfg["bootstrap_b"], seed=cfg["seed"]
    )
    yen = x * cfg["capital_jpy"] * cfg["leverage"] / 1e4
    curve = np.concatenate([[0.0], np.cumsum(yen)])
    return {
        "events": int(x.size),
        "mean_bp": round(float(x.mean()), 3),
        "ci_bp": [round(v, 3) for v in boot["ci"]],
        "hac_t": round(hac_tstat(x)["t"], 2),
        "win_rate": round(float((x > 0).mean()), 3),
        "yen_per_year": round(float(yen.sum() / years)),
        "yen_per_year_ci": [
            round(v * x.size * cfg["capital_jpy"] * cfg["leverage"] / 1e4 / years)
            for v in boot["ci"]
        ],
        "worst_day_jpy": round(float(yen.min())),
        "max_drawdown_jpy": round(float((np.maximum.accumulate(curve) - curve).max())),
    }


# {
#   "責務": {"difference": "2つの別の日の列の平均の差と95%区間を返す"},
#   "引数": {"x": "決済日の日の列", "y": "ほかの営業日の日の列", "cfg": "固定値"},
#   "戻り値": ["辞書"]
# }
def difference(x: np.ndarray, y: np.ndarray, cfg: dict) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    block, b = cfg["bootstrap_block"], cfg["bootstrap_b"]
    left = x[stationary_bootstrap_indices(x.size, block, b, rng)].mean(axis=1)
    right = y[stationary_bootstrap_indices(y.size, block, b, rng)].mean(axis=1)
    lo, hi = np.quantile(left - right, [0.025, 0.975])
    return {
        "diff_bp": round(float(x.mean() - y.mean()), 3),
        "ci_bp": [round(float(lo), 3), round(float(hi), 3)],
    }


# {
#   "責務": {"spreads": "指定の時刻の価格差(bp)の中央値と上側10%の値を返す"},
#   "引数": {"data": "組→(買値の足, 売値の足)", "stamps": "分の開始ミリ秒の列"},
#   "戻り値": ["辞書"]
# }
def spreads(data: dict, stamps) -> dict:
    found = []
    for bid, ask in data.values():
        for at in stamps:
            b, a = bid.get(int(at)), ask.get(int(at))
            if b is not None and a is not None:
                found.append((a[0] - b[0]) / ((a[0] + b[0]) / 2) * 1e4)
    return {
        "n": len(found),
        "median_bp": round(float(np.median(found)), 3),
        "p90_bp": round(float(np.quantile(found, 0.9)), 3),
    }


# {
#   "責務": {"recorded": "受け取った気配がある決済日の、基準の後の秒ごとの中値の動きと価格差を返す"},
#   "引数": {"db": "DB", "source": "取得元", "pairs": "組", "anchors": "決済日の基準時刻"},
#   "戻り値": ["秒→(中値の動きbpの平均, 価格差bpの平均)と、日数"]
# }
def recorded(db: Path, source: str, pairs: list, anchors) -> dict:
    marks = (0, 2, 5, 10, 30, 60)
    moves: dict = {m: [] for m in marks}
    days = set()
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        for pair in pairs:
            for at in anchors:
                rows = {}
                for mark in marks:
                    t = int(at) + mark * 1000
                    hit = link.execute(
                        "SELECT CAST(bid AS REAL), CAST(ask AS REAL) FROM quotes WHERE source=? "
                        "AND symbol=? AND ts_ms<=? AND ts_ms>? ORDER BY ts_ms DESC LIMIT 1",
                        (source, pair, t, t - 5_000),
                    ).fetchone()
                    if hit:
                        rows[mark] = hit
                if len(rows) != len(marks):
                    continue
                days.add(int(at))
                base = sum(rows[0]) / 2
                for mark, (b, a) in rows.items():
                    moves[mark].append(((sum((b, a)) / 2 / base - 1) * 1e4, (a - b) / base * 1e4))
    return {
        "days": len(days),
        "dates": sorted(
            dt.datetime.fromtimestamp(d / 1000, dt.UTC).date().isoformat() for d in days
        ),
        "by_second": {
            str(m): {
                "mid_move_bp": round(float(np.mean([v[0] for v in r])), 3),
                "spread_bp": round(float(np.mean([v[1] for v in r])), 3),
                "n": len(r),
            }
            for m, r in moves.items()
            if r
        },
    }


# {
#   "責務": {"main": "固定値を読み、遅れ・不利な約定・価格差・受け取った気配を測って書き出す"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["--out へJSONを書く"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="決済日の売りの遅れと不利な約定の感度(R32)")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/r32_gotobi_execution.toml"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/r32_gotobi_execution.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    start, end = dt.date.fromisoformat(cfg["after"]), dt.date.fromisoformat(cfg["before"])
    last = end - dt.timedelta(days=1)
    business = [d for d in calendar.business_days(start, last, "JP") if start <= d < end]
    gotobi = calendar.gotobi_days(start, last)
    ends = calendar.month_end_days(start, last, "JP")
    groups = {
        "settle": [d for d in business if d in gotobi or d in ends],
        "other": [d for d in business if d not in gotobi and d not in ends],
    }
    anchors = {k: calendar.local_ms(v, cfg["anchor"], "Asia/Tokyo") for k, v in groups.items()}
    zone = ZoneInfo("Asia/Tokyo")
    lo = int(dt.datetime.combine(start, dt.time(), zone).timestamp() * 1000)
    hi = int(dt.datetime.combine(end, dt.time(), zone).timestamp() * 1000)
    data = {
        p: tuple(load_side(args.db, cfg["source"], p, s, lo, hi) for s in ("bid", "ask"))
        for p in cfg["pairs"]
    }
    years = (end - start).days / 365.25
    hold, fee = cfg["hold_min"], cfg["fee_roundtrip_bp"]
    result: dict = {"config": cfg, "years": round(years, 3), "groups": {}}
    for name, at in anchors.items():
        out: dict = {"entry_delay": {}, "exit_delay": {}, "adverse": {}}
        for d in cfg["entry_delays"]:
            out["entry_delay"][str(d)] = describe(
                basket(data, at, d, hold, 0.0, fee)[1], years, cfg
            )
        for d in cfg["exit_delays"]:
            out["exit_delay"][str(d)] = describe(
                basket(data, at, 0, hold + d, 0.0, fee)[1], years, cfg
            )
        for f in cfg["adverse_fractions"]:
            out["adverse"][str(f)] = describe(basket(data, at, 0, hold, f, fee)[1], years, cfg)
        out["typical"] = describe(basket(data, at, 0, hold, "typical", fee)[1], years, cfg)
        out["break_even_fraction"] = break_even(
            cfg["adverse_fractions"],
            [out["adverse"][str(f)]["mean_bp"] for f in cfg["adverse_fractions"]],
        )
        out["spread_entry"] = spreads(data, at)
        out["spread_exit"] = spreads(data, at + hold * MIN_MS)
        stamps, base = basket(data, at, 0, hold, 0.0, fee)
        # 同じ日の差(建ての最初の1分に値幅のどれだけがあるか)。結果を見た後に足した集計です
        late_at, late = basket(data, at, 1, hold, 0.0, fee)
        _, left, right = np.intersect1d(stamps, late_at, return_indices=True)
        out["posthoc_first_minute"] = describe(base[left] - late[right], years, cfg)
        year = np.array([dt.datetime.fromtimestamp(s / 1000, zone).year for s in stamps])
        # 年ごとの値と区間(区間は結果を見た後に足した集計です)
        versions = (("open", 0, 0.0), ("typical", 0, "typical"), ("delay1", 1, 0.0))
        out["by_year"] = {
            str(y): {
                label: describe(
                    basket(data, stamps[year == y], d, hold, mode, fee)[1],
                    year_span(int(y), start, end),
                    cfg,
                )
                for label, d, mode in versions
            }
            for y in np.unique(year)
        }
        # 4組がそろわない日の数(そろわない日は、ある組だけの平均になります)
        out["pairs_per_day"] = pair_counts(data, at, hold, fee)
        result["groups"][name] = out
    # 決済日とほかの営業日の平均の差。2群は別の日なので、別々に再標本します(結果を見た後に足した集計です)
    result["posthoc_settle_minus_other"] = {
        label: difference(
            basket(data, anchors["settle"], entry, hold, mode, fee)[1],
            basket(data, anchors["other"], entry, hold, mode, fee)[1],
            cfg,
        )
        for label, entry, mode in (("open", 0, 0.0), ("typical", 0, "typical"), ("delay1", 1, 0.0))
    }
    settle = result["groups"]["settle"]
    delayed, typical = settle["entry_delay"]["1"], settle["typical"]
    result["verdict"] = {
        "delay1_positive_with_ci": bool(delayed["mean_bp"] > 0 and delayed["ci_bp"][0] > 0),
        "typical_positive": bool(typical["mean_bp"] > 0),
    }
    result["verdict"]["passed"] = all(result["verdict"].values())
    result["recorded_quotes"] = recorded(args.db, cfg["source"], cfg["pairs"], anchors["settle"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
