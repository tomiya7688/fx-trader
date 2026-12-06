# {
#   "責務": {"fw3_resid_run": "通貨の強弱の残りの戻りを、固定した3版で測り、合否と円を書く"},
#   "補足": ["設計と合否は docs/features/currency-resid.md。固定値は config/fw3_resid.toml"]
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
from fx_trader.costs.canonical import load_fx_cost_model
from fx_trader.flows import currency_resid as cr
from fx_trader.flows import expiry

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
MIN_MS = 60_000
WINDOWS = (90, 180, 365)


# {
#   "責務": {"_ms": "日の始まり(UTC)のミリ秒"},
#   "引数": {"day": "日"},
#   "戻り値": ["ミリ秒"]
# }
def _ms(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"load_book": "1組の、時の0分と1分の足の始値を読む"},
#   "引数": {"db": "保存先", "rule": "固定値", "symbol": "組"},
#   "戻り値": ["(分の開始ミリ秒, 始値)"]
# }
def load_book(db: Path, rule: dict, symbol: str):
    low = _ms(dt.date.fromisoformat(rule["first"]) - dt.timedelta(days=3))
    high = _ms(dt.date.fromisoformat(rule["last"]) + dt.timedelta(days=3))
    with closing(sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, open FROM bars WHERE source=? AND symbol=? AND timeframe='1m'"
            " AND price_type=? AND start_ms>=? AND start_ms<? AND start_ms % 3600000 IN (0, 60000)"
            " ORDER BY start_ms",
            (rule["source"], symbol, rule["price_type"], low, high),
        ).fetchall()
    return (
        np.array([r[0] for r in rows], dtype=np.int64),
        np.array([float(r[1]) for r in rows]),
    )


# {
#   "責務": {"build_grid": "時刻の格子(1時間おき)ごとの、0分と1分の始値の表を作る"},
#   "引数": {"books": "組ごとの足", "rule": "固定値"},
#   "戻り値": ["(格子の時刻, 0分の始値の表, 1分の始値の表)"]
# }
def build_grid(books: list, rule: dict):
    start = _ms(dt.date.fromisoformat(rule["first"]) - dt.timedelta(days=2))
    end = _ms(dt.date.fromisoformat(rule["last"]) + dt.timedelta(days=2))
    grid = np.arange(start, end, HOUR_MS, dtype=np.int64)
    wait = rule["max_wait_min"] * MIN_MS
    p0 = np.column_stack([expiry.price_at(b, grid, wait) for b in books])
    p1 = np.column_stack([expiry.price_at(b, grid + MIN_MS, wait) for b in books])
    return grid, p0, p1


# {
#   "責務": {"shift_down": "表を下へずらす(過去の行の値を、各行へ持ってくる)。先頭はNaN"},
#   "引数": {"x": "行×列", "k": "ずらす行数(0以上)"},
#   "戻り値": ["同じ形の表"]
# }
def shift_back(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[k:] = x[: len(x) - k]
    return out


# {
#   "責務": {"shift_ahead": "表を上へずらす(先の行の値を、各行へ持ってくる)。末尾はNaN"},
#   "引数": {"x": "行×列", "k": "ずらす行数(0以上)"},
#   "戻り値": ["同じ形の表"]
# }
def shift_ahead(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[: len(x) - k] = x[k:]
    return out


# {
#   "責務": {"signals": "版ごとの、標準化した残りと、建てから返しまでの組別の値動き(bp)を作る"},
#   "処理": [
#     "残りは、時の0分の始値で測った直前の窓の値動きだけから解く(先は使わない)",
#     "値動きは、次の1分の始値で建て、保有の後の1分の始値で返す"
#   ],
#   "引数": {"grid": "格子", "p0": "0分の始値", "p1": "1分の始値", "rule": "固定値", "spec": "版の定義"},
#   "戻り値": ["(z, 組別の値動き(bp))"]
# }
def signals(p0: np.ndarray, p1: np.ndarray, rule: dict, spec: dict):
    pairs = [tuple(s.split("_")) for s in rule["symbols"]]
    a = cr.design_matrix(pairs, rule["currencies"])
    window = spec["window_min"] // 60
    hold = spec["hold_min"] // 60
    r = np.log(p0 / shift_back(p0, window)) * 1e4
    e = cr.residuals(r, a)
    sigma = cr.trailing_std(e, rule["std_window"], rule["std_min_count"])
    z = e / sigma
    # 通貨が1つの組にしか現れない組は、強さがその組を完全に当てはめて残りが0になる。
    # 標準偏差が小さい行の比は丸めの誤差なので、建てる対象から外す(設定にある時だけ)
    floor = rule.get("min_std_bp", 0.0)
    if floor > 0:
        z = np.where(sigma > floor, z, np.nan)
    move = np.log(shift_ahead(p1, hold) / p1) * 1e4
    return z, move


# {
#   "責務": {"cost_grid": "組×UTCの時の往復の費用(bp)の表を、費用の正本から作る"},
#   "引数": {"rule": "固定値", "hold_min": "保有(分)", "quantile": "価格差の分位", "slip": "往復の滑り(bp)"},
#   "戻り値": ["組数×24の表"]
# }
def cost_grid(rule: dict, hold_min: int, quantile: str, slip: float | None) -> np.ndarray:
    model = load_fx_cost_model(slip_roundtrip_bp=slip)
    out = np.zeros((len(rule["symbols"]), 24))
    base = _ms(dt.date(2026, 11, 27))
    for i, symbol in enumerate(rule["symbols"]):
        table = model.table(
            [symbol] * 24,
            base + np.arange(24) * HOUR_MS + MIN_MS,
            hold_min * MIN_MS,
            rule["notional_jpy"],
            venue="gmo_fx",
            quantile=quantile,
        )
        out[i] = table["total_bp"].to_numpy()
    return out


# {
#   "責務": {"money": "日次の値の列を、元手の円と危険の指標にする"},
#   "引数": {"day_ms": "日の始まり", "net": "日ごとの費用の後(bp、元手比)", "capital": "元手(円)", "years": "年数"},
#   "戻り値": ["指標の対応"],
#   "補足": ["破産の確率は、日の値を塊で引き直した1年の道で、元手の2割を失う割合です"]
# }
def money(day_ms: np.ndarray, net: np.ndarray, capital: float, years: float) -> dict:
    ret = net / 1e4
    equity = capital * np.cumprod(1 + ret)
    peak = np.maximum.accumulate(np.maximum(equity, capital))
    per_year = len(ret) / years
    sd = ret.std(ddof=1)
    rng = np.random.default_rng(0)
    paths = ret[io.stationary_bootstrap_indices(len(ret), 5.0, 5_000, rng)][:, : int(per_year)]
    lowest = (capital * np.cumprod(1 + paths, axis=1)).min(axis=1)
    end = _ms(dt.date(2026, 12, 1))
    windows = {}
    for days in WINDOWS:
        v = net[day_ms >= end - days * DAY_MS]
        windows[str(days)] = {
            "n_days": int(len(v)),
            "mean_bp_per_day": float(v.mean()),
            "total_yen": float(v.sum() * capital / 1e4),
        }
    return {
        "n_days": int(len(net)),
        "mean_bp_per_day": float(net.mean()),
        "yen_per_year": float(net.sum() * capital / 1e4 / years),
        "compound_per_year": float((equity[-1] / capital) ** (1 / years) - 1),
        "max_drawdown_yen": float((peak - equity).max()),
        "worst_day_yen": float(net.min() * capital / 1e4),
        "sharpe": float(ret.mean() / sd * np.sqrt(per_year)) if sd > 0 else 0.0,
        "p_lose_20pct_1y": float((lowest <= capital * 0.8).mean()),
        "windows": windows,
    }


# {
#   "責務": {"daily": "取引ごとの値を、UTCの日ごとの合計にする(取引のない日は0)"},
#   "引数": {"grid_ms": "取引の建ての時刻", "value": "値(bp)", "days": "日の始まりの列"},
#   "戻り値": ["日ごとの合計"]
# }
def daily(grid_ms: np.ndarray, value: np.ndarray, days: np.ndarray) -> np.ndarray:
    index = np.searchsorted(days, grid_ms, side="right") - 1
    return np.bincount(index, weights=value, minlength=len(days)).astype(float)


# {
#   "責務": {"placebo": "組を無作為に選んだ時の費用の前の平均の分布と、実際との比較"},
#   "引数": {"gross_all": "行×組の逆向きの損益", "eligible": "行×組の建てられる印", "actual": "実際の平均", "draws": "回数"},
#   "戻り値": ["無作為の平均、実際を超えた割合"]
# }
def placebo(gross_all: np.ndarray, eligible: np.ndarray, actual: float, draws: int) -> dict:
    rng = np.random.default_rng(0)
    rows = np.arange(len(gross_all))
    means = np.empty(draws)
    for k in range(draws):
        score = rng.random(gross_all.shape)
        score[~eligible] = -1.0
        pick = score.argmax(axis=1)
        means[k] = float(gross_all[rows, pick].mean())
    return {
        "random_mean_bp": float(means.mean()),
        "random_p95_bp": float(np.quantile(means, 0.95)),
        "p": float((1 + (means >= actual).sum()) / (draws + 1)),
    }


# {
#   "責務": {"measure": "固定した版の測定と合否をまとめる"},
#   "引数": {"grid": "格子", "p0": "0分の始値", "p1": "1分の始値", "rule": "固定値"},
#   "戻り値": ["結果の対応"]
# }
def measure(grid: np.ndarray, p0: np.ndarray, p1: np.ndarray, rule: dict) -> dict:
    first, last = (dt.date.fromisoformat(rule[k]) for k in ("first", "last"))
    days = np.arange(_ms(first), _ms(last) + DAY_MS, DAY_MS, dtype=np.int64)
    years = len(days) / 365.25
    capital = rule["capital_jpy"]
    names = list(rule["variants"])
    split = _ms(dt.date.fromisoformat(rule["split_date"]))
    hour_of_day = (grid // HOUR_MS) % 24
    in_range = (grid >= days[0]) & (grid < days[-1] + DAY_MS)
    per_variant = {}
    daily_net = []
    for name in names:
        spec = rule["variants"][name]
        z, move = signals(p0, p1, rule, spec)
        rows = in_range & np.isin(hour_of_day, spec["anchor_hours"])
        zr, mr = z[rows], move[rows]
        at = grid[rows]
        pair, side = cr.pick(zr, spec["threshold"])
        idx = np.arange(len(zr))
        chosen = pair >= 0
        gross = np.full(len(zr), np.nan)
        gross[chosen] = side[chosen] * mr[idx[chosen], pair[chosen]]
        ok = np.isfinite(gross)
        hours = ((at // HOUR_MS) % 24).astype(int)
        med = cost_grid(rule, spec["hold_min"], "median", None)
        harsh = cost_grid(rule, spec["hold_min"], "p75", rule["cost"]["harsh_slip_roundtrip_bp"])
        cost = np.where(ok, med[np.where(chosen, pair, 0), hours], np.nan)
        cost_h = np.where(ok, harsh[np.where(chosen, pair, 0), hours], np.nan)
        net, net_h = gross - cost, gross - cost_h
        day_net = daily(at[ok], net[ok], days)
        daily_net.append(day_net)
        fade_all = -np.sign(zr) * mr
        eligible = np.isfinite(fade_all) & (np.abs(zr) >= spec["threshold"])
        eligible &= np.isfinite(zr)
        keep = ok & eligible.any(axis=1)
        pl = placebo(
            np.where(eligible, fade_all, 0.0)[keep],
            eligible[keep],
            float(gross[ok].mean()),
            rule["gate"]["placebo_draws"],
        )
        buckets = {}
        for low, high in ((0, 1), (1, 2), (2, 3), (3, 99)):
            m = np.isfinite(fade_all) & (np.abs(zr) >= low) & (np.abs(zr) < high)
            buckets[f"{low}-{high}"] = {
                "n": int(m.sum()),
                "mean_fade_gross_bp": float(fade_all[m].mean()) if m.any() else None,
            }
        all_fade = np.nan_to_num(fade_all, nan=0.0)
        day_all = daily(at, all_fade.sum(axis=1), days)
        by_pair = {}
        for k, symbol in enumerate(rule["symbols"]):
            m = ok & (pair == k)
            if m.any():
                by_pair[symbol] = {
                    "n": int(m.sum()),
                    "mean_gross_bp": float(gross[m].mean()),
                    "mean_cost_bp": float(cost[m].mean()),
                }
        per_variant[name] = {
            "n_trades": int(ok.sum()),
            "trades_per_day": float(ok.sum() / len(days)),
            "gross_mean_bp": float(gross[ok].mean()),
            "cost_mean_bp": float(cost[ok].mean()),
            "net_mean_bp": float(net[ok].mean()),
            "net_harsh_mean_bp": float(net_h[ok].mean()),
            "hit_rate": float((net[ok] > 0).mean()),
            "gross_over_cost": float(gross[ok].mean() / cost[ok].mean()),
            "placebo_random_pair": pl,
            "fade_gross_by_abs_z": buckets,
            "fade_all_pairs_mean_bp_per_day": float(day_all.mean()),
            "by_pair": by_pair,
            "_split_net": (day_net[days < split].mean(), day_net[days >= split].mean()),
        }
    matrix = np.column_stack(daily_net)
    wolf = io.romano_wolf(matrix, b=10_000, mean_block=5.0, seed=0)
    for k, name in enumerate(names):
        one = per_variant[name]
        col = matrix[:, k]
        one.update(money(days, col, capital, years))
        one["hac_daily"] = io.hac_tstat(col)
        one["romano_wolf_adj_p"] = float(wolf["adj_p"][k])
        early, late = one.pop("_split_net")
        one["mean_before_split_bp_per_day"] = float(early)
        one["mean_after_split_bp_per_day"] = float(late)
        recent = one["windows"][str(rule["gate"]["recent_days"])]["mean_bp_per_day"]
        checks = {
            "romano_wolf": bool(
                col.mean() > 0 and wolf["adj_p"][k] < rule["gate"]["p_romano_wolf"]
            ),
            "both_halves": bool(early > 0 and late > 0),
            "recent": bool(recent > 0),
            "gross_over_cost": bool(one["gross_over_cost"] >= rule["gate"]["gross_over_cost"]),
            "harsh_cost_positive": bool(one["net_harsh_mean_bp"] > 0),
        }
        one["gate"] = checks
        one["passed"] = all(checks.values())
    return {
        "first": rule["first"],
        "last": rule["last"],
        "days": int(len(days)),
        "variants": per_variant,
    }


# {
#   "責務": {"main": "測ってJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="通貨の強弱の残りの戻りを測ります")
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--config", type=Path, default=Path("config/fw3_resid.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/fw3_resid.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rule = tomllib.loads(args.config.read_text(encoding="utf-8"))
    books = [load_book(args.db, rule, s) for s in rule["symbols"]]
    grid, p0, p1 = build_grid(books, rule)
    result = measure(grid, p0, p1, rule)
    result["bars"] = {s: int(len(b[0])) for s, b in zip(rule["symbols"], books, strict=True)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, one in result["variants"].items():
        print(
            name,
            one["n_trades"],
            round(one["gross_mean_bp"], 3),
            round(one["cost_mean_bp"], 3),
            round(one["net_mean_bp"], 3),
            round(one["yen_per_year"]),
            round(one["romano_wolf_adj_p"], 4),
            one["passed"],
        )


if __name__ == "__main__":
    main()
