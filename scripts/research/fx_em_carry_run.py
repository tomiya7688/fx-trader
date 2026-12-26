# {
#   "責務": {"fx_em_carry_run": "固定した新興国通貨のキャリー(見送りつき)を測り、期間ごとの成績と合否を書く"},
#   "処理": [
#     "GMOのスワップの実績から、通貨ごとの業者の取り分(年率)を求める",
#     "FREDの為替と金利から、円に対する日の損益を作る",
#     "VIXと金利差の見送りを当て、期間ごとの成績と合否を出す"
#   ],
#   "引数": {"--fred-dir": "FREDのCSVのフォルダ", "--aux-db": "VIXの日足の保存先", "--lag-months": "公表の遅れ(月)の上書き"},
#   "補足": ["設計: docs/features/fx-swaps.md"]
# }
import argparse
import datetime as dt
import json
import sqlite3
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.flows.analyze import bonferroni_t
from fx_trader.predict.fx_factors import (
    monthly_usable,
    publication_lags,
    read_fred_csv,
    stats,
)
from fx_trader.sources.gmo_swaps import load_rows

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"_vix": "VIXの日足の日付と終値を読む"},
#   "引数": {"db": "保存先"},
#   "戻り値": ["日付", "終値"]
# }
def _vix(db: Path) -> tuple[list[dt.date], np.ndarray]:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, CAST(close AS REAL) FROM bars WHERE source='yahoo_1d' "
            "AND symbol='^VIX' ORDER BY start_ms"
        ).fetchall()
    return [dt.datetime.fromtimestamp(ms / 1000, dt.UTC).date() for ms, _ in rows], np.array(
        [v for _, v in rows]
    )


# {
#   "責務": {"_series_on": "日付つきの値を、指定の日に当てる(その日以前の最後の値)"},
#   "引数": {"dates": "日付", "values": "値", "days": "当てる日"},
#   "戻り値": {"values": "日ごとの値。無ければnan"}
# }
def _series_on(dates, values, days) -> np.ndarray:
    src = np.array([d.toordinal() for d in dates])
    at = np.searchsorted(src, [d.toordinal() for d in days], side="right") - 1
    out = np.full(len(days), np.nan)
    out[at >= 0] = values[at[at >= 0]]
    return out


# {
#   "責務": {"main": "測って書く"},
#   "副作用": {"ファイル": "results/fx_em_carry/summary.json"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fred-dir", type=Path, required=True)
    parser.add_argument("--aux-db", type=Path, required=True)
    # 感度の確認(見た後の追記)。取り分と往復の費用の倍率、結果の名前の接尾
    parser.add_argument("--markup-scale", type=float, default=1.0)
    parser.add_argument("--cost-scale", type=float, default=1.0)
    parser.add_argument("--suffix", default="")
    # v2の見送りの改善(config/fx_em_carry_v2.toml)。指定すると、vol・cut・vol+cutの流れも足す
    parser.add_argument("--v2", type=Path, default=None)
    # 感度の確認。指定すると設定の代わりに全系列へ同じ遅れ(月)を当てる
    parser.add_argument("--lag-months", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "fx_em_carry")
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config" / "fx_em_carry.toml").read_text(encoding="utf-8"))
    v2 = tomllib.loads(args.v2.read_text(encoding="utf-8")) if args.v2 else None
    periods = {
        k: (dt.date.fromisoformat(a), dt.date.fromisoformat(b))
        for k, (a, b) in config["periods"].items()
    }
    jpy_dates, jpy_values = read_fred_csv(args.fred_dir / f"{config['jpy']['fx']}.csv")
    jpy_rate = read_fred_csv(args.fred_dir / f"{config['jpy']['rate']}.csv")
    vix_dates, vix_values = _vix(args.aux_db)
    swaps = load_rows(ROOT / config["markup"]["source"])
    start, end = periods["discovery"][0], periods["recent"][1]
    days = [d for d in jpy_dates if start <= d < end]
    jpy_per_usd = _series_on(jpy_dates, jpy_values, days)
    i_jpy = monthly_usable(*jpy_rate, days)
    # 見送りの判断には、公表の遅れの後に知れた金利だけを使う(持ち越しの積み上げは上の値)
    series = {name: spec["rate"] for name, spec in config["currencies"].items()}
    series["JPY"] = config["jpy"]["rate"]
    lags = publication_lags(ROOT / "config" / "fred_publication_lag.toml", series)
    if args.lag_months is not None:
        lags = dict.fromkeys(series, args.lag_months)
    known_jpy = monthly_usable(*jpy_rate, days, lags["JPY"])
    # VIXは前の日までに確定した終値(当日の日付より前)
    vix_prev = _series_on(vix_dates, vix_values, [d - dt.timedelta(days=1) for d in days])
    window, q = int(config["filter"]["vix_window"]), float(config["filter"]["vix_quantile"])
    calm = np.zeros(len(days), dtype=bool)
    for t in range(window + 1, len(days)):
        history = vix_prev[t - window : t]
        history = history[np.isfinite(history)]
        if history.size > window // 2 and np.isfinite(vix_prev[t]):
            calm[t] = vix_prev[t] < np.quantile(history, q)
    gap = np.zeros(len(days))
    gap[1:] = np.diff([d.toordinal() for d in days])
    legs = {}
    markups = {}
    for name, spec in config["currencies"].items():
        fx_dates, fx_values = read_fred_csv(args.fred_dir / f"{spec['fx']}.csv")
        raw_rate = read_fred_csv(args.fred_dir / f"{spec['rate']}.csv")
        rate = monthly_usable(*raw_rate, days)
        known = monthly_usable(*raw_rate, days, lags[name])
        value = jpy_per_usd / _series_on(fx_dates, fx_values, days)
        # 取り分: GMOの実績の日の、金利差 − 買いのスワップの年率
        by_day = {d: v for d, v in zip(days, value, strict=True) if np.isfinite(v)}
        diff_by_day = dict(zip(days, rate - i_jpy, strict=True))
        gaps = []
        for row in swaps:
            if row.symbol != spec["gmo"] or row.days <= 0:
                continue
            v = by_day.get(row.day)
            if v is None:
                # 為替の値が無い日は、前の値を使う
                near = [d for d in by_day if d <= row.day]
                if not near:
                    continue
                v = by_day[max(near)]
            implied = row.buy / row.days * 365 / (10_000 * v)
            diff = diff_by_day.get(row.day)
            if diff is None or not np.isfinite(diff):
                continue
            gaps.append(diff - implied)
        markup = float(np.median(gaps)) * args.markup_scale
        markups[name] = {"markup": markup, "samples": len(gaps)}
        move = np.zeros(len(days))
        move[1:] = value[1:] / value[:-1] - 1
        carry = np.zeros(len(days))
        carry[1:] = (rate[:-1] - i_jpy[:-1] - markup) * gap[1:] / 365
        daily = np.nan_to_num(move + carry)
        enough = np.nan_to_num(known - known_jpy) >= float(config["filter"]["min_rate_diff"])
        half = float(spec["round_trip_bp"]) * args.cost_scale / 2 / 1e4
        kinds = [("always", np.ones(len(days), dtype=bool)), ("filtered", calm & enough)]
        if v2 is not None:
            spec2 = v2["filter"]
            # 前の日までの変化の標準偏差(その日の変化は使わない)
            vol = np.full(len(days), np.nan)
            n_vol = int(spec2["vol_days"])
            for t in range(n_vol + 1, len(days)):
                vol[t] = np.nanstd(move[t - n_vol : t])
            quiet = np.zeros(len(days), dtype=bool)
            w = int(spec2["vol_window"])
            for t in range(w + 1, len(days)):
                hist = vol[t - w : t]
                hist = hist[np.isfinite(hist)]
                if hist.size > w // 2 and np.isfinite(vol[t]):
                    quiet[t] = vol[t] < np.quantile(hist, float(spec2["vol_quantile"]))
            diff_now = np.nan_to_num(known - known_jpy)
            lag = int(spec2["rate_drop_days"])
            no_cut = np.ones(len(days), dtype=bool)
            no_cut[lag:] = diff_now[lag:] > diff_now[:-lag] - float(spec2["rate_drop"])
            base = calm & enough
            kinds += [
                ("vol", base & quiet),
                ("cut", base & no_cut),
                ("vol+cut", base & quiet & no_cut),
            ]
        for kind, hold in kinds:
            held = hold.astype(float)
            switch = np.abs(np.diff(held, prepend=0.0))
            legs[(name, kind)] = held * daily - switch * half
    names = list(config["currencies"])
    for kind in [k for _, k in legs if _ == names[0]]:
        legs[("basket", kind)] = sum(legs[(n, kind)] for n in names) / len(names)
    need_t = bonferroni_t(int((v2 or config)["trials"]))
    out: dict = {"need_t": need_t, "markups": markups, "results": {}}
    ordinal = np.array([d.toordinal() for d in days])
    spans = dict(periods)
    spans["confirm+recent"] = (periods["confirm"][0], periods["recent"][1])
    for (name, kind), pnl in legs.items():
        table = {}
        for period, (a, b) in spans.items():
            keep = (ordinal >= a.toordinal()) & (ordinal < b.toordinal())
            table[period] = stats(pnl[keep], np.zeros(int(keep.sum())))
        c, r, both = table["confirm"], table["recent"], table["confirm+recent"]
        passed = (
            c.get("annual_return", -1) > 0
            and r.get("annual_return", -1) > 0
            and both.get("t", 0) >= need_t
        )
        held = (legs[(name, kind)] != 0).mean()
        out["results"][f"{name}:{kind}"] = {
            "periods": table,
            "passed": bool(passed),
            "held": float(held),
            "by_year": {
                year: float(
                    pnl[
                        (ordinal >= dt.date(year, 1, 1).toordinal())
                        & (ordinal < dt.date(year + 1, 1, 1).toordinal())
                    ].sum()
                )
                for year in range(start.year, end.year + 1)
            },
        }
    target = args.out_dir
    target.mkdir(parents=True, exist_ok=True)
    # 日の損益(割合)を流れごとに書く。円の再投資の計算に使う
    keys = list(legs)
    lines = ["day," + ",".join(f"{n}:{k}" for n, k in keys)]
    for i, day in enumerate(days):
        lines.append(day.isoformat() + "," + ",".join(f"{legs[key][i]:.8f}" for key in keys))
    (target / f"daily{args.suffix}.csv").write_text("\n".join(lines) + "\n", "utf-8")
    (target / f"summary{args.suffix}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), "utf-8"
    )
    print(f"補正したt値の基準: {need_t:.2f} 取り分: {markups}")
    for key, item in out["results"].items():
        cells = []
        for p in ("discovery", "confirm", "recent", "confirm+recent"):
            row = item["periods"][p]
            cells.append(
                f"{p} 年{row['annual_return']:+.1%} SR{row['sharpe']:.2f} 日勝{row['day_win']:.0%} "
                f"最悪{row['worst_day']:.1%} 落{row['max_drawdown']:.0%} t={row['t']:.2f}"
            )
        print(
            f"{key}: {'合格' if item['passed'] else '不合格'} 保有{item['held']:.0%} | "
            + " | ".join(cells)
        )


if __name__ == "__main__":
    main()
