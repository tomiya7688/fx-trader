# {
#   "責務": {"publication_lag_mxn": "金利の公表の遅れを足すと、ペソ円キャリーの結果がどう変わるかを測る"},
#   "処理": [
#     "results/fx_em_carry/daily.csv の MXN:always から、元の測定と同じ日の損益を戻す",
#     "external.sqlite3 の金利とVIXの日足で、遅れ0〜3か月の見送りを作り直す",
#     "遅れ0が固定の基準ファイル publication_lag_mxn_baseline.json と合うことを確かめる(summary_v2.json は測り直しで上書きされるため使わない)"
#   ],
#   "引数": {"--db": "FREDの保存先", "--aux-db": "VIXの日足の保存先", "--out": "結果のJSON"},
#   "戻り値": [],
#   "補足": [
#     "為替の系列(DEXMXUS)が手元に無くても測れるように、日の損益の列を使います",
#     "照合の基準は results/fx_em_carry/publication_lag_mxn_baseline.json(2026-12-27に固定)。許容差は1e-5のまま"
#   ]
# }
import argparse
import csv
import datetime as dt
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.predict.fx_factors import monthly_usable, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fx_em_carry_run import _series_on, _vix  # noqa: E402

END = dt.date(2026, 8, 29)  # この日から後は読まない
KINDS = ("always", "filtered", "vol", "cut", "vol+cut")


# {
#   "責務": {"_rate": "FREDの系列の日付と値を、END より前だけ読む"},
#   "処理": ["読み取り専用で開く"],
#   "引数": {"db": "保存先", "series": "系列ID"},
#   "戻り値": ["日付", "値"]
# }
def _rate(db: Path, series: str) -> tuple[list[dt.date], np.ndarray]:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT date, value FROM series WHERE source='fred' AND series_id=? AND date<? "
            "ORDER BY date",
            (series, END.isoformat()),
        ).fetchall()
    return [dt.date.fromisoformat(d) for d, _ in rows], np.array([v for _, v in rows])


# {
#   "責務": {"main": "遅れごとに測って書く"},
#   "処理": ["見送りの作り方は fx_em_carry_run と同じにする"],
#   "引数": {},
#   "戻り値": [],
#   "副作用": {"ファイル": "--out のJSON"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--aux-db", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results" / "fx_em_carry" / "publication_lag_mxn.json"
    )
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config" / "fx_em_carry.toml").read_text(encoding="utf-8"))
    v2 = tomllib.loads((ROOT / "config" / "fx_em_carry_v2.toml").read_text(encoding="utf-8"))
    folder = ROOT / "results" / "fx_em_carry"
    # 照合の基準は測り直しで上書きされない固定ファイルから読む
    saved = json.loads((folder / "publication_lag_mxn_baseline.json").read_text(encoding="utf-8"))
    markup = saved["markup"]
    with (folder / "daily.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    days = [dt.date.fromisoformat(r["day"]) for r in rows]
    assert days[-1] < END
    half = float(config["currencies"]["MXN"]["round_trip_bp"]) / 2 / 1e4
    daily = np.array([float(r["MXN:always"]) for r in rows])
    daily[0] += half  # always は初日の建ての費用だけを引いている
    mxn = _rate(args.db, config["currencies"]["MXN"]["rate"])
    jpy = _rate(args.db, config["jpy"]["rate"])
    gap = np.zeros(len(days))
    gap[1:] = np.diff([d.toordinal() for d in days])
    accrual = monthly_usable(*mxn, days) - monthly_usable(*jpy, days)
    move = daily.copy()
    move[1:] -= np.nan_to_num((accrual[:-1] - markup) * gap[1:] / 365)
    vix_dates, vix_values = _vix(args.aux_db)
    vix_prev = _series_on(vix_dates, vix_values, [d - dt.timedelta(days=1) for d in days])
    window, q = int(config["filter"]["vix_window"]), float(config["filter"]["vix_quantile"])
    calm = np.zeros(len(days), dtype=bool)
    for t in range(window + 1, len(days)):
        history = vix_prev[t - window : t]
        history = history[np.isfinite(history)]
        if history.size > window // 2 and np.isfinite(vix_prev[t]):
            calm[t] = vix_prev[t] < np.quantile(history, q)
    spec = v2["filter"]
    n_vol, w = int(spec["vol_days"]), int(spec["vol_window"])
    vol = np.full(len(days), np.nan)
    for t in range(n_vol + 1, len(days)):
        vol[t] = np.nanstd(move[t - n_vol : t])
    quiet = np.zeros(len(days), dtype=bool)
    for t in range(w + 1, len(days)):
        hist = vol[t - w : t]
        hist = hist[np.isfinite(hist)]
        if hist.size > w // 2 and np.isfinite(vol[t]):
            quiet[t] = vol[t] < np.quantile(hist, float(spec["vol_quantile"]))
    ordinal = np.array([d.toordinal() for d in days])
    spans = {k: tuple(dt.date.fromisoformat(x) for x in v) for k, v in config["periods"].items()}
    spans["confirm+recent"] = (spans["confirm"][0], spans["recent"][1])
    out: dict = {"end": END.isoformat(), "lags": {}}
    for lag in (0, 1, 2, 3):
        diff = monthly_usable(*mxn, days, lag) - monthly_usable(*jpy, days, lag)
        now = np.nan_to_num(diff)
        enough = now >= float(config["filter"]["min_rate_diff"])
        back = int(spec["rate_drop_days"])
        no_cut = np.ones(len(days), dtype=bool)
        no_cut[back:] = now[back:] > now[:-back] - float(spec["rate_drop"])
        base = calm & enough
        holds = (np.ones(len(days), dtype=bool), base, base & quiet, base & no_cut)
        table = {}
        for kind, hold in zip(KINDS, (*holds, base & quiet & no_cut), strict=True):
            held = hold.astype(float)
            pnl = held * daily - np.abs(np.diff(held, prepend=0.0)) * half
            table[kind] = {"held": float((pnl != 0).mean()), "periods": {}}
            for name, (a, b) in spans.items():
                keep = (ordinal >= a.toordinal()) & (ordinal < b.toordinal())
                table[kind]["periods"][name] = stats(pnl[keep], np.zeros(int(keep.sum())))
        out["lags"][str(lag)] = {
            "min_rate_diff": float(np.nanmin(diff)),
            "days_below_threshold": int((~enough).sum()),
            "results": table,
        }
    for kind in KINDS:
        for name, row in out["lags"]["0"]["results"][kind]["periods"].items():
            old = saved["results"][f"MXN:{kind}"]["periods"][name]
            assert abs(row["annual_return"] - old["annual_return"]) < 1e-5, (kind, name)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for lag, item in out["lags"].items():
        for kind, result in item["results"].items():
            p = result["periods"]
            print(
                lag,
                kind,
                f"held={result['held']:.1%}",
                " ".join(
                    f"{n}={p[n]['annual_return']:+.2%}/dd{p[n]['max_drawdown']:.1%}"
                    for n in ("discovery", "confirm", "recent")
                ),
                f"t={p['confirm+recent']['t']:.2f}",
            )


if __name__ == "__main__":
    main()
