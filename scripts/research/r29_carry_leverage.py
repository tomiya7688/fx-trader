# {
#   "責務": {"r29_carry_leverage": "ペソ円キャリーの倍率ごとの元手の伸び、ロスカット、1年の分布を測る(R29)"},
#   "処理": [
#     "日の列から持った日を戻し、正本(FX)の費用を引く",
#     "GMOの1分足で、日の中の逆行と窓開けの約定を測る",
#     "倍率と版と期間ごとに、複利の道筋と1年の再標本の分布を出す"
#   ],
#   "引数": {"--data": "データのあるフォルダ", "--carry": "日の損益のCSV", "--out": "結果のJSON"},
#   "補足": ["固定値: config/r29_carry_leverage.toml。注文は送らない"]
# }
import argparse
import datetime as dt
import hashlib
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import stationary_bootstrap_indices
from fx_trader.costs import load_fx_cost_model
from fx_trader.predict.carry_leverage import cut_level, day_factors, prior_sigma

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import r17_growth_frontier as r17  # noqa: E402
from stream_money_table import carry_pnl, recover_held  # noqa: E402

DAY_MS = 86_400_000


# {
#   "責務": {"windows": "日ごとの区間(前の日の時刻から当日の時刻まで)の1分足の基準値と安値と始値を返す"},
#   "引数": {"db": "足の保存先", "symbol": "銘柄", "ends": "区間の終わりの時刻(ミリ秒)の列"},
#   "戻り値": ["日ごとの (基準値, 始値の列, 安値の列, 終値) か None"]
# }
def windows(db: Path, symbol: str, ends: np.ndarray) -> list:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, CAST(open AS REAL), CAST(low AS REAL), CAST(close AS REAL) "
            "FROM bars WHERE source='gmo_fx' AND symbol=? AND timeframe='1m' "
            "AND price_type='bid' AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (symbol, int(ends.min()) - 5 * DAY_MS, int(ends.max())),
        ).fetchall()
    ts, op, lo, cl = (np.array(x) for x in zip(*rows, strict=True))
    out = [None]
    for prev, end in zip(ends[:-1], ends[1:], strict=True):
        i, j = np.searchsorted(ts, [prev, end])
        out.append((cl[i - 1], op[i:j], lo[i:j], cl[j - 1]) if i > 0 and j > i else None)
    return out


# {
#   "責務": {"measured_path": "実際の1分足から、日ごとの安値の変化とロスカットの約定の変化を返す"},
#   "引数": {"daily": "日の割合", "wins": "windowsの戻り値", "level": "ロスカットの水準"},
#   "戻り値": ["安値の変化", "約定の変化"]
# }
def measured_path(daily: np.ndarray, wins: list, level: float):
    low = np.minimum(daily, 0.0)
    fill = np.full(len(daily), level)
    for t, win in enumerate(wins):
        if win is None:
            continue
        base, opens, lows, _ = win
        rel = lows / base - 1
        low[t] = min(low[t], rel.min())
        hit = np.nonzero(rel <= level)[0]
        if hit.size:
            fill[t] = min(level, opens[hit[0]] / base - 1)
    return low, fill


# {
#   "責務": {"path_stats": "実際の順の複利の道筋の成績を返す"},
#   "引数": {"factor": "日ごとの元手の倍率", "cut": "ロスカットの日", "years": "年数", "capital": "元手"},
#   "戻り値": ["年率、終わりの円、最大の落ち込み、最悪の日、ロスカットの回数の辞書"]
# }
def path_stats(factor: np.ndarray, cut: np.ndarray, years: float, capital: float) -> dict:
    eq = np.cumprod(factor)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0))
    end = float(eq[-1])
    return {
        "複利の年率": float(end ** (1 / years) - 1) if end > 0 else -1.0,
        "終わりの円": end * capital,
        "最大の落ち込み": float(np.max(1 - eq / peak)),
        "最悪の日": float(factor.min() - 1),
        "最悪の日の円(元手10万円)": float((factor.min() - 1) * capital),
        "ロスカットの回数": int(cut.sum()),
        "元手の半分を割った": bool(eq.min() < 0.5),
    }


# {
#   "責務": {"best_leverage": "対数の成長が最大の倍率と、再標本の90%区間を返す"},
#   "引数": {"build": "倍率から日ごとの元手の倍率を作る関数", "paths": "再標本の数", "seed": "乱数"},
#   "戻り値": ["最大の倍率", "区間の下", "区間の上"]
# }
def best_leverage(build, paths: int, seed: int) -> list[float]:
    grid = np.arange(0.5, 24.01, 0.5)
    logs = np.array([np.log(np.maximum(build(float(x)), 1e-12)) for x in grid])
    idx = stationary_bootstrap_indices(logs.shape[1], 10.0, paths, np.random.default_rng(seed))
    picks = np.array([grid[np.argmax(logs[:, i].sum(axis=1))] for i in idx])
    return [float(grid[np.argmax(logs.sum(axis=1))]), *map(float, np.quantile(picks, [0.05, 0.95]))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/analysis/r29_carry_leverage.json"
    )
    args = parser.parse_args()
    cfg_path = ROOT / "config/r29_carry_leverage.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    s, pos, lc, intra, boot = (
        cfg[k] for k in ("series", "position", "loss_cut", "intraday", "bootstrap")
    )
    capital = cfg["capital_jpy"]

    d = pd.read_csv(args.carry)
    d = d[d["day"] < cfg["periods"]["all"][1]]
    name = s["symbol"].split("_")[0]
    daily, held = recover_held(
        d[f"{name}:always"].to_numpy(),
        d[f"{name}:filtered"].to_numpy(),
        s["old_roundtrip_bp"] / 2 / 1e4,
    )
    assert np.allclose(
        carry_pnl(daily, held, s["old_roundtrip_bp"] / 2 / 1e4), d[f"{name}:filtered"]
    )
    days = np.array([dt.date.fromisoformat(x) for x in d["day"]])
    ends = np.array([(x - dt.date(1970, 1, 1)).days for x in days]) * DAY_MS
    ends = ends + s["execution_hour_utc"] * 3_600_000

    # 日の中の逆行: 測れる期間の安値が終値の下げを超えた分を、前の20日の標準偏差で割る
    sigma = prior_sigma(daily, intra["vol_days"])
    a, b = (dt.date.fromisoformat(x) for x in intra["measured"])
    measured = (days >= a) & (days < b)
    first = int(np.argmax(measured))
    wins = [None] * len(d)
    span = slice(first - 1, int(np.nonzero(measured)[0][-1]) + 1)
    wins[span] = windows(args.data / "fx_trader.sqlite3", s["symbol"], ends[span])
    excess, gmo_move, used = [], [], []
    for t in np.nonzero(measured)[0]:
        if wins[t] is None or not np.isfinite(sigma[t]):
            continue
        base, _, lows, close = wins[t]
        excess.append(-(min(lows.min() / base - 1, 0.0) - min(close / base - 1, 0.0)) / sigma[t])
        gmo_move.append(close / base - 1)
        used.append(t)
    quant = np.quantile(excess, intra["quantiles"])
    extra = {"close": 0.0, "mid": quant[0], "tail": quant[1]}
    used = np.array(used)
    worst_t = int(used[np.argmin([wins[t][2].min() / wins[t][0] - 1 for t in used])])

    costs = {}
    for key in ("main", "stress"):
        model = load_fx_cost_model(slip_roundtrip_bp=s[f"{key}_slip_roundtrip_bp"])
        table = model.table(
            [s["symbol"]] * len(d), ends, 0, capital, venue="gmo_fx", quantile=s[f"{key}_quantile"]
        )
        costs[key] = table["total_bp"].to_numpy() / 2 / 1e4

    def factors(lev, version, cost_key="main", hold=held):
        level = cut_level(lev, lc["margin_rate"])
        if version == "measured":
            low, fill = measured_path(daily, wins, level)
        else:
            move = np.minimum(daily, 0.0)
            low = move - extra[version] * np.nan_to_num(sigma)
            fill = None
        return day_factors(
            daily, hold, costs[cost_key], low, lev, lc["margin_rate"], lc["extra_slip"], fill
        )

    out = {
        "固定値のSHA256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "入力のSHA256": hashlib.sha256(args.carry.read_bytes()).hexdigest(),
        "日の中の逆行": {
            "測れた日数": len(used),
            "超えた分÷前20日の標準偏差の分位": dict(
                zip(map(str, intra["quantiles"]), map(float, quant), strict=True)
            ),
            "終値の変化の相関(日の列とGMO)": float(np.corrcoef(gmo_move, daily[used])[0, 1]),
            "最も深い日": str(days[worst_t]),
            "最も深い日の安値の変化": float(wins[worst_t][2].min() / wins[worst_t][0] - 1),
            "最も深い日の終値の変化": float(daily[worst_t]),
        },
        "ロスカットの水準": {str(x): cut_level(x, lc["margin_rate"]) for x in pos["leverages"]},
        "道筋": {},
        "1年の分布": {},
        "常に持つ(比較)": {},
        "成長が最大の倍率": {},
    }
    periods = dict(cfg["periods"], measured=intra["measured"])
    for pname, (x, y) in periods.items():
        a, b = dt.date.fromisoformat(x), dt.date.fromisoformat(y)
        keep = (days >= a) & (days < b)
        years = (days[keep][-1] - days[keep][0]).days / 365.25
        dpy = keep.sum() / years
        versions = ["measured"] if pname == "measured" else intra["versions"]
        for version in versions:
            for lev in pos["leverages"]:
                key = f"{pname}|{version}|{lev:g}倍"
                f, cut = factors(lev, version)
                out["道筋"][key] = path_stats(f[keep], cut[keep], years, capital)
                fs, cs = factors(lev, version, "stress")
                out["道筋"][key]["辛い費用の複利の年率"] = path_stats(
                    fs[keep], cs[keep], years, capital
                )["複利の年率"]
                fa, ca = factors(lev, version, hold=np.ones(len(d)))
                out["常に持つ(比較)"][key] = path_stats(fa[keep], ca[keep], years, capital)
                if pname == "measured":
                    continue
                r = (f[keep] - 1) / lev
                for cutback in cfg["edge"]["haircuts"]:
                    out["1年の分布"][f"{key}|平均を{cutback:g}減"] = r17.year_distribution(
                        r,
                        None,
                        dpy,
                        lev,
                        mean_scale=1 - cutback,
                        n=boot["paths"],
                        seed=boot["seed"],
                    )
        if pname != "measured":
            out["成長が最大の倍率"][pname] = best_leverage(
                lambda x, k=keep: factors(x, "mid")[0][k], 500, boot["seed"]
            )
    # 追記(結果を見た後の診断。合否や固定値は変えない): 測れた期間で、近似の版と実測を比べる
    a, b = (dt.date.fromisoformat(x) for x in intra["measured"])
    years = (days[measured][-1] - days[measured][0]).days / 365.25
    check = {}
    for lev in pos["leverages"][1:]:
        level = cut_level(lev, lc["margin_rate"])
        low, fill = measured_path(daily, wins, level)
        runs = {v: factors(lev, v) for v in (*intra["versions"], "measured")}
        runs["実測の安値で窓開けなし"] = day_factors(
            daily, held, costs["main"], low, lev, lc["margin_rate"], lc["extra_slip"]
        )
        gaps = runs["measured"][1] & measured & (fill < level - 1e-12)
        check[f"{lev:g}倍"] = {
            v: {
                k: path_stats(f[measured], c[measured], years, capital)[k]
                for k in ("複利の年率", "ロスカットの回数")
            }
            for v, (f, c) in runs.items()
        } | {
            "水準より悪い約定の回数": int(gaps.sum()),
            "水準との差の最大": float(np.max(level - fill[gaps])) if gaps.any() else 0.0,
        }
    out["追記_測れた期間の版の比較"] = check
    out["追記_測れた期間の成長が最大の倍率"] = best_leverage(
        lambda x: factors(x, "measured")[0][measured], 500, boot["seed"]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["日の中の逆行"], ensure_ascii=False))
    print(json.dumps(out["成長が最大の倍率"], ensure_ascii=False))


if __name__ == "__main__":
    main()
