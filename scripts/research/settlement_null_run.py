# ruff: noqa: E501
"""決済日の仲値の後の売りを、近くの設定の格子、暦の帰無、試行のばらつきで調べます(R43)。

固定値は config/settlement_null.toml です。過去の1分足の再計算で、注文は出しません。投資の助言ではありません。
実行: python scripts/research/settlement_null_run.py --db data/fx_trader.sqlite3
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

from fx_trader.analysis import inference_overfit as io
from fx_trader.analysis.capital_metrics import ruin_probability
from fx_trader.flows import calendar
from fx_trader.flows import settlement_null as sn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r32_gotobi_execution as r32  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ZONE = ZoneInfo("Asia/Tokyo")
DAY_MS = 86_400_000


# {
#   "責務": {"load_window": "1組の片側の1分足の始値のうち、基準の時刻の前後の分だけを辞書で返す"},
#   "処理": ["日本は夏時間が無いため、UTCの1日の中の分で絞ります"],
#   "引数": {"db": "読み取り専用で開くDB", "source": "取得元", "pair": "組", "side": "bidかask", "start": "開始ミリ秒", "end": "終了ミリ秒", "window": "UTCの日の中の(開始, 終了)ミリ秒"},
#   "戻り値": {"book": "分の開始ミリ秒→始値"}
# }
def load_window(db: Path, source: str, pair: str, side: str, start: int, end: int, window) -> dict:
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=30)) as link:
        rows = link.execute(
            "SELECT start_ms, CAST(open AS REAL) FROM bars WHERE source=? AND symbol=? "
            "AND timeframe='1m' AND price_type=? AND start_ms>=? AND start_ms<? "
            f"AND start_ms%{DAY_MS} BETWEEN ? AND ?",
            (source, pair, side, start, end, window[0], window[1]),
        )
        return dict(rows.fetchall())


# {
#   "責務": {"days_of": "期間の営業日と、決済日(五十日と月末)の集合を返す"},
#   "引数": {"start": "初日", "end": "終わり(含まない)"},
#   "戻り値": {"business": "営業日の列", "settle": "決済日の集合"}
# }
def days_of(start: dt.date, end: dt.date) -> tuple[list, set]:
    last = end - dt.timedelta(days=1)
    business = [d for d in calendar.business_days(start, last, "JP") if start <= d < end]
    marked = calendar.gotobi_days(start, last) | calendar.month_end_days(start, last, "JP")
    return business, {d for d in business if d in marked}


# {
#   "責務": {"sharpes": "設定ごとの1回のシャープを、値のある日だけで出す"},
#   "引数": {"matrix": "日×設定"},
#   "戻り値": {"found": "設定ごとのシャープ"}
# }
def sharpes(matrix: np.ndarray) -> np.ndarray:
    return np.array([io.sharpe_ratio(c[np.isfinite(c)]) for c in matrix.T])


# {
#   "責務": {"deflate": "固定の版を、試行間の分散の仮定ごとに割り引く"},
#   "引数": {"x": "固定の版の決済日の値", "spreads": "名前→試行間のシャープの分散", "cfg": "固定値の[selection]"},
#   "戻り値": {"found": "シャープ、実効の標本数、仮定ごとのDSRと分岐点の試行数"}
# }
def deflate(x: np.ndarray, spreads: dict, cfg: dict) -> dict:
    n = io.hac_effective_n(x)
    sr = io.sharpe_ratio(x)
    skew, kurt = io.moments(x)
    found = {"events": int(x.size), "effective_n": n, "sharpe": sr, "variance": {}}
    spreads = {"null_assumption": 1.0 / (n - 1), **spreads}
    for name, var_sr in spreads.items():
        count = io.dsr_breakeven_trials(sr, var_sr, n, skew, kurt, cfg["level"])
        found["variance"][name] = {
            "var_sr": var_sr,
            "dsr": {str(k): io.dsr(sr, k, var_sr, n, skew, kurt) for k in cfg["trials"]},
            "breakeven_trials": None if math.isinf(count) else count,
        }
    return found


# {
#   "責務": {"measure": "1つの期間の、格子と帰無と対照と円を測る"},
#   "引数": {"db": "DB", "period": "期間の固定値", "cfg": "固定値の全部", "variants": "格子の設定の列"},
#   "戻り値": {"found": "結果の辞書", "settle": "決済日の日×設定"},
#   "エラー": {"SystemExit": "価格が1行もない"}
# }
def measure(db: Path, period: dict, cfg: dict, variants: list) -> tuple[dict, np.ndarray]:
    start, end = (dt.date.fromisoformat(period[k]) for k in ("after", "before"))
    business, settle = days_of(start, end)
    anchors = calendar.local_ms(business, cfg["anchor"], "Asia/Tokyo")
    base = int(anchors[0]) % DAY_MS
    reach = max(cfg["entry_offsets"]) + max(cfg["holds"])
    window = (base + min(cfg["entry_offsets"]) * 60_000, base + reach * 60_000)
    lo, hi = (int(dt.datetime.combine(d, dt.time(), ZONE).timestamp() * 1000) for d in (start, end))
    data = {
        p: tuple(load_window(db, period["source"], p, s, lo, hi, window) for s in ("bid", "ask"))
        for p in period["pairs"]
    }
    if not all(bid and ask for bid, ask in data.values()):
        raise SystemExit(f"価格がありません: {period}")
    fee = cfg["fee_roundtrip_bp"]
    matrix = sn.variant_matrix(data, anchors, variants, fee)
    fixed = variants.index(tuple(cfg["fixed"]))
    # 固定の版の値がない日は、実際の日にも引き直しの対象にも入れません
    valid = np.isfinite(matrix[:, fixed])
    business = [d for d, ok in zip(business, valid, strict=True) if ok]
    anchors, matrix = anchors[valid], matrix[valid]
    picked = np.array([d in settle for d in business])
    month = np.array([d.year * 12 + d.month for d in business])
    years = (end - start).days / 365.25
    money = {**cfg["money"], "bootstrap_block": cfg["bootstrap"]["mean_block"]}
    money.update(bootstrap_b=cfg["bootstrap"]["draws"], seed=cfg["bootstrap"]["seed"])
    on = matrix[picked]
    x = on[:, fixed]
    found: dict = {
        "business_days": len(business),
        "missing_days": int((~valid).sum()),
        "settlement_days": int(picked.sum()),
        "fixed": r32.describe(x, years, money),
        "other_days_mean_bp": float(matrix[~picked, fixed].mean()),
        "calendar_null": sn.calendar_test(
            matrix, month, picked, fixed, cfg["null"]["draws"], cfg["null"]["seed"]
        ),
    }
    best = found["calendar_null"]["best_column"]
    found["calendar_null"]["best_variant"] = list(variants[best])
    found["calendar_null"]["best_mean_bp"] = float(np.nanmean(on[:, best]))
    found["shifted"] = {}
    for shift in cfg["null"]["shifts"]:
        chosen = set(sn.shifted_days(business, settle, shift))
        mask = np.array([d in chosen for d in business])
        y = matrix[mask, fixed]
        found["shifted"][str(shift)] = {
            "events": int(mask.sum()),
            "mean_bp": float(y.mean()),
            "hac_t": io.hac_tstat(y)["t"],
        }
    # 建てだけを遅らせる版(R32の定義)。格子とは別の参考
    exit_at = cfg["fixed"][0] + cfg["fixed"][1]
    delays = [(d, exit_at - d, -1) for d in cfg["delay"]["entries"]]
    late = sn.variant_matrix(data, anchors[picked], delays, fee)
    found["entry_delay"] = {
        str(d[0]): r32.describe(c[np.isfinite(c)], years, money)
        for d, c in zip(delays, late.T, strict=True)
    }
    # 結果を見た後に足した集計: 始値と1分遅れの同じ日の差、元手が半分になる確率
    gap = late[:, 0] - late[:, 1]
    found["posthoc_first_minute"] = r32.describe(gap[np.isfinite(gap)], years, money)
    scale = cfg["money"]["leverage"] / 1e4
    found["posthoc_half_loss"] = {
        str(d[0]): ruin_probability(c[np.isfinite(c)] * scale)
        for d, c in zip(delays, late.T, strict=True)
    }
    # 近くの設定
    near = {}
    for entry in cfg["neighbours"]["entries"]:
        for hold in cfg["neighbours"]["holds"]:
            c = on[:, variants.index((entry, hold, cfg["fixed"][2]))]
            near[f"{entry}/{hold}"] = r32.describe(c[np.isfinite(c)], years, money)
    found["neighbours"] = near
    sell = np.array([v[2] < 0 for v in variants])
    mean = np.nanmean(on, axis=0)
    found["grid"] = {
        "sell_positive": int((mean[sell] > 0).sum()),
        "buy_positive": int((mean[~sell] > 0).sum()),
        "per_side": int(sell.sum()),
        "sell_mean_bp": {
            f"{v[0]}/{v[1]}": round(float(m), 3)
            for v, m, s in zip(variants, mean, sell, strict=True)
            if s
        },
    }
    full = on[np.isfinite(on).all(axis=1)]
    boot = cfg["bootstrap"]
    spa = io.hansen_spa(full, b=boot["draws"], mean_block=boot["mean_block"], seed=boot["seed"])
    wolf = io.romano_wolf(full, b=boot["draws"], mean_block=boot["mean_block"], seed=boot["seed"])
    pbo = io.cscv_pbo(full)
    found["family"] = {
        "complete_days": int(len(full)),
        "effective_trials": sn.effective_trials(full),
        "spa": spa,
        "romano_wolf_fixed_adj_p": float(wolf["adj_p"][fixed]),
        "romano_wolf_rejected": int((wolf["adj_p"] < 0.05).sum()),
        "pbo": pbo["pbo"],
        "pbo_prob_loss": pbo["prob_loss"],
        "pbo_median_oos_of_best": pbo["median_oos_of_best"],
    }
    s = sharpes(on)
    found["trial_sharpe_variance"] = {
        "all": float(s.var(ddof=1)),
        "sell": float(s[sell].var(ddof=1)),
        "fixed_rank": int((s > s[fixed]).sum()) + 1,
    }
    return found, x


def main() -> None:
    ap = argparse.ArgumentParser(description="決済日の売りの近くの設定と暦の帰無(R43)")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "config/settlement_null.toml")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "results/analysis/audit/settlement_null.json"
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    variants = [(e, h, s) for e in cfg["entry_offsets"] for h in cfg["holds"] for s in cfg["sides"]]
    out: dict = {"config": cfg, "variants": len(variants), "periods": {}}
    values = {}
    for name, period in cfg["periods"].items():
        out["periods"][name], values[name] = measure(args.db, period, cfg, variants)
        print(name, "done", flush=True)
    for name, x in values.items():
        spread = out["periods"][name]["trial_sharpe_variance"]
        chosen = out["periods"]["fxcm_selection"]["trial_sharpe_variance"]
        out["periods"][name]["deflated"] = deflate(
            x,
            {
                "measured_all": spread["all"],
                "measured_sell": spread["sell"],
                "selection_period_all": chosen["all"],
            },
            cfg["selection"],
        )
        # 結果を見た後に足した集計: 試行の本数を、相関から数えた独立な数にした割引
        count = round(out["periods"][name]["family"]["effective_trials"])
        row = out["periods"][name]["deflated"]
        n, skew, kurt = row["effective_n"], *io.moments(x)
        row["posthoc_effective_trials"] = {
            "trials": count,
            "dsr": {
                key: io.dsr(row["sharpe"], count, v["var_sr"], n, skew, kurt)
                for key, v in row["variance"].items()
            },
        }
    main_period = out["periods"]["gmo"]
    rules = cfg["pass"]
    checks = {
        "family_calendar": main_period["calendar_null"]["family_p"] < rules["family_p"],
        "neighbours_positive": all(v["mean_bp"] > 0 for v in main_period["neighbours"].values()),
        "dsr_measured_variance": main_period["deflated"]["variance"]["measured_all"]["dsr"][
            str(cfg["selection"]["trials"][0])
        ]
        >= rules["dsr"],
        "replication": out["periods"]["fxcm_later"]["calendar_null"]["single_p"]
        < rules["single_p"],
    }
    out["verdict"] = {**checks, "passed": all(checks.values())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8"
    )
    print(json.dumps(out["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    main()
