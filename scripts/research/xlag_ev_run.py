# {
#   "責務": {"xlag_ev_run": "合図ごとの期待値モデル(成績・値動き・外部要因)を前向きに学習し、固定の規則と同じ口座で比べる"},
#   "補足": [
#     "版は結果を見る前に固定(docs/features/integration-redesign.md の3.4)。外部要因は、ずらした対照(7日前の値)も付ける",
#     "取引の表は xlag_trades_run.py が作る(手元のみ)。結果は集計だけを results/flows/xlag_ev.json に書く"
#   ]
# }
import argparse
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows import ev_model

_spec = importlib.util.spec_from_file_location(
    "regime", Path(__file__).with_name("flow_xlag_regime_run.py")
)
_regime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_regime)

SLIP_BP = 1.0
MARGIN_BP = 1.0
WAIT_S = 10
CAPITAL = 100_000.0
EXTERNAL = ["oi_change", "taker_ratio", "ls_ratio", "top_ratio", "funding"]


# {
#   "責務": {"external_matrix": "取引ごとに、前日(UTC)までの外部要因を作る。placebo_days日ずらした対照も作れる"},
#   "引数": {
#     "metrics": "指標の保存先", "lead": "先行側の銘柄名", "entry_s": "建てた秒", "way": "向き",
#     "placebo_days": "ずらす日数(0なら前日)"
#   },
#   "戻り値": ["特徴量(行×列。向きを掛けた列を含む)"]
# }
def external_matrix(metrics: Path, lead: str, signal_s, way, placebo_days: int) -> np.ndarray:
    table = _regime.daily_features(metrics, lead)
    table = table[_regime.FEATURES].copy()
    table["taker_ratio"] = np.log(table["taker_ratio"].where(table["taker_ratio"] > 0))
    table["ls_ratio"] = np.log(table["ls_ratio"].where(table["ls_ratio"] > 0))
    table["top_ratio"] = np.log(table["top_ratio"].where(table["top_ratio"] > 0))
    table["funding"] = table["funding"] * 1e4
    lag = 1 + placebo_days
    days = [dt.date(1970, 1, 1) + dt.timedelta(days=int(s // 86400)) for s in signal_s]
    known = table.shift(lag)
    cols = []
    for name in EXTERNAL:
        values = known[name].reindex(days).to_numpy(dtype=float)
        cols.append(values)
        cols.append(values * way)
    return np.stack(cols, 1)


# {
#   "責務": {"account": "建てた取引から、10万円の口座の日ごとの収益率(bp)を作る"},
#   "引数": {"net_bp": "費用後の値幅", "close_s": "決済の秒", "lev": "倍率"},
#   "戻り値": ["日の番号", "日ごとの収益率(bp)"]
# }
def account(net_bp, close_s, lev: float):
    day = (close_s // 86400).astype(np.int64)
    first, last = day.min(), day.max()
    out = np.zeros(last - first + 1)
    np.add.at(out, day - first, net_bp * lev)
    return np.arange(first, last + 1), out


# {
#   "責務": {"summarize": "日ごとの収益率(bp)から、複利の倍率と指標を出す"},
#   "引数": {"daily": "日ごとの収益率(bp)", "trades": "建てた件数"},
#   "戻り値": ["指標の辞書"]
# }
def summarize(daily: np.ndarray, trades: int) -> dict:
    growth = np.cumprod(1.0 + daily / 1e4)
    peak = np.maximum.accumulate(growth)
    traded = daily != 0
    return {
        "trades": int(trades),
        "days": int(daily.size),
        "mean_bp_per_day": float(daily.mean()),
        "multiple_period": float(growth[-1]),
        "multiple_per_year": float(growth[-1] ** (365.0 / daily.size)),
        "sharpe_daily": float(daily.mean() / daily.std()) if daily.std() > 0 else 0.0,
        "win_rate_all_days": float((daily > 0).mean()),
        "win_rate_traded_days": float((daily[traded] > 0).mean()) if traded.any() else None,
        "max_drawdown": float((growth / peak - 1.0).min()),
        "trades_per_day": float(trades / daily.size),
    }


# {
#   "責務": {"main": "取引の表を読み、版ごとに前向きの予想と口座の成績を出して保存する"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果の集計のJSONを書く"]
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_ev.json"))
    parser.add_argument("--alpha", type=float, default=300.0)
    parser.add_argument("--halflife", type=float, default=90.0)
    parser.add_argument("--min-train", type=int, default=800)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    items = [s for s in cfg["symbols"] if (args.trades / f"{s['name']}.npz").exists()]
    parts = []
    for k, item in enumerate(items):
        z = np.load(args.trades / f"{item['name']}.npz")
        n = z["pnl_bp"].size
        d = {key: z[key] for key in z.files}
        d["sym"] = np.full(n, k)
        d["fee"] = np.full(n, item["fee_bp_side"])
        d["min_units"] = np.full(n, item["min_units"])
        d["ext"] = external_matrix(args.metrics, item["lead"], d["signal_s"], d["way"], 0)
        d["ext_placebo"] = external_matrix(args.metrics, item["lead"], d["signal_s"], d["way"], 7)
        parts.append(d)
    keys = parts[0].keys()
    t = {key: np.concatenate([p[key] for p in parts]) for key in keys}
    order = np.argsort(t["signal_s"], kind="stable")
    t = {key: v[order] for key, v in t.items()}
    net = t["pnl_bp"] - 2.0 * t["fee"] - SLIP_BP
    close_s = t["entry_s"] + t["hold"] + WAIT_S
    way = t["way"]
    # 成績の特徴(合図より前に決済した取引だけ)
    tmean, tcount = ev_model.trailing_performance(t["sym"], t["signal_s"], close_s, net, 50)
    perf = np.stack([tmean, np.log1p(tcount), t["fee"]], 1)
    hour = t["hour_jst"] / 24.0 * 2 * np.pi
    day = t["weekday"] / 7.0 * 2 * np.pi
    motion = np.stack(
        [
            t["abs_dev"], np.log(t["look"]), t["hold"] / 300.0, t["vol10m"], t["vol1h"],
            t["spread60"], t["intensity60"], t["lead_move60"] * way,
            t["follow_move60"] * way, t["usd_move1h"] * way,
            np.sin(hour), np.cos(hour), np.sin(day), np.cos(day),
        ],
        1,
    )  # fmt: skip
    versions = {
        "基準2:成績だけ": perf,
        "提案1:成績+値動き": np.concatenate([perf, motion], 1),
        "提案2:成績+値動き+外部要因": np.concatenate([perf, motion, t["ext"]], 1),
        "対照:外部要因を7日ずらす": np.concatenate([perf, motion, t["ext_placebo"]], 1),
    }
    month_edges = np.array(
        [int(dt.datetime(2026, m, 1, tzinfo=dt.UTC).timestamp()) for m in range(1, 13)]
    )
    able = CAPITAL * 1.0 / t["price"] >= t["min_units"]  # 倍率1での最小注文
    results: dict = {"symbols": [i["name"] for i in items], "rows": int(net.size), "versions": {}}
    window = None
    preds = {}
    for name, x in versions.items():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        preds[name] = ev_model.walk_forward(
            x, net, t["signal_s"], close_s, month_edges, args.alpha, args.halflife, args.min_train
        )
        window = np.isfinite(preds[name]) if window is None else window & np.isfinite(preds[name])
    start = int(t["signal_s"][window].min()) if window.any() else 0
    results["test_start_day"] = str(dt.date(1970, 1, 1) + dt.timedelta(days=start // 86400))
    pool = (t["signal_s"] >= start) & able

    def run(label: str, pred) -> None:
        pred = np.where(pool, pred, np.nan)
        take = ev_model.take_first(pred, t["signal_s"], close_s, MARGIN_BP)
        row = {"per_trade_bp": float(net[take].mean()) if take.size else None}
        for lev in (1.0, 2.0):
            days, daily = account(net[take], close_s[take], lev)
            # 検証期間の全日(建てない日も0で数える)
            span = np.arange(start // 86400, int(close_s[pool].max() // 86400) + 1)
            series = np.zeros(span.size)
            np.add.at(series, days - span[0], daily)
            row[f"lev{lev:g}"] = summarize(series, take.size)
        by_symbol = {}
        for k, item in enumerate(items):
            m = t["sym"][take] == k
            if m.any():
                by_symbol[item["name"]] = {"n": int(m.sum()), "mean": float(net[take][m].mean())}
        row["by_symbol"] = by_symbol
        results["versions"][label] = row

    rule = (t["look"] == 3600) & (t["hold"] == 300) & (t["abs_dev"] >= 24.0)
    run("基準1:偏差24bp以上の固定の規則", np.where(rule, 10.0, -10.0))
    run("参考:全部建てる(偏差8bp以上、最初の合図)", np.full(net.size, 10.0))
    for name in versions:
        run(name, preds[name])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    for label, row in results["versions"].items():
        m = row["lev2"]
        print(
            f"{label}: 取引{m['trades']} 1取引{row['per_trade_bp']} "
            f"倍率2の1年換算{m['multiple_per_year']:.2f}倍 シャープ{m['sharpe_daily']:.2f} "
            f"勝率(全日){m['win_rate_all_days']:.2f} DD{m['max_drawdown']:.2f}"
        )


if __name__ == "__main__":
    main()
