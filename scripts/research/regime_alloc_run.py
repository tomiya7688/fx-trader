"""局面別の配分を、固定の建玉の円と、局面の列を円環でずらす帰無で測ります。

局面と版と合否は docs/features/regime-allocation.md にあります。2026-08-29以降の行は使いません。
行列は streams_integrate.py と同じ読み込みと控えを使います。
"""

import argparse
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.capital_metrics import capital_metrics
from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.integration import regime_alloc as ra
from fx_trader.integration.admissibility import apply_pool
from fx_trader.integration.market_context import align, rough_context
from fx_trader.integration.streams import trading_day

CUT = 20693  # 2026-08-28(日番号)
START = 19600  # 評価の開始日
FIRST = START - ra.REGIME_WIN  # 局面を使う区間の最初の日。帰無のずらしもこの区間の中で行う
YEN_PER_BP = 10
DAY_MS = 86_400_000
BAR_MS = 300_000
KINDS = ("L1", "L2", "L3", "L4", "L5")


# {
#   "責務": {"load_script": "同じフォルダの測定の道具を部品として読む"},
#   "引数": {"name": "ファイル名(拡張子なし)"},
#   "戻り値": {"module": "読み込んだモジュール"}
# }
def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {
#   "責務": {"btc_context": "BTCの1分足から、日ごとの荒さ、6場面、向きの3段階を返す"},
#   "処理": ["5分の格子の終値にする", "荒さと場面は既存の因果の関数で決める", "向きは20日の対数の騰落"],
#   "引数": {"db": "価格のデータベース"},
#   "戻り値": {"days": "日番号", "level": "荒さ", "label6": "6場面", "trend": "向きの3段階"}
# }
def btc_context(db: Path):
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    rows = con.execute(
        "select start_ms, cast(close as real) from bars where source='gmo_crypto' "
        "and symbol='BTC' and price_type='trade' and timeframe='1m' and start_ms<? order by start_ms",
        ((CUT + 1) * DAY_MS,),
    )
    a = np.fromiter(rows, dtype=np.dtype([("t", "i8"), ("c", "f8")]))
    con.close()
    t0 = (a["t"][0] // BAR_MS) * BAR_MS
    slot = (a["t"] - t0) // BAR_MS
    close = np.full(int(slot[-1]) + 1, np.nan)
    close[slot] = a["c"]  # 同じ格子では後の足が残る
    days, level, label6 = rough_context(t0, BAR_MS, close)
    day = trading_day(t0 + BAR_MS * np.arange(len(close)))
    last = pd.Series(close).groupby(day).last().reindex(days)
    trend = ra.tercile_labels(np.log(last).diff(20).to_numpy())
    return days, level, label6, trend


# {
#   "責務": {"fx_context": "ドル円の日の高安幅の20日平均を、前の日までの3段階にする"},
#   "処理": ["取引日ごとの高値と安値を読む", "足の少ない日を外す", "値がある日の並びで段階を決める(週末は不明)"],
#   "引数": {"db": "価格のデータベース"},
#   "戻り値": {"days": "取引日の番号", "label": "荒さの3段階"}
# }
def fx_context(db: Path):
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    rows = con.execute(
        "select (start_ms+7200000)/86400000 d, max(cast(high as real)), min(cast(low as real)), "
        "count(*) from bars where source='fxcm' and symbol='USD_JPY' and price_type='bid' "
        "and timeframe='1m' and start_ms>=? and start_ms<? group by d order by d",
        ((FIRST - 600) * DAY_MS, (CUT + 1) * DAY_MS),
    ).fetchall()
    con.close()
    d = pd.DataFrame(rows, columns=["day", "high", "low", "n"])
    d = d[d["n"] >= 600]
    width = ((d["high"] - d["low"]) / d["low"]).rolling(20, min_periods=20).mean()
    return d["day"].to_numpy(), ra.tercile_labels(width.to_numpy())


# {
#   "責務": {"bundle_table": "束と局面ごとの、固定の建玉の円の日平均と日数とHACのt値の表を作る"},
#   "処理": ["束は稼働する流れの等配分", "評価の期間の全部を使う記述で、配分の根拠ではない",
#            "毎日同じ値の束はt値を非数にする"],
#   "引数": {"m": "日×流れの表(評価の期間)", "labels": "局面名から日ごとの局面への辞書"},
#   "戻り値": {"table": "束、局面の種類、局面、日数、円の日平均、t値の表"}
# }
def bundle_table(m: pd.DataFrame, labels: dict) -> pd.DataFrame:
    bundles = m.columns.str.split("|").str[0]
    out = []
    for bundle in sorted(set(bundles)):
        daily = m.loc[:, bundles == bundle].mean(axis=1)
        for kind, label in labels.items():
            for g in np.unique(label[label > 0]):
                x = (daily[label == g].dropna() * YEN_PER_BP).to_numpy()
                if len(x) < 60:
                    continue
                h = hac_tstat(x)
                # 毎日ほぼ同じ値の束は、揺れがないのでt値を出さない
                flat = np.std(x) <= 1e-9 * max(abs(h["mean"]), 1.0)
                out.append((bundle, kind, int(g), len(x), h["mean"], np.nan if flat else h["t"]))
    return pd.DataFrame(out, columns=["bundle", "kind", "regime", "days", "yen_per_day", "t"])


# {
#   "責務": {"summary": "1つの版の、円と元手の成績を返す"},
#   "引数": {"bp": "評価の期間の日の損益(bp)", "days": "日番号"},
#   "戻り値": {"row": "合計、年の平均、下げ、年ごと、日シャープ、複利、年率変動20%の成績"}
# }
def summary(bp, days) -> dict:
    yen = pd.Series(bp * YEN_PER_BP, index=pd.to_datetime(days, unit="D"))
    cum = np.r_[0.0, yen.cumsum()]
    equity = np.r_[1.0, np.cumprod(1.0 + bp / 1e4)]
    scaled = capital_metrics(bp)
    return {
        "total_yen": float(yen.sum()),
        "per_year_yen": float(yen.sum() / (len(yen) / 365)),
        "max_dd_yen": float((np.maximum.accumulate(cum) - cum).max()),
        "worst_day_yen": float(yen.min()),
        "by_year_yen": {
            int(a): round(float(v)) for a, v in yen.groupby(yen.index.year).sum().items()
        },
        "sharpe_day": ra.sharpe(bp),
        "compound_final_yen": float(100_000 * equity[-1]),
        "compound_max_dd": float(1.0 - (equity / np.maximum.accumulate(equity)).min()),
        "vol20": {k: scaled[k] for k in ("lev", "cagr", "sharpe", "max_dd", "ruin_p", "final_yen")},
    }


# {
#   "責務": {"main": "版ごとの円、帰無の確率、束と局面の表を作って保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONとCSVを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="局面別の配分の測定")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--pool", choices=("clean", "strict"), default="clean")
    ap.add_argument("--nulls", type=int, default=500)
    ap.add_argument("--out", type=Path, default=Path("results/integration"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    integrate = load_script("streams_integrate")
    cache = integrate.matrix_cache(args.folder, 200)
    if cache.exists():
        # 控えはこの道具自身が手元で書いたファイルだけを読む(外部から受け取らない)
        full = pd.read_pickle(cache)
    else:
        full = integrate._load_matrix_mod().load_matrix(args.folder, 200)
        cache.parent.mkdir(parents=True, exist_ok=True)
        full.to_pickle(cache)
    full = full.sort_index()
    full = apply_pool(full, args.pool)
    full = full[full.index <= CUT]
    gaps = int((np.diff(full.index.to_numpy()) != 1).sum())
    print(f"版 {args.pool}: {full.shape[1]}本、行 {len(full)}、日の飛び {gaps}")
    # 基準の平均は全部の行で作り、局面を使う区間を切り出す
    mean = ra.overall_mean(full.to_numpy())
    at = full.index >= FIRST
    m, mean, days = full.to_numpy()[at], mean[at], full.index.to_numpy()[at]
    if np.any(np.diff(days) != 1):
        raise SystemExit("局面を使う区間の行が暦の連続した日ではありません")
    bdays, level, label6, trend = btc_context(args.db)
    fdays, fx = fx_context(args.db)
    labels = {
        "L1": align(bdays, level, days),
        "L2": align(bdays, label6, days),
        "L3": align(fdays, fx, days),
        "L4": align(bdays, trend, days),
        "L5": ra.weekend_labels(days),
    }
    ev = days >= START
    for kind, label in labels.items():
        print(
            kind, "不明の割合(全区間)", round(float((label == 0).mean()), 3), np.bincount(label[ev])
        )
    fu = ra.portfolio(m, *ra.weights("Fu", m, labels["L1"], mean=mean))
    base = ra.sharpe(fu[ev])
    names = [f"{k}-{v}" for k in KINDS for v in ra.VARIANTS]

    # 局面の列の組から、版ごとの日の損益を作る
    def run(shift: int):
        out = []
        for kind in KINDS:
            label = np.roll(labels[kind], shift)
            stats = ra.group_stats(m, label)
            for v in ra.VARIANTS:
                out.append(ra.portfolio(m, *ra.weights(v, m, label, mean=mean, stats=stats))[ev])
        return out

    real = run(0)
    observed = np.array([ra.sharpe(x) - base for x in real])
    result = {"pool": args.pool, "streams": int(m.shape[1]), "days": int(ev.sum())}
    result["Fu"] = summary(fu[ev], days[ev])
    print(f"Fu 合計{result['Fu']['total_yen']:+.0f}円 日シャープ{base:+.4f}")
    sys.stdout.flush()
    null = np.empty((args.nulls, len(names)))
    totals = np.empty((args.nulls, len(names)))
    for i, shift in enumerate(ra.null_shifts(len(m), args.nulls, seed=0)):
        series = run(int(shift))
        null[i] = [ra.sharpe(x) - base for x in series]
        totals[i] = [x.sum() * YEN_PER_BP for x in series]
        if (i + 1) % 50 == 0:
            print(f"帰無 {i + 1}/{args.nulls}", flush=True)
    raw, adjusted = ra.p_values(observed, null)
    years = pd.to_datetime(days[ev], unit="D").year
    for j, name in enumerate(names):
        row = summary(real[j], days[ev])
        diff = real[j] - fu[ev]
        wins = {
            int(y): float(ra.sharpe(real[j][years == y]) - ra.sharpe(fu[ev][years == y]))
            for y in sorted(set(years))
        }
        row.update(
            sharpe_diff=float(observed[j]),
            p_raw=float(raw[j]),
            p_adjusted=float(adjusted[j]),
            null_sharpe_diff_mean=float(null[:, j].mean()),
            null_total_yen_mean=float(totals[:, j].mean()),
            sharpe_diff_by_year=wins,
            diff_hac_t=hac_tstat(diff)["t"],
        )
        row["passed"] = bool(
            adjusted[j] < 0.05
            and row["total_yen"] > result["Fu"]["total_yen"]
            and sum(v > 0 for v in wins.values()) >= 3
        )
        result[name] = row
        print(
            f"{name} 合計{row['total_yen']:+.0f}円(帰無平均{row['null_total_yen_mean']:+.0f}) "
            f"差{observed[j]:+.4f} p{raw[j]:.3f} 調整{adjusted[j]:.3f} "
            f"年{sum(v > 0 for v in wins.values())}/{len(wins)} {'合格' if row['passed'] else ''}"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"regime_alloc_{args.pool}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    table = bundle_table(full.iloc[full.index >= START], {k: v[ev] for k, v in labels.items()})
    table.round(3).to_csv(args.out / f"regime_bundles_{args.pool}.csv", index=False)


if __name__ == "__main__":
    main()
