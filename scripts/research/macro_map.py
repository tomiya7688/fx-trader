# {
#   "責務": {"macro_map": "日次の関係の地図。FX・暗号資産の翌日・翌5日の動きと、金利・VIX・原油・ドル指数・信用・株・建玉報告(COT)・他の通貨の状態との関係を総当たりで測り、局面(VIXの高低)で条件付けた版も測る"},
#   "補足": [
#     "目的変数=21:00UTCの足の終値で決めた日次終値の、次の日(h=1)・次の5日(h=5)の対数収益を直近60日の荒さで割った値。特徴は『日付dの値は日付d+1の終値の判断から使う』(公表の遅れ1日)。COTは火曜の値を金曜の公表の後(+4日)から使う",
#     "特徴の変換: 5日変化・20日変化(直近252日の荒さで割る)と、252日の水準のz。FRED系列と、他の銘柄の過去5日・20日の収益",
#     "局面: VIXの水準を過去756日の三分位(その時点までで計算)で low/mid/high に分け、局面ごとにも測る",
#     "期間: FXは発見〜2018、確認2019〜2022、直近2023〜2026-08-28。暗号資産は発見〜2023-06、確認2023-07〜2024、直近2025〜。2026-08-29以降は使わない",
#     "試したセルをすべて数え、発見のp値でBH。発見でBHを通り確認で同じ向きかつ|t|>=2になった割合を複製率として出す",
#     "使い方: .venv/Scripts/python.exe scripts/research/macro_map.py --group fx|crypto"
#   ]
# }
import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
OUT = ROOT / "results" / "layers"
FX = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD")
CRYPTO = ("BTC_JPY", "ETH_JPY", "XRP_JPY", "LTC_JPY", "BCH_JPY")
HOLDOUT = pd.Timestamp("2026-08-29")
SPLIT = {
    "fx": {
        "disc": ("2012-06-01", "2019-01-01"),
        "conf": ("2019-01-01", "2023-01-01"),
        "recent": ("2023-01-01", "2026-08-29"),
    },
    "crypto": {
        "disc": ("2021-10-01", "2023-07-01"),
        "conf": ("2023-07-01", "2025-01-01"),
        "recent": ("2025-01-01", "2026-08-29"),
    },
}
FRED_RET = ("SP500", "NIKKEI225", "DCOILWTICO", "DTWEXBGS", "DEXJPUS", "DEXUSEU", "DEXUSUK")
FRED_LVL = (
    "DGS2",
    "DGS10",
    "DGS30",
    "DGS3MO",
    "T10Y2Y",
    "T10Y3M",
    "DFII10",
    "T10YIE",
    "T5YIE",
    "VIXCLS",
    "OVXCLS",
    "NFCI",
    "STLFSI4",
    "BAMLH0A0HYM2",
    "BAMLC0A0CM",
    "SOFR",
    "DFF",
    "WALCL",
)
DAY_H = 21


# {
#   "責務": {"daily_close": "時間足のキャッシュから、21:00UTCの足の終値(日次終値)を日付つきの系列にする"},
#   "引数": {"path_bid": "bidまたはtradeのnpz", "path_ask": "askのnpz(暗号資産はNone)"},
#   "戻り値": {"s": "日付(UTC)→終値の系列"}
# }
def daily_close(path_bid: Path, path_ask: Path | None) -> pd.Series:
    b = np.load(path_bid)
    sb = pd.Series(b["c"], index=pd.to_datetime(b["t"], unit="ms"))
    if path_ask is not None:
        a = np.load(path_ask)
        sa = pd.Series(a["c"], index=pd.to_datetime(a["t"], unit="ms"))
        idx = sb.index.intersection(sa.index)
        sb = (sb[idx] + sa[idx]) / 2
    sb = sb[sb.index.hour == DAY_H]
    sb.index = sb.index.normalize()
    return sb[~sb.index.duplicated()]


# {
#   "責務": {"load_external": "external.sqliteから、FRED系列とCOTを日付の格子へ読む(公表の遅れを入れた使える日付つき)"},
#   "引数": {"days": "日付の索引"},
#   "戻り値": {"fred": "FRED系列の表(値は日付dの値をd+1日から使える形にずらし済み)", "cot": "COTの純ポジションの表(火曜の値を+4日から使える形にずらし済み)"}
# }
def load_external(days: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = sqlite3.connect(
        f"file:{(ROOT / 'data' / 'external.sqlite3').as_posix()}?mode=ro", uri=True
    )
    ser = pd.read_sql(
        "select series_id, date, value from series where source in ('fred','fng','defillama')", con
    )
    ser["value"] = pd.to_numeric(ser["value"], errors="coerce")
    ser["date"] = pd.to_datetime(ser["date"])
    wide = ser.pivot_table(index="date", columns="series_id", values="value")
    wide = wide.reindex(days.union(wide.index)).ffill().reindex(days).shift(1)
    cot = pd.read_sql(
        "select code, date, oi, dealer_long, dealer_short, asset_long, asset_short, lev_long, lev_short from cot",
        con,
    )
    con.close()
    cot["date"] = pd.to_datetime(cot["date"]) + pd.Timedelta(days=4)
    cot["net_lev"] = pd.to_numeric(cot["lev_long"], errors="coerce") - pd.to_numeric(
        cot["lev_short"], errors="coerce"
    )
    cot["net_asset"] = pd.to_numeric(cot["asset_long"], errors="coerce") - pd.to_numeric(
        cot["asset_short"], errors="coerce"
    )
    parts = {}
    for code, g in cot.groupby("code"):
        g = g.set_index("date")
        for col in ("net_lev", "net_asset"):
            parts[f"cot_{code}_{col}"] = g[col].groupby(level=0).last()
    cw = pd.DataFrame(parts)
    cw = cw.reindex(days.union(cw.index)).ffill().reindex(days)
    return wide, cw


def zscore_change(x: pd.Series, k: int) -> pd.Series:
    d = x.diff(k)
    return d / d.rolling(252, min_periods=120).std()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    args = ap.parse_args()
    t0 = time.time()
    targets = {}
    for s in FX:
        targets[s] = daily_close(CACHE / f"fxcm_{s}_bid_1h.npz", CACHE / f"fxcm_{s}_ask_1h.npz")
    crypto = {s: daily_close(CACHE / f"gmo_crypto_{s}_trade_1h.npz", None) for s in CRYPTO}
    allc = pd.DataFrame({**targets, **crypto})
    days = pd.date_range("2012-01-01", HOLDOUT - pd.Timedelta(days=1), freq="D")
    if args.group == "fx":
        days = days[days.dayofweek < 5]  # FXは平日だけの格子(週末の欠けで荒さの窓が欠けないように)
    allc = allc.reindex(days)
    logc = np.log(allc)
    fred, cot = load_external(days)
    # 特徴の表
    feats: dict[str, pd.Series] = {}
    for sid in FRED_RET:
        if sid in fred:
            lx = np.log(fred[sid].where(fred[sid] > 0))
            for k in (5, 20):
                feats[f"{sid}_r{k}"] = zscore_change(lx, k)
    for sid in FRED_LVL:
        if sid in fred:
            x = fred[sid]
            for k in (5, 20):
                feats[f"{sid}_d{k}"] = zscore_change(x, k)
            feats[f"{sid}_lvl"] = (x - x.rolling(252, min_periods=120).mean()) / x.rolling(
                252, min_periods=120
            ).std()
    for sid in ("crypto_fng", "stablecoin_total_usd"):
        if sid in fred:
            x = fred[sid]
            feats[f"{sid}_d5"] = zscore_change(x, 5)
            feats[f"{sid}_lvl"] = (x - x.rolling(252, min_periods=120).mean()) / x.rolling(
                252, min_periods=120
            ).std()
    for c in cot.columns:
        x = cot[c]
        feats[f"{c}_lvl"] = (x - x.rolling(252, min_periods=60).mean()) / x.rolling(
            252, min_periods=60
        ).std()
    own = [c for c in allc.columns if allc[c].notna().sum() > 1000]
    shift = 1 if True else 0
    r1 = logc.diff()
    for s in own:
        for k in (5, 20):
            z = (logc[s] - logc[s].shift(k)) / (
                r1[s].rolling(60, min_periods=40).std() * np.sqrt(k)
            )
            feats[f"px_{s}_r{k}"] = z.shift(0)
    feats = {k: v.clip(-4, 4) for k, v in feats.items()}
    # VIXの局面(その時点までの過去756日の三分位)
    vix = fred["VIXCLS"]
    q1 = vix.rolling(756, min_periods=300).quantile(1 / 3)
    q2 = vix.rolling(756, min_periods=300).quantile(2 / 3)
    regime = {
        "all": pd.Series(True, index=days),
        "vix_low": vix <= q1,
        "vix_mid": (vix > q1) & (vix <= q2),
        "vix_high": vix > q2,
    }
    tgt_names = list(FX) if args.group == "fx" else [s for s in CRYPTO if s in own]
    periods = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SPLIT[args.group].items()}
    cells = []
    for tname in tgt_names:
        vol60 = r1[tname].rolling(60, min_periods=40).std()
        for h in (1, 5):
            # 判断は日dの終値(特徴は前日までの値を使える形にしてある)。目的は d→d+h の収益
            y = ((logc[tname].shift(-h) - logc[tname]) / (vol60 * np.sqrt(h))).clip(-4, 4)
            for fname, f in feats.items():
                if fname == f"px_{tname}_r5" or fname == f"px_{tname}_r20":
                    pass  # 同じ銘柄の過去の動きも含める(自己の慣性)
                prod = f * y
                for rname, rm in regime.items():
                    p = prod.where(rm.reindex(days).fillna(False))
                    row = {"target": tname, "h": h, "feature": fname, "regime": rname}
                    for pn, (a, b) in periods.items():
                        v = p[(p.index >= a) & (p.index < b)].dropna().to_numpy()
                        if len(v) < 150:
                            row[pn] = None
                            continue
                        ht = hac_tstat(v, lags=max(h, 5))
                        row[pn] = {
                            "n": len(v),
                            "ic": round(ht["mean"], 5),
                            "t": round(ht["t"], 2),
                            "p": ht["p"],
                        }
                    cells.append(row)
        print(f"{tname} 完了 {time.time() - t0:.0f}秒 セル{len(cells)}", flush=True)
    pv = np.array([c["disc"]["p"] if c["disc"] else 1.0 for c in cells])
    bh = benjamini_hochberg(pv, q=0.05)
    for c, rej, adj in zip(cells, bh["reject"], bh["adj_p"], strict=True):
        c["bh"] = bool(rej)
        c["adj_p"] = float(adj)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"macro_map_{args.group}.json").write_text(
        json.dumps({"n_cells": len(cells), "cells": cells}, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    print(f"セル数 {len(cells)} 秒 {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
