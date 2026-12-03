# {
#   "責務": {"layers_regime": "時間足のキャッシュ(生の1分足から作成)だけを使い、10手法×時間幅2×局面17を測り、『予想の力・取引の勝ち・日の勝ち・稼ぐ力』の4層を別々に出す。さらに、発見期間で得意と判定した局面だけで使う版を、確認期間と直近で測る"},
#   "補足": [
#     "文書の既存の数字には頼らない。入力は scripts/research/raw_cache.py が作る npz だけ",
#     "判断は各時間足の終わり(足の始まり+1時間)に行い、その時刻の終値で建て、h時間後の終値で決済する。未来の足は使わない",
#     "費用: FXは買値と売値の終値の差(実測)の半分ずつを入りと出に引く。暗号資産は買値・売値の記録が無いので、往復の仮定(既定4bp、--crypto-cost)を引く",
#     "期間: 発見・確認・直近に分け、2026-08-29以降は使わない(保留)。FX 発見〜2018、確認2019〜2022、直近2023〜。暗号 発見〜2023-06、確認2023-07〜2024、直近2025〜",
#     "局面は判断の時点までの情報だけで決める固定の区切り(結果を見て変えない)。試したセルの数を数えて報告する",
#     "使い方: .venv/Scripts/python.exe scripts/research/layers_regime.py --group fx|crypto"
#   ]
# }
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat

CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
OUT = Path(__file__).resolve().parents[2] / "results" / "layers"
FX_SYMBOLS = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD")
CRYPTO_SYMBOLS = (
    "BTC_JPY",
    "ETH_JPY",
    "XRP_JPY",
    "SOL_JPY",
    "DOGE_JPY",
    "LTC_JPY",
    "BCH_JPY",
    "ADA_JPY",
    "DOT_JPY",
    "LINK_JPY",
    "ATOM_JPY",
)
HOLDOUT = pd.Timestamp("2026-08-29")
PERIODS = {
    "fx": {
        "disc": ("2012-01-01", "2019-01-01"),
        "conf": ("2019-01-01", "2023-01-01"),
        "recent": ("2023-01-01", "2026-08-29"),
    },
    "crypto": {
        "disc": ("2021-04-01", "2023-07-01"),
        "conf": ("2023-07-01", "2025-01-01"),
        "recent": ("2025-01-01", "2026-08-29"),
    },
}
HORIZONS = (4, 24)


# {
#   "責務": {"load_group": "キャッシュから銘柄群の終値と(FXなら)スプレッドを、1時間ごとの完全な格子に読み込む"},
#   "引数": {"group": "fx か crypto"},
#   "戻り値": {"close": "終値の表(行=足の始まり、列=銘柄、欠けはNaN)", "spread_bp": "スプレッド(bp)の表。暗号資産はNaN"}
# }
def load_group(group: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    close, spread = {}, {}
    if group == "fx":
        for s in FX_SYMBOLS:
            b = np.load(CACHE / f"fxcm_{s}_bid_1h.npz")
            a = np.load(CACHE / f"fxcm_{s}_ask_1h.npz")
            sb = pd.Series(b["c"], index=pd.to_datetime(b["t"], unit="ms"))
            sa = pd.Series(a["c"], index=pd.to_datetime(a["t"], unit="ms"))
            idx = sb.index.intersection(sa.index)
            mid = (sb[idx] + sa[idx]) / 2
            close[s] = mid
            spread[s] = (sa[idx] - sb[idx]) / mid * 1e4
    else:
        for s in CRYPTO_SYMBOLS:
            d = np.load(CACHE / f"gmo_crypto_{s}_trade_1h.npz")
            close[s] = pd.Series(d["c"], index=pd.to_datetime(d["t"], unit="ms"))
    c = pd.DataFrame(close)
    full = pd.date_range(c.index.min(), c.index.max(), freq="h")
    c = c.reindex(full)
    sp = (
        pd.DataFrame(spread).reindex(full)
        if spread
        else pd.DataFrame(np.nan, index=full, columns=c.columns)
    )
    return c, sp


# {
#   "責務": {"make_signals": "10手法の合図(+1買い・-1売り・0見送り)を作る。どれも判断の時点までの足だけを使う"},
#   "引数": {"logc": "対数終値の表", "fwd": "h時間先の対数収益の表(tod手法の過去分だけに使う)", "h": "保有時間"},
#   "戻り値": {"signals": "手法名→合図の表"}
# }
def make_signals(logc: pd.DataFrame, fwd: pd.DataFrame, h: int) -> dict[str, pd.DataFrame]:
    r1 = logc.diff()
    sig: dict[str, pd.DataFrame] = {}
    for k in (4, 24, 72):
        m = np.sign(logc - logc.shift(k))
        sig[f"mom{k}"] = m
        sig[f"rev{k}"] = -m
    mu = logc.rolling(24, min_periods=20).mean()
    sd = logc.rolling(24, min_periods=20).std()
    z = (logc - mu) / sd
    sig["bb_mr"] = -np.sign(z).where(z.abs() > 2, 0.0)
    sig["bb_bo"] = np.sign(z).where(z.abs() > 2, 0.0)
    hi = logc.shift(1).rolling(48, min_periods=40).max()
    lo = logc.shift(1).rolling(48, min_periods=40).min()
    sig["dc_bo48"] = pd.DataFrame(
        np.where(logc > hi, 1.0, np.where(logc < lo, -1.0, 0.0)),
        index=logc.index,
        columns=logc.columns,
    ).where(hi.notna())
    # 同じ週の同じ時刻の、過去26週の平均の向き(168時間の倍数だけ過去。結果が確定した過去だけ)
    acc = sum(fwd.shift(168 * j) for j in range(1, 27)) / 26
    sig["tod"] = np.sign(acc)
    del r1
    return sig


# {
#   "責務": {"regime_masks": "判断時点までの情報で決まる局面17個の真偽の表を作る(固定の区切り)"},
#   "引数": {"logc": "対数終値の表"},
#   "戻り値": {"masks": "局面名→真偽の表(行=足、列=銘柄)"}
# }
def regime_masks(logc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r1 = logc.diff()
    rv24 = r1.rolling(24, min_periods=20).std()
    rv720 = r1.rolling(720, min_periods=500).std()
    vr = rv24 / rv720
    trend = (logc - logc.shift(72)).abs() / (rv24 * math.sqrt(72))
    masks: dict[str, pd.DataFrame] = {"all": logc.notna()}
    masks["vol_low"] = vr < 0.8
    masks["vol_mid"] = (vr >= 0.8) & (vr <= 1.25)
    masks["vol_high"] = vr > 1.25
    masks["trend_weak"] = trend < 0.7
    masks["trend_mid"] = (trend >= 0.7) & (trend <= 1.5)
    masks["trend_strong"] = trend > 1.5
    jst_hour = ((logc.index + pd.Timedelta(hours=1) + pd.Timedelta(hours=9)).hour).to_numpy()
    jst_dow = ((logc.index + pd.Timedelta(hours=1) + pd.Timedelta(hours=9)).dayofweek).to_numpy()
    shape = logc.shape
    for name, lo_h, hi_h in (
        ("jst00_06", 0, 6),
        ("jst06_12", 6, 12),
        ("jst12_18", 12, 18),
        ("jst18_24", 18, 24),
    ):
        col = (jst_hour >= lo_h) & (jst_hour < hi_h)
        masks[name] = pd.DataFrame(
            np.repeat(col[:, None], shape[1], axis=1), index=logc.index, columns=logc.columns
        )
    for d, name in enumerate(("mon", "tue", "wed", "thu", "fri", "sat", "sun")):
        col = jst_dow == d
        masks[f"dow_{name}"] = pd.DataFrame(
            np.repeat(col[:, None], shape[1], axis=1), index=logc.index, columns=logc.columns
        )
    return masks


# {
#   "責務": {"layer_stats": "ある手法・局面・期間の損益の表(NaN=建てない)から、4層の指標を出す"},
#   "引数": {"gross": "費用前の損益bpの表", "net": "費用後の損益bpの表", "h": "保有時間", "index": "足の始まりの時刻"},
#   "戻り値": {"stats": "層ごとの指標の辞書。取引が少なければNone"}
# }
def layer_stats(gross: np.ndarray, net: np.ndarray, h: int, index: pd.DatetimeIndex) -> dict | None:
    act = ~np.isnan(net)
    n = int(act.sum())
    if n < 150:
        return None
    g, x = gross[act], net[act]
    # 層1: 予想の力(向きが当たった割合と費用前の平均)
    hit = float((g > 0).mean())
    # 層2: 取引ごとの勝ち
    win = float((x > 0).mean())
    wins, losses = x[x > 0], x[x < 0]
    payoff = float(wins.mean() / -losses.mean()) if len(wins) and len(losses) else float("nan")
    pf = float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() != 0 else float("nan")
    # 判断時刻ごとの銘柄平均で、自己相関に頑健なt値
    by_t = np.nanmean(np.where(act, net, np.nan), axis=1)
    by_t = by_t[~np.isnan(by_t)]
    ht = hac_tstat(by_t, lags=h)
    # 層3・4: 日ごと(日本時間7:00区切り)と、単位建玉あたりの稼ぎ。各判断は建玉1/hで使う(重なる保有を足して建玉が1を超えない)
    ts = (
        index.as_unit("ns").asi8 // 1_000_000 + 3_600_000 + 9 * 3_600_000 - 7 * 3_600_000
    ) // 86_400_000
    day = pd.Series(np.nansum(np.where(act, net, 0.0), axis=1) / h, index=ts)
    has = pd.Series(act.any(axis=1), index=ts)
    d = day.groupby(level=0).sum()[has.groupby(level=0).any()]
    day_win = float((d > 0).mean())
    cum = d.cumsum()
    dd = float((cum.cummax() - cum).max())
    sharpe = float(d.mean() / d.std() * math.sqrt(365)) if d.std() > 0 else float("nan")
    return {
        "n": n,
        "L1_hit": round(hit, 4),
        "L1_gross_bp": round(float(g.mean()), 3),
        "L2_trade_win": round(win, 4),
        "L2_net_bp": round(float(x.mean()), 3),
        "L2_payoff": round(payoff, 3),
        "L2_pf": round(pf, 3),
        "t_hac": round(ht["t"], 2),
        "p": ht["p"],
        "L3_day_win": round(day_win, 4),
        "L3_days": int(len(d)),
        "L4_total_bp": round(float(d.sum()), 1),
        "L4_per_year_bp": round(float(d.sum() / max(len(d), 1) * 365), 1),
        "L4_maxdd_bp": round(dd, 1),
        "L4_sharpe": round(sharpe, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    ap.add_argument("--crypto-cost", type=float, default=4.0)
    args = ap.parse_args()
    t0 = time.time()
    close, spread = load_group(args.group)
    close = close[close.index < HOLDOUT]
    spread = spread.loc[close.index]
    logc = np.log(close)
    masks = regime_masks(logc)
    periods = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in PERIODS[args.group].items()}
    cells = []
    for h in HORIZONS:
        fwd_log = logc.shift(-h) - logc
        fwd = fwd_log * 1e4
        if args.group == "fx":
            cost = (spread + spread.shift(-h)) / 2
        else:
            cost = pd.DataFrame(args.crypto_cost, index=logc.index, columns=logc.columns)
        sigs = make_signals(logc, fwd_log, h)
        for mname, s in sigs.items():
            s = s.fillna(0.0)
            gross_all = (s * fwd).where((s != 0) & fwd.notna())
            net_all = gross_all - cost.where(gross_all.notna())
            for rname, rm in masks.items():
                rg = gross_all.where(rm)
                rn = net_all.where(rm)
                row = {"method": mname, "h": h, "regime": rname}
                for pname, (a, b) in periods.items():
                    sel = (logc.index >= a) & (logc.index < b)
                    st = layer_stats(rg.to_numpy()[sel], rn.to_numpy()[sel], h, logc.index[sel])
                    row[pname] = st
                cells.append(row)
        print(f"h={h} 完了 {time.time() - t0:.0f}秒", flush=True)
    # 発見期間のp値でBH(試したセル全部)
    pv = np.array([c["disc"]["p"] if c["disc"] else 1.0 for c in cells])
    bh = benjamini_hochberg(pv, q=0.05)
    for c, rej, adj in zip(cells, bh["reject"], bh["adj_p"], strict=True):
        c["disc_bh_reject"] = bool(rej)
        c["disc_bh_adj_p"] = float(adj)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"layers_regime_{args.group}.json").write_text(
        json.dumps(
            {
                "group": args.group,
                "crypto_cost_bp": args.crypto_cost,
                "n_cells": len(cells),
                "cells": cells,
            },
            ensure_ascii=False,
            default=float,
        ),
        encoding="utf-8",
    )
    print(f"セル数 {len(cells)}、秒 {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
