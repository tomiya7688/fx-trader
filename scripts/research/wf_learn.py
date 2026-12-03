# {
#   "責務": {"wf_learn": "実運用と同じ形の学習の測定。手法の信号(約100個)と局面を特徴にして、翌日の始値→終値の動きを予想する。その時点までの全データで、一定の頻度(5日・20日・60日ごと、または1回だけ)で学び直し、費用を引いた損益を比べる(頻度ごとが、複数の仮想口座に当たる)"},
#   "補足": [
#     "行=日×銘柄。特徴は日dの終値までの信号と局面、目的は日d+1の始値→終値のbp(±5σで切る)。日tの予想には、目的が確定した日(d<=t-1)の行だけを使う",
#     "建て方: 予想が往復費用を超える時だけ、予想の向きに建てる(費用を考えた門)。損益は費用後のbp。拡大していく窓で、古いデータも捨てない",
#     "使い方: python scripts/research/wf_learn.py --group fx|crypto"
#   ]
# }
import argparse
import json

import numpy as np
import pandas as pd
from catalog_regime import regimes
from catalog_run import OUT, load_daily, signals
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from fx_trader.analysis.inference_overfit import hac_tstat

MIN_DAYS = 250


def build(group: str):
    o, h, lo, c, cost = load_daily(group)
    sig = signals(o, h, lo, c)
    rg = regimes(c)
    names = list(sig)
    feats = [sig[k].fillna(0.0).to_numpy() for k in names]
    for k in ("vol_lo", "vol_hi", "trend_hi", "mkt_hi"):
        feats.append(rg[k].astype(float).to_numpy())
    F = np.stack(feats, axis=2)  # 日×銘柄×特徴
    y = np.log(c.shift(-1) / o.shift(-1)) * 1e4  # 日dの判断→翌日の始値→終値
    sd = y.expanding(min_periods=60).std().shift(1)
    return c.index, F, y.to_numpy(), sd.to_numpy(), np.array([cost[s] for s in c.columns])


def fit(kind: str):
    if kind == "ridge":
        return Ridge(alpha=1000.0)
    return HistGradientBoostingRegressor(
        max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=100, random_state=0
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    ap.add_argument("--mult", type=float, default=1.0)
    a = ap.parse_args()
    idx, F, y, sd, cost = build(a.group)
    T, N, K = F.shape
    out = {}
    for kind, freqs in (("ridge", (5, 20, 60, 0)), ("hgb", (20, 60, 0))):
        for freq in freqs:
            model, last_fit = None, -(10**9)
            net_days = np.full(T, np.nan)
            ntr = 0
            for t in range(MIN_DAYS, T - 1):
                if model is None or (freq and t - last_fit >= freq):
                    rows = np.arange(0, t)  # 目的が確定した日(d<=t-1)
                    Xtr = F[rows].reshape(-1, K)
                    ytr = np.clip(
                        y[rows],
                        -5 * np.nan_to_num(sd[rows], nan=1e9),
                        5 * np.nan_to_num(sd[rows], nan=1e9),
                    ).reshape(-1)
                    ok = ~np.isnan(ytr)
                    if ok.sum() < 500:
                        continue
                    model = fit(kind).fit(Xtr[ok], ytr[ok])
                    last_fit = t
                if model is None:
                    continue
                p = model.predict(F[t])
                take = np.abs(p) > cost * a.mult  # 費用のmult倍を超える予想だけ
                if take.any() and not np.isnan(y[t][take]).all():
                    r = np.sign(p[take]) * y[t][take] - cost[take]
                    net_days[t] = np.nanmean(r)
                    ntr += int(np.sum(~np.isnan(r)))
            s = pd.Series(net_days, index=idx).dropna()
            if len(s) < 30:
                out[f"{kind}_{freq}"] = None
                continue
            ht = hac_tstat(s.to_numpy(), lags=5)
            yr = {str(k): round(float(v), 1) for k, v in s.groupby(s.index.year).mean().items()}
            out[f"{kind}_{freq}"] = {
                "days": int(len(s)),
                "trades": ntr,
                "mean_net_bp_day": round(float(s.mean()), 2),
                "t": round(ht["t"], 2),
                "day_win": round(float((s > 0).mean()), 4),
                "by_year": yr,
            }
            print(
                a.group,
                kind,
                "再学習",
                freq or "1回だけ",
                json.dumps(out[f"{kind}_{freq}"], ensure_ascii=False),
                flush=True,
            )
    (OUT / f"wf_learn_{a.group}_m{a.mult:g}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
