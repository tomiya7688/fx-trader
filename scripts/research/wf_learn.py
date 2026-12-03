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
EXT_SERIES = (
    "VIXCLS",
    "DGS2",
    "DGS10",
    "T10Y2Y",
    "BAMLH0A0HYM2",
    "DTWEXBGS",
    "DCOILWTICO",
    "SP500",
    "NFCI",
)


# {
#   "責務": {"ext_features": "外部要因(金利・VIX・信用・ドル指数・原油・株)の水準と5・20日の変化と、全銘柄の5・20日の動きを、日×特徴の表にする。外部は公表が1日遅れとして1日ずらす"},
#   "引数": {"c": "日×銘柄の終値", "idx": "日付の添字"},
#   "戻り値": {"E": "日×外部特徴の配列(全銘柄に共通)"}
# }
def ext_features(c: pd.DataFrame, idx) -> np.ndarray:
    import sqlite3
    from pathlib import Path

    con = sqlite3.connect(
        f"file:{(Path(__file__).resolve().parents[2] / 'data' / 'external.sqlite3').as_posix()}?mode=ro",
        uri=True,
    )
    cols = []
    for sid in EXT_SERIES:
        rows = con.execute(
            "select date, value from series where source='fred' and series_id=? order by date",
            (sid,),
        ).fetchall()
        v = pd.Series({pd.Timestamp(d): x for d, x in rows}, dtype=float).dropna()
        v = v.reindex(idx.union(v.index)).ffill().reindex(idx).shift(1)
        sd = v.diff().rolling(250, min_periods=60).std()
        cols += [
            (v - v.rolling(250, min_periods=60).mean()) / v.rolling(250, min_periods=60).std(),
            v.diff(5) / (sd * np.sqrt(5)),
            v.diff(20) / (sd * np.sqrt(20)),
        ]
    lc = np.log(c)
    for n in (5, 20):
        r = lc.diff(n)
        sdv = lc.diff().rolling(250, min_periods=60).std() * np.sqrt(n)
        cols += [r[k] / sdv[k] for k in c.columns]
    return np.stack([x.to_numpy() for x in cols], axis=1)


def build(group: str, max_hour: int | None = None):
    o, h, lo, c, cost = load_daily(group, max_hour)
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


# {
#   "責務": {"Ensemble": "リッジ回帰・勾配ブースティング・ランダム木・向きの分類(確率を値幅に直す)の4つの予想を平均する合成の学習器"},
#   "フィールド": {"members": "回帰の学習器のリスト", "clf": "向きの分類器", "scale": "分類の確率を値幅へ直す大きさ(学習の|y|の平均)"}
# }
class Ensemble:
    def fit(self, X, y):
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier

        self.members = [
            Ridge(alpha=1000.0).fit(X, y),
            HistGradientBoostingRegressor(
                max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=100, random_state=0
            ).fit(X, y),
            ExtraTreesRegressor(
                n_estimators=60, max_depth=8, min_samples_leaf=200, n_jobs=2, random_state=0
            ).fit(X, y),
        ]
        self.clf = HistGradientBoostingClassifier(
            max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=100, random_state=0
        ).fit(X, y > 0)
        self.scale = float(np.abs(y).mean())
        return self

    def predict(self, X):
        ps = [m.predict(X) for m in self.members]
        ps.append((2 * self.clf.predict_proba(X)[:, 1] - 1) * self.scale)
        return np.mean(ps, axis=0)


def fit(kind: str):
    if kind == "ens":
        return Ensemble()
    if kind == "ridge":
        return Ridge(alpha=1000.0)
    return HistGradientBoostingRegressor(
        max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=100, random_state=0
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    ap.add_argument("--mult", type=float, default=1.0)
    ap.add_argument("--ext", action="store_true")
    ap.add_argument("--only-hgb", action="store_true")
    ap.add_argument("--ens", action="store_true")
    ap.add_argument(
        "--max-hour", type=int, default=None, help="日足をUTCのこの時刻の足までで作る(例: 19)"
    )
    ap.add_argument(
        "--cost-real",
        action="store_true",
        help="FX: 建ては0時・決済は23時(UTC)のGMO実測スプレッドで、往復の費用を置き換える",
    )
    a = ap.parse_args()
    idx, F, y, sd, cost = build(a.group, a.max_hour)
    if a.cost_real and a.group == "fx":
        # GMO FX 1分足の気配(2026-06〜08)の時間帯別中央値: (0時 + 23時) / 2
        real = {"USD_JPY": 0.62, "EUR_JPY": 0.87, "GBP_JPY": 1.32, "AUD_JPY": 1.73, "EUR_USD": 0.95}
        if a.max_hour is not None and a.max_hour <= 19:
            # ロールオーバー前に決済するので、時間帯によらない平常のスプレッド(往復で1回分)
            real = {
                "USD_JPY": 0.31,
                "EUR_JPY": 0.27,
                "GBP_JPY": 0.42,
                "AUD_JPY": 0.62,
                "EUR_USD": 0.44,
            }
        o_, h_, l_, c_, _ = load_daily("fx")
        cost = np.array([real[s] for s in c_.columns])
    if a.ext:
        o_, h_, l_, c_, _ = load_daily(a.group)
        E = np.nan_to_num(ext_features(c_, idx), nan=0.0)
        F = np.concatenate([F, np.repeat(E[:, None, :], F.shape[1], axis=1)], axis=2)
    T, N, K = F.shape
    out = {}
    for kind, freqs in (
        (("ens", (20, 60)),)
        if a.ens
        else ((("ridge", (20,)),) if not a.only_hgb else ()) + (("hgb", (20, 60, 0)),)
    ):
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
    (
        OUT
        / f"wf_learn_{a.group}_m{a.mult:g}{'_ext' if a.ext else ''}{'_ens' if a.ens else ''}{'_realcost' if a.cost_real else ''}{f'_h{a.max_hour}' if a.max_hour is not None else ''}.json"
    ).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
