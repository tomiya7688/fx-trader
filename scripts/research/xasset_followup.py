# {
#   "責務": {"xasset_followup": "関係の地図で発見期間に出た『円クロス(AUD/JPY・GBP/JPY)→暗号資産』の先行を、年別・局面別・建てる価格(終値/次の足の始値)別に測り直し、見かけ(古い約定価格)か、局面で出入りする関係かを切り分ける"},
#   "補足": [
#     "特徴=円クロスの過去1時間の対数収益(直近168時間の荒さで割る)、目的=暗号資産の次の1時間の収益(同様に割る)。年ごとのIC、局面ごとのIC、建てる価格を『この足の終値』と『次の足の始値』にしたICを比べる",
#     "次の足の始値でもICが残るなら、古い約定価格の見かけだけではない。消えるなら見かけ",
#     "局面=過去30日のFX(AUDJPY)と暗号資産(その銘柄)の1時間収益の相関の三分位(その時点までで計算)",
#     "2026-08-29以降は使わない"
#   ]
# }
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import hac_tstat

CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
HOLDOUT = pd.Timestamp("2026-08-29")


def series(path: Path, col: str) -> pd.Series:
    d = np.load(path)
    return pd.Series(d[col], index=pd.to_datetime(d["t"], unit="ms"))


def main() -> None:
    fxb, fxa = (
        series(CACHE / "fxcm_AUD_JPY_bid_1h.npz", "c"),
        series(CACHE / "fxcm_AUD_JPY_ask_1h.npz", "c"),
    )
    idx = fxb.index.intersection(fxa.index)
    fx = (fxb[idx] + fxa[idx]) / 2
    full = pd.date_range(pd.Timestamp("2021-04-01"), HOLDOUT - pd.Timedelta(hours=1), freq="h")
    fx = np.log(fx.reindex(full))
    r_fx = fx.diff()
    z_fx = (fx - fx.shift(1)) / r_fx.rolling(168, min_periods=72).std()
    for sym in ("BTC_JPY", "ETH_JPY", "LTC_JPY", "XRP_JPY"):
        c = np.log(series(CACHE / f"gmo_crypto_{sym}_trade_1h.npz", "c").reindex(full))
        o = np.log(series(CACHE / f"gmo_crypto_{sym}_trade_1h.npz", "o").reindex(full))
        r_c = c.diff()
        vol = r_c.rolling(168, min_periods=72).std()
        y_close = (c.shift(-1) - c) / vol  # この足の終値で建てる
        y_open = (c.shift(-1) - o.shift(-1)) / vol  # 次の足の始値で建てる(同じ足の中の動きだけ)
        corr = r_fx.rolling(720, min_periods=400).corr(r_c)
        q = corr.quantile([1 / 3, 2 / 3]).to_numpy()
        reg = pd.Series(
            np.where(corr <= q[0], "corr_low", np.where(corr <= q[1], "corr_mid", "corr_high")),
            index=full,
        ).where(corr.notna())
        print(f"== AUD_JPY(1h)→{sym}(次の1h)")
        prod_c = (z_fx * y_close).clip(-25, 25)
        prod_o = (z_fx * y_open).clip(-25, 25)
        for yr in range(2021, 2027):
            sel = prod_c.index.year == yr
            a, b = prod_c[sel].dropna(), prod_o[sel].dropna()
            if len(a) < 300:
                continue
            ta, tb = hac_tstat(a.to_numpy(), lags=4), hac_tstat(b.to_numpy(), lags=4)
            print(
                f"  {yr}: 終値で建てる ic{ta['mean']:+.4f} t{ta['t']:+.1f} n{len(a)} | 次の始値で建てる ic{tb['mean']:+.4f} t{tb['t']:+.1f}"
            )
        for name in ("corr_low", "corr_mid", "corr_high"):
            sel = (reg == name).to_numpy()
            a, b = prod_c[sel].dropna(), prod_o[sel].dropna()
            if len(a) < 300:
                continue
            ta, tb = hac_tstat(a.to_numpy(), lags=4), hac_tstat(b.to_numpy(), lags=4)
            print(
                f"  局面 {name}: 終値 ic{ta['mean']:+.4f} t{ta['t']:+.1f} n{len(a)} | 次の始値 ic{tb['mean']:+.4f} t{tb['t']:+.1f}"
            )
        # 大きな動きの後だけ(|z|>2)の平均(bp)
        big = z_fx.abs() > 2
        vol_bp = (vol * 1e4).where(big)
        edge = (np.sign(z_fx) * (c.shift(-1) - c) * 1e4).where(big).dropna()
        edge_o = (np.sign(z_fx) * (c.shift(-1) - o.shift(-1)) * 1e4).where(big).dropna()
        print(
            f"  円クロスが1時間で|z|>2動いた後の次の1時間: 終値で建てる 平均{edge.mean():+.2f}bp n{len(edge)} 的中{(edge > 0).mean():.3f} | 次の始値 平均{edge_o.mean():+.2f}bp 的中{(edge_o > 0).mean():.3f} | 暗号の1時間の荒さ(中央){np.nanmedian(vol_bp):.0f}bp"
        )


if __name__ == "__main__":
    main()
