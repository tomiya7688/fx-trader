# ruff: noqa: E501
# {
#   "責務": {"survey_perp": "調査で見つけた暗号資産の短期の手法を、Binance先物の公開アーカイブ(資金調達率、プレミアム、建玉、買い手主導の出来高、売買比率)とGMOの約定価格で試す"},
#   "補足": [
#     "各手法は(合図の時刻、合図、保有の足数)を返す。合図の足の終わり+1分遅れてGMOの終値で入る(fwd_gross_bpの遅れ)",
#     "出典と主張は docs/features/survey-log.md の番号を各関数に書く",
#     "方向は事前に決めた1つを主とし、逆向きは別の試行として数える",
#     "評価用です。運用には使いません"
#   ]
# }
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN = 60_000


# {
#   "責務": {"Signal": "手法の合図"},
#   "フィールド": {"ts": "合図の足の始まり(ミリ秒)", "score": "向きと強さ", "hold": "保有(足数)", "note": "説明"}
# }
@dataclass(frozen=True)
class Signal:
    ts: np.ndarray
    score: np.ndarray
    hold: int
    note: str


# {
#   "責務": {"to_grid": "表を欠けのない1分の格子にそろえる(欠けはnan)"},
#   "引数": {"p": "DataFrame(index=足の始まり)"},
#   "戻り値": {"g": "格子のDataFrame"}
# }
def to_grid(p: pd.DataFrame) -> pd.DataFrame:
    idx = np.arange(p.index[0], p.index[-1] + 1, MIN)
    return p.reindex(idx)


# {
#   "責務": {"_z": "系列の、過去window本(自分を含む)の平均と標準偏差によるzスコア"},
#   "引数": {"s": "系列", "window": "本数"},
#   "戻り値": {"z": "Series"}
# }
def _z(s: pd.Series, window: int) -> pd.Series:
    r = s.rolling(window, min_periods=window // 2)
    return (s - r.mean()) / r.std().replace(0, np.nan)


# {
#   "責務": {"funding_contrarian": "[S01]資金調達率が過去30回の平均より極端に高い(低い)時、次の8時間を逆向き(売り・買い)に建てる"},
#   "引数": {"g": "格子の表", "z_thr": "しきい値", "hold": "保有の足数", "sign": "+1で逆張り(主)、-1で順張り"},
#   "戻り値": {"signal": "Signal"}
# }
def funding_contrarian(g: pd.DataFrame, z_thr=2.0, hold=480, sign=1) -> Signal:
    f = g["funding"]
    # 精算の時刻(値が変わった足)だけを取り、直近30回で標準化する
    change = f.ne(f.shift()) & f.notna()
    fs = f[change]
    z = (fs - fs.rolling(30, min_periods=15).mean()) / fs.rolling(30, min_periods=15).std().replace(
        0, np.nan
    )
    z = z[np.abs(z) > z_thr]
    return Signal(z.index.to_numpy(), -sign * z.to_numpy(), hold, f"資金調達率z>{z_thr}の逆張り")


# {
#   "責務": {"premium_lead": "[S02]先物のプレミアム(先物と指数の差)が過去1日より極端に動いた向きへ、現物が追うとみて建てる"},
#   "引数": {"g": "格子の表", "z_thr": "しきい値", "hold": "保有", "sign": "+1で順張り(主)"},
#   "戻り値": {"signal": "Signal"}
# }
def premium_lead(g: pd.DataFrame, z_thr=3.0, hold=15, sign=1) -> Signal:
    d = g["prem"].diff(3)
    z = _z(d, 1440)
    z = z[np.abs(z) > z_thr]
    return Signal(
        z.index.to_numpy(), sign * z.to_numpy(), hold, f"プレミアムの3分変化z>{z_thr}の順張り"
    )


# {
#   "責務": {"oi_flush": "[S03]建玉が急に減り同時に価格が下がった(清算の代用)後の反発を買う。逆の急増+上昇は売る"},
#   "引数": {"g": "格子の表", "z_thr": "建玉変化のしきい値", "hold": "保有"},
#   "戻り値": {"signal": "Signal"}
# }
def oi_flush(g: pd.DataFrame, z_thr=2.5, hold=60) -> Signal:
    oi = g["oi_value"] if "oi_value" in g else g["oi"]
    d_oi = oi.pct_change(15)
    ret = g["close"].pct_change(15)
    zo = _z(d_oi, 1440 * 3)
    zr = _z(ret, 1440 * 3)
    flush = (zo < -z_thr) & (zr < -1.0)
    squeeze = (zo > z_thr) & (zr > 1.0)
    score = pd.Series(0.0, index=g.index)
    score[flush] = -zo[flush] * -zr[flush]
    score[squeeze] = -(zo[squeeze] * zr[squeeze])
    score = score[score != 0]
    return Signal(score.index.to_numpy(), score.to_numpy(), hold, "建玉の急減+下落の反発")


# {
#   "責務": {"taker_flow": "[S04]先物の買い手主導の出来高の偏り(5分)が過去1日より極端な向きに、現物がさらに動く(順張)か戻る(逆張り)かを試す"},
#   "引数": {"g": "格子の表", "z_thr": "しきい値", "hold": "保有", "sign": "+1で順張り"},
#   "戻り値": {"signal": "Signal"}
# }
def taker_flow(g: pd.DataFrame, z_thr=3.0, hold=5, sign=1) -> Signal:
    tb = g["taker_buy"].rolling(5, min_periods=5).sum()
    vol = g["volume"].rolling(5, min_periods=5).sum().replace(0, np.nan)
    imb = (2 * tb - vol) / vol
    z = _z(imb, 1440)
    z = z[np.abs(z) > z_thr]
    return Signal(
        z.index.to_numpy(), sign * z.to_numpy(), hold, f"買い手主導の偏りz>{z_thr}、sign={sign}"
    )


# {
#   "責務": {"ls_contrarian": "[S05]口座の買い/売りの比率(全体)が過去3日で極端に偏った時の逆張り(4時間)"},
#   "引数": {"g": "格子の表", "z_thr": "しきい値", "hold": "保有"},
#   "戻り値": {"signal": "Signal"}
# }
def ls_contrarian(g: pd.DataFrame, z_thr=2.5, hold=240) -> Signal:
    z = _z(np.log(g["acc_ls"].replace(0, np.nan)), 1440 * 3)
    z = z[np.abs(z) > z_thr]
    # 連続する足は最初の1本だけ(同じ偏りで何度も建てない)
    first = z.index.to_series().diff().fillna(1e12) > 60 * MIN
    z = z[first.to_numpy()]
    return Signal(z.index.to_numpy(), -z.to_numpy(), hold, "買い/売り口座比のz逆張り")


# {
#   "責務": {"residual_move": "[S06]G-Researchの標的(市場に対する残差)の考え方。アルトの15分の動きからBTC連動分を引いた残差が極端な時の逆張り(15分)"},
#   "引数": {"g": "対象の格子(close列)", "btc": "BTCの格子(close列)", "z_thr": "しきい値", "hold": "保有", "sign": "+1で逆張り"},
#   "戻り値": {"signal": "Signal"}
# }
def residual_move(g: pd.DataFrame, btc: pd.DataFrame, z_thr=3.0, hold=15, sign=1) -> Signal:
    r = np.log(g["close"]).diff(15)
    b = np.log(btc["close"].reindex(g.index)).diff(15)
    cov = (r * b).rolling(1440 * 7, min_periods=1440).mean() - r.rolling(
        1440 * 7, min_periods=1440
    ).mean() * b.rolling(1440 * 7, min_periods=1440).mean()
    beta = cov / b.rolling(1440 * 7, min_periods=1440).var().replace(0, np.nan)
    res = r - beta.shift(1) * b
    z = _z(res, 1440 * 3)
    z = z[np.abs(z) > z_thr]
    return Signal(
        z.index.to_numpy(), -sign * z.to_numpy(), hold, f"BTC残差z>{z_thr}の逆張り sign={sign}"
    )


# {
#   "責務": {"time_of_day": "[S07]時間帯の偏り(例: UTC22〜23時が強い)。過去365日の同じ時刻の60分の平均のt値が2を超える時だけ、その向きに建てる(逐次、未来を使わない)"},
#   "引数": {"close": "終値(index=足の始まり)", "hold": "保有の足数", "t_thr": "しきい値"},
#   "戻り値": {"signal": "Signal"}
# }
def time_of_day(close: pd.Series, hold=60, t_thr=2.0) -> Signal:
    c = close.reindex(np.arange(close.index[0], close.index[-1] + 1, MIN))
    fwd = (c.shift(-hold) / c - 1.0) * 1e4
    ts = c.index.to_numpy()
    hour = (ts // (60 * MIN)) % 24
    minute = (ts // MIN) % 60
    sel = minute == 0
    df = pd.DataFrame({"ts": ts[sel], "h": hour[sel], "f": fwd.to_numpy()[sel]}).dropna()
    df["day"] = df["ts"] // 86_400_000
    out_ts, out_sc = [], []
    for _h, d in df.groupby("h"):
        v = d["f"].to_numpy()
        days = d["day"].to_numpy()
        ts_h = d["ts"].to_numpy()
        j0 = 0
        for i in range(len(v)):
            # 過去365日(保有分の重なりを避け、前日までの完了分)
            while days[j0] < days[i] - 365:
                j0 += 1
            k = i - 1
            if k - j0 < 90:
                continue
            w = v[j0 : k + 1]
            t = w.mean() / (w.std(ddof=1) / np.sqrt(len(w))) if w.std() > 0 else 0
            if abs(t) > t_thr:
                out_ts.append(ts_h[i] - MIN)  # 合図の足は直前の足。入りは次の足の終値
                out_sc.append(np.sign(t) * abs(t))
    order = np.argsort(out_ts)
    return Signal(np.array(out_ts)[order], np.array(out_sc)[order], hold, f"時間帯の逐次t>{t_thr}")
