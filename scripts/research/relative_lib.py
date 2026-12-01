# ruff: noqa: E501
# {
#   "責務": {"relative_lib": "通貨・資産の相対値の実測用の読み込みと特徴表の作成(為替28ペアと暗号資産14銘柄)。src/fx_trader/relative の部品を使う"},
#   "補足": ["入力はscratchpadのnpz(relative_fetch.pyの出力)とdata/の保存先(読み取り専用)", "決定は毎時の正時。特徴は決定時刻以前の価格だけ、ラベルは後の価格"]
# }
import sqlite3
from pathlib import Path

import numpy as np

from fx_trader.relative import cross_section, strength, triangle, weights
from fx_trader.relative.strength import CURRENCIES

PAIRS = (
    "EURUSD GBPUSD AUDUSD NZDUSD USDCAD USDCHF USDJPY EURGBP EURAUD EURNZD EURCAD EURCHF EURJPY "
    "GBPAUD GBPNZD GBPCAD GBPCHF GBPJPY AUDNZD AUDCAD AUDCHF AUDJPY NZDCAD NZDCHF NZDJPY CADCHF CADJPY CHFJPY"
).split()
JPY_PAIRS = ["USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "NZDJPY", "CADJPY"]
# 1取引(入りと出)の費用の仮定(bp)。円クロスはFXCMの1分足の売買差の平均(0.4〜1.5bp)に、約定の滑りを足した値。その他は手持ちが無いので仮置き
COST_BP = {
    "USDJPY": 0.8, "EURJPY": 1.0, "GBPJPY": 1.5, "AUDJPY": 1.5, "NZDJPY": 2.0, "CADJPY": 1.7, "CHFJPY": 2.0,
    "EURUSD": 0.8, "GBPUSD": 1.2, "AUDUSD": 1.2, "NZDUSD": 1.8, "USDCAD": 1.5, "USDCHF": 1.5,
}  # fmt: skip
CRYPTO = [
    "BTC",
    "ETH",
    "XRP",
    "SOL",
    "BNB",
    "ADA",
    "DOGE",
    "AVAX",
    "LINK",
    "DOT",
    "LTC",
    "TRX",
    "BCH",
    "ATOM",
]
GMO_CRYPTO = ["BTC", "ETH", "XRP", "SOL", "DOGE", "LTC"]
T0_FX = 1325376000000  # 2012-01-01 UTC
T0_CR = 1654041600000  # 2022-06-01 UTC
BAR = 300_000
WINDOWS = (1, 3, 12, 48, 288)  # 5分, 15分, 1時間, 4時間, 1日(5分足の本数)
WIN_NAMES = ("5m", "15m", "1h", "4h", "1d")


# {
#   "責務": {"cost_of": "ペアの1取引の費用(bp)。表に無ければ円を含まない交差通貨の仮置き2.5、円を含めば2.0"},
#   "引数": {"pair": "ペア名"}, "戻り値": {"bp": "費用"}
# }
def cost_of(pair: str) -> float:
    return COST_BP.get(pair, 2.0 if "JPY" in pair else 2.5)


# {
#   "責務": {"to_grid": "1分足の終値を、5分格子の最後の値にする(UTC。格子kの値はk番目の5分の終わり時点の終値)"},
#   "引数": {"ts": "UTCミリ秒", "close": "終値", "t0": "格子の開始", "n": "格子の長さ"},
#   "戻り値": {"g": "(n,)float32。足の無い所はnan"}
# }
def to_grid(ts, close, t0: int, n: int) -> np.ndarray:
    k = (np.asarray(ts, dtype=np.int64) - t0) // BAR
    ok = (k >= 0) & (k < n)
    k, c = k[ok], np.asarray(close)[ok]
    g = np.full(n, np.nan, dtype=np.float32)
    last = np.r_[k[1:] != k[:-1], True]  # 同じ区画の最後(入力は時刻昇順)
    g[k[last]] = c[last]
    return g


# {
#   "責務": {"ffill": "nanを直前の値で埋める(最大limit本まで。市場の閉じている長い間は埋めない)"},
#   "引数": {"x": "(T,P)", "limit": "最大本数"}, "戻り値": {"y": "同じ形"}
# }
def ffill(x, limit: int) -> np.ndarray:
    import pandas as pd

    return pd.DataFrame(x).ffill(limit=limit).to_numpy(dtype=np.float32)


# {
#   "責務": {"load_fx": "relative_fetch.pyが取ったHistDataのnpzから、28ペアの5分格子の対数価格を作る"},
#   "引数": {"d": "npzのあるフォルダ"},
#   "戻り値": {"t0": "格子の開始", "logp": "(T,28)float32", "n": "T"}
# }
def load_fx(d: Path):
    now = np.datetime64("2026-12-01", "ms").astype(np.int64)
    n = int((now - T0_FX) // BAR)
    cols = []
    for p in PAIRS:
        z = np.load(d / f"hd_{p}.npz")
        cols.append(to_grid(z["ts"], z["close"], T0_FX, n))
    x = ffill(np.stack(cols, axis=1), 24)
    return T0_FX, np.log(x).astype(np.float32), n


# {
#   "責務": {"load_crypto": "暗号資産14銘柄の5分格子の対数価格を作る(BTC・ETH・XRP・SOLはdata/binance.sqlite3、他はnpz)"},
#   "引数": {"d": "npzのフォルダ", "db": "binance.sqlite3のパス"},
#   "戻り値": {"logp": "(T,14)float32", "qv": "(T,14)5分の売買代金(float32。無ければ0)"}
# }
def load_crypto(d: Path, db: Path):
    now = np.datetime64("2026-12-01", "ms").astype(np.int64)
    n = int((now - T0_CR) // BAR)
    cols = []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    for c in CRYPTO:
        if c in ("BTC", "ETH", "XRP", "SOL"):
            a = np.array(
                con.execute(
                    "select ts_ms, close from spot_klines_1m where symbol=? and ts_ms>=? order by ts_ms",
                    (c + "USDT", T0_CR),
                ).fetchall(),
                dtype=np.float64,
            )
            ts, cl = a[:, 0].astype(np.int64) + 60_000, a[:, 1]  # 足の開始→終わりの時刻
        else:
            z = np.load(d / f"bn_{c}.npz")
            ts, cl = z["ts"] + 60_000, z["close"]
        cols.append(to_grid(ts - 1, cl, T0_CR, n))  # 終わりの1ms前=その足の区画
    x = ffill(np.stack(cols, axis=1), 12)
    return np.log(x).astype(np.float32), n


# {
#   "責務": {"hour_rows": "毎時の正時に決定する行(5分格子の番号k。区画kの終わりが正時)の配列を返す"},
#   "引数": {"t0": "格子の開始", "n": "格子の長さ"}, "戻り値": {"rows": "k"}
# }
def hour_rows(t0: int, n: int) -> np.ndarray:
    k = np.arange(n)
    ends = t0 + (k + 1) * BAR
    return k[(ends % 3_600_000) == 0]


# {
#   "責務": {"time_feats": "UTCの時刻・曜日の周期の特徴(sin/cos)"},
#   "引数": {"ts_ms": "決定時刻"}, "戻り値": {"x": "(N,4)"}
# }
def time_feats(ts_ms) -> np.ndarray:
    h = (np.asarray(ts_ms) // 3_600_000) % 24
    dow = ((np.asarray(ts_ms) // 86_400_000) + 4) % 7
    return np.stack(
        [
            np.sin(2 * np.pi * h / 24),
            np.cos(2 * np.pi * h / 24),
            np.sin(2 * np.pi * dow / 7),
            np.cos(2 * np.pi * dow / 7),
        ],
        axis=1,
    )


# {
#   "責務": {"window_ret": "決定行ごとの、窓(5分足の本数)の対数収益(bp)。両端のどちらかがnanならnan"},
#   "引数": {"logp": "(T,P)", "rows": "k", "w": "窓"}, "戻り値": {"r": "(R,P) bp"}
# }
def window_ret(logp, rows, w: int) -> np.ndarray:
    prev = rows - w
    out = np.full((len(rows), logp.shape[1]), np.nan, dtype=np.float32)
    ok = prev >= 0
    out[ok] = 1e4 * (logp[rows[ok]] - logp[prev[ok]])
    return out


# {
#   "責務": {"realized_vol": "5分収益の二乗和の平方根(bp)を、決定行ごとに出す(窓w本。累積和で高速)"},
#   "引数": {"logp": "(T,)一つの系列", "rows": "k", "w": "窓"}, "戻り値": {"v": "(R,)"}
# }
def realized_vol(logp, rows, w: int) -> np.ndarray:
    r = np.diff(logp.astype(np.float64), prepend=np.nan)
    c = np.cumsum(np.nan_to_num(r) ** 2)
    prev = np.clip(rows - w, 0, None)
    return 1e4 * np.sqrt(np.maximum(c[rows] - c[prev], 0.0))


# {
#   "責務": {"fx_relative_block": "為替の全ペア共通の相対値の特徴(毎時の決定行ごと): 強弱の変化・順位・散らばり・減衰つきの水準・三角の乖離のz"},
#   "引数": {"logp": "(T,28)", "rows": "全ての正時の行", "hl_hours": "減衰の半減期(時間)", "tri_hl": "三角のzの半減期(時間)"},
#   "戻り値": {"blk": "辞書: change[w](R,8)、rank[w]、disp[w]、resid[w](R,28)、decay[h](R,8)、tri_z(R,K)、tri_names、tri_dev(R,K)"}
# }
def fx_relative_block(logp, rows, hl_hours=(6, 24, 120, 600), tri_hl=48):
    base, quote = strength.pair_index(PAIRS)
    ch = strength.strength_changes(logp, base, quote, 8, WINDOWS, rows)
    # 1時間ごとの強弱(重ならない)を、減衰つきで足し込んだ水準
    hourly = ch["change"][12]
    dec = strength.decayed_strength(hourly, hl_hours)
    tris = triangle.triangles(base, quote, 8)
    d, _ = triangle.triangle_deviation(logp[rows].astype(np.float64), base, quote, tris)
    d = np.where(np.isfinite(d), d, np.nan)
    z = triangle.deviation_z(d, tri_hl)
    names = ["".join(CURRENCIES[i][:3] for i in t) for t in tris]
    return {
        "change": ch["change"],
        "rank": ch["rank"],
        "disp": ch["disp"],
        "resid": ch["resid"],
        "decay": dec,
        "tri_z": z,
        "tri_dev": d,
        "tri_names": names,
        "tris": tris,
    }


# {
#   "責務": {"fx_target_features": "1つの円クロス(または任意ペア)について、特徴(基準と相対値)を行列にする"},
#   "引数": {"j": "ペアの列番号", "logp": "(T,28)", "rows": "全ての正時の行", "blk": "fx_relative_blockの結果", "ts": "決定時刻"},
#   "戻り値": {"xb": "(R,Fb)基準の特徴", "xr": "(R,Fr)相対値の特徴", "names_b": "名前", "names_r": "名前"}
# }
def fx_target_features(j, logp, rows, blk, ts):
    base, quote = strength.pair_index(PAIRS)
    bi, qi = int(base[j]), int(quote[j])
    own = [window_ret(logp[:, [j]], rows, w)[:, 0] for w in WINDOWS]
    xb = np.stack(
        own + [realized_vol(logp[:, j], rows, 12), realized_vol(logp[:, j], rows, 288)], axis=1
    )
    xb = np.concatenate([xb, time_feats(ts)], axis=1)
    nb = [f"own_{n}" for n in WIN_NAMES] + ["rv1h", "rv1d", "hsin", "hcos", "dsin", "dcos"]
    cols, nr = [], []
    for w, wn in zip(WINDOWS, WIN_NAMES, strict=True):
        for c in range(8):
            cols.append(blk["change"][w][:, c])
            nr.append(f"s_{CURRENCIES[c]}_{wn}")
        cols.append(blk["disp"][w])
        nr.append(f"disp_{wn}")
        cols.append(blk["rank"][w][:, bi])
        cols.append(blk["rank"][w][:, qi])
        nr += [f"rank_b_{wn}", f"rank_q_{wn}"]
        cols.append(blk["resid"][w][:, j] * 1e4)
        nr.append(f"resid_{wn}")
    for h, v in blk["decay"].items():
        for c in range(8):
            cols.append(v[:, c] * 1e4)
            nr.append(f"dec_{CURRENCIES[c]}_{h}h")
    cols.append(np.nanmean(np.abs(blk["tri_z"]), axis=1))
    nr.append("tri_absz_mean")
    for nm in ("USDEURJPY", "USDGBPJPY", "USDJPYAUD", "USDJPYNZD", "USDJPYCAD", "USDJPYCHF"):
        i = blk["tri_names"].index(nm)
        cols.append(blk["tri_z"][:, i])
        nr.append(f"triz_{nm}")
    return xb, np.stack(cols, axis=1), nb, nr


# {
#   "責務": {"crypto_relative_block": "暗号資産の相対値の特徴(毎時の決定行ごと): 市場因子(平均・主成分1)、固有の動き、順位(モメンタム/反転)、散らばり"},
#   "引数": {"logp": "(T,14)5分格子", "rows": "全ての正時の行"},
#   "戻り値": {"blk": "辞書: mkt(R,),pc1(R,),idio[w](R,N),rank_mom[w],rank_rev[w],disp[w],beta(R,N),hret(R,N)"}
# }
def crypto_relative_block(logp, rows):
    hl = logp[rows].astype(np.float64)
    hret = np.diff(hl, axis=0, prepend=np.nan) * 1e4  # 毎時の収益(bp)
    f_mean, _ = cross_section.market_factor(hret, "mean")
    f_pc, _ = cross_section.market_factor(
        hret, "pc1", half_life=24 * 60.0, block=24, min_obs=24 * 30
    )
    beta = cross_section.ew_beta(hret, f_mean, 24 * 30.0)
    idio = cross_section.idiosyncratic(hret, f_mean, beta)
    out = {
        "mkt": f_mean,
        "pc1": f_pc,
        "beta": beta,
        "hret": hret,
        "idio": {},
        "rank_mom": {},
        "rank_rev": {},
        "disp": {},
        "raw_win": {},
    }
    for w in (1, 4, 24, 72, 168):  # 時間
        out["idio"][w] = cross_section.window_sum(idio, w)
        out["rank_mom"][w] = cross_section.xs_scores(idio, w, reversal=False)
        out["rank_rev"][w] = cross_section.xs_scores(idio, w, reversal=True)
        raw = cross_section.window_sum(hret, w)
        out["raw_win"][w] = raw
        out["disp"][w] = np.nanstd(raw, axis=1)
    return out


# {
#   "責務": {"crypto_target_features": "1銘柄について、基準と相対値の特徴を行列にする"},
#   "引数": {"j": "銘柄の列番号", "logp": "(T,14)", "rows": "正時の行", "blk": "crypto_relative_blockの結果", "ts": "決定時刻", "jpy": "(R,5)円の強弱の変化(5窓)か、None"},
#   "戻り値": {"xb": "基準", "xr": "相対値", "names_b": "名前", "names_r": "名前"}
# }
def crypto_target_features(j, logp, rows, blk, ts, jpy=None):
    wins = (1, 3, 12, 48, 288, 864)
    wn = ("5m", "15m", "1h", "4h", "1d", "3d")
    own = [window_ret(logp[:, [j]], rows, w)[:, 0] for w in wins]
    xb = np.stack(
        own + [realized_vol(logp[:, j], rows, 12), realized_vol(logp[:, j], rows, 288)], axis=1
    )
    xb = np.concatenate([xb, time_feats(ts)], axis=1)
    nb = [f"own_{n}" for n in wn] + ["rv1h", "rv1d", "hsin", "hcos", "dsin", "dcos"]
    cols, nr = [], []
    mk5 = np.nanmean(
        np.stack([window_ret(logp[:, [c]], rows, 3)[:, 0] for c in range(logp.shape[1])], axis=1),
        axis=1,
    )
    cols.append(mk5)
    nr.append("mkt_15m")
    for w in (1, 4, 24, 72, 168):
        cols += [
            blk["raw_win"][w][:, j],
            blk["idio"][w][:, j],
            blk["rank_mom"][w][:, j],
            blk["disp"][w],
            np.nanmean(blk["raw_win"][w], axis=1),
        ]
        nr += [f"raw_{w}h", f"idio_{w}h", f"rank_mom_{w}h", f"disp_{w}h", f"mkt_{w}h"]
    cols.append(blk["beta"][:, j])
    nr.append("beta")
    cols.append(blk["pc1"] - blk["mkt"])
    nr.append("pc1_minus_mean")
    if jpy is not None:
        for i, n in enumerate(WIN_NAMES):
            cols.append(jpy[:, i])
            nr.append(f"jpy_{n}")
    return xb, np.stack(cols, axis=1), nb, nr
