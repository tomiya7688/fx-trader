"""先物の指標(建玉・上位トレーダー比・買い売りの量比・資金調達率)から判断の時刻の特徴を作り、費用の前の値との関係を測る部品。

特徴は1時間の格子で作り、判断の時刻までに終わった1時間の値だけを使う(最大2時間前まで。古い値は前の値で埋めず欠けにする)。
設計は docs/features/method-reliability-axes.md の「判断の記録への入力」。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fx_trader.discovery.forward3 import HOUR_MS, latest_closed, trailing_z

FEATURES = ("oi_1h", "oi_4h", "oi_24h", "top_trader_ls", "taker_ratio", "funding")
METRIC_COLUMNS = {
    "sum_open_interest": "sum_open_interest",
    "sum_toptrader_long_short_ratio": "sum_toptrader_long_short_ratio",
    "sum_taker_long_short_vol_ratio": "sum_taker_long_short_vol_ratio",
}


def _to_ms(text: pd.Series) -> np.ndarray:
    when = pd.to_datetime(text, utc=True)
    return ((when - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")).to_numpy(np.int64)


# {
#   "責務": {"binance_symbol": "GMOの銘柄名をBinance先物の銘柄名にする"},
#   "引数": {"sym": "GMOの銘柄名(例 BTC)"},
#   "戻り値": ["Binanceの銘柄名(例 BTCUSDT)"]
# }
def binance_symbol(sym: str) -> str:
    return f"{sym}USDT"


# {
#   "責務": {"load_metrics": "銘柄の5分ごとの指標(建玉・上位トレーダー比・買い売りの量比)を読む"},
#   "引数": {"folder": "metricsの置き場(銘柄ごとの日次csv)", "symbol": "Binanceの銘柄名", "before_ms": "この時刻より前の行だけ(2026-08-29の境)"},
#   "戻り値": ["create_ms と3つの指標を持つ表。無ければ空の表"]
# }
def load_metrics(folder: Path, symbol: str, before_ms: int) -> pd.DataFrame:
    files = sorted((folder / symbol).glob("*.csv"))
    cols = ["create_time", *METRIC_COLUMNS]
    if not files:
        return pd.DataFrame(columns=["create_ms", *METRIC_COLUMNS])
    d = pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)
    out = pd.DataFrame({"create_ms": _to_ms(d["create_time"])})
    for c in METRIC_COLUMNS:
        out[c] = d[c].astype(float).to_numpy()
    return (
        out[out["create_ms"] < before_ms]
        .sort_values("create_ms", kind="stable")
        .reset_index(drop=True)
    )


# {
#   "責務": {"load_funding": "銘柄の資金調達率(月ごとのcsv)を読む"},
#   "引数": {"folder": "fundingの置き場", "symbol": "Binanceの銘柄名", "before_ms": "この時刻より前の行だけ"},
#   "戻り値": ["calc_ms と rate を持つ表。無ければ空の表"]
# }
def load_funding(folder: Path, symbol: str, before_ms: int) -> pd.DataFrame:
    files = sorted((folder / symbol).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=["calc_ms", "rate"])
    d = pd.concat(
        [pd.read_csv(f, usecols=["calc_time", "last_funding_rate"]) for f in files],
        ignore_index=True,
    )
    out = pd.DataFrame(
        {"calc_ms": d["calc_time"].astype(np.int64), "rate": d["last_funding_rate"].astype(float)}
    )
    return (
        out[out["calc_ms"] < before_ms].sort_values("calc_ms", kind="stable").reset_index(drop=True)
    )


# {
#   "責務": {"feature_table": "1時間の格子で、6つの特徴を作る(各特徴はその銘柄の直前の窓でz)"},
#   "処理": [
#     "5分の行を時間の開始で束ね、建玉は最後の値、2つの比は対数の平均にする",
#     "格子は途切れなく並べ、行がない時間は欠けにする",
#     "建玉は1・4・24時間の対数変化にする",
#     "資金調達率は、その時間の開始までに計算された最後の値にする",
#     "全部を、その時間を含まない直前の窓の平均と標準偏差でzにする"
#   ],
#   "引数": {"metrics": "5分の指標", "funding": "資金調達率", "cfg": "oi_hours, z_window, z_min"},
#   "戻り値": ["時間の開始(ms)を添字にした6列の表。指標がなければ空"]
# }
def feature_table(metrics: pd.DataFrame, funding: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame(columns=list(FEATURES))
    hour = metrics["create_ms"].to_numpy(np.int64) // HOUR_MS * HOUR_MS
    g = metrics.assign(hour=hour).groupby("hour")
    grid = np.arange(hour.min(), hour.max() + HOUR_MS, HOUR_MS)
    oi = g["sum_open_interest"].last().reindex(grid)
    top = np.log(metrics["sum_toptrader_long_short_ratio"]).groupby(hour).mean().reindex(grid)
    taker = np.log(metrics["sum_taker_long_short_vol_ratio"]).groupby(hour).mean().reindex(grid)
    raw = pd.DataFrame(index=grid)
    for k in cfg["oi_hours"]:
        raw[f"oi_{k}h"] = np.log(oi / oi.shift(k))
    raw["top_trader_ls"], raw["taker_ratio"] = top, taker
    if funding.empty:
        raw["funding"] = np.nan
    else:
        calc = funding["calc_ms"].to_numpy(np.int64)
        k = np.searchsorted(calc, grid, side="right") - 1
        raw["funding"] = np.where(k >= 0, funding["rate"].to_numpy()[np.maximum(k, 0)], np.nan)
    out = pd.DataFrame(index=grid)
    for name in FEATURES:
        out[name] = trailing_z(raw[name].to_numpy(float), cfg["z_window"], cfg["z_min"])
    return out


# {
#   "責務": {"features_at": "判断の時刻ごとに、直前に終わった1時間の特徴を返す(古い・欠けは欠けのまま)"},
#   "引数": {"table": "feature_tableの結果", "ts": "判断の時刻(ms)"},
#   "戻り値": ["特徴の名前から配列への辞書"]
# }
def features_at(table: pd.DataFrame, ts) -> dict:
    ts = np.asarray(ts, np.int64)
    if table.empty:
        return {name: np.full(ts.size, np.nan) for name in FEATURES}
    return {name: latest_closed(table[name], ts) for name in FEATURES}


# {
#   "責務": {"shift_table": "置き換えの検定のために、特徴の列を時間の数だけ円環にずらす(時間の添字は動かさない)"},
#   "引数": {"table": "feature_tableの結果", "hours": "ずらす時間の数"},
#   "戻り値": ["ずらした表"]
# }
def shift_table(table: pd.DataFrame, hours: int) -> pd.DataFrame:
    return pd.DataFrame(
        np.roll(table.to_numpy(float), hours, axis=0), index=table.index, columns=table.columns
    )


# {
#   "責務": {"cluster_slope": "切片つきの最小二乗の傾きを、日でまとめた標準誤差で出す"},
#   "処理": ["xを中心化して傾きを出す", "日ごとの x*残差 の和から標準誤差を作る(日の数で小標本の補正)", "tの片側と両側のp値は日の数-1の自由度のt分布"],
#   "引数": {"y": "費用の前のbp", "x": "dir*特徴", "day": "日の番号"},
#   "戻り値": ["傾き、標準誤差、t、両側p、件数、日の数の辞書"]
# }
def cluster_slope(y, x, day) -> dict:
    y, x, day = np.asarray(y, float), np.asarray(x, float), np.asarray(day)
    xc = x - x.mean()
    sxx = float((xc**2).sum())
    slope = float((xc * (y - y.mean())).sum() / sxx)
    resid = y - y.mean() - slope * xc
    score = pd.Series(xc * resid).groupby(day).sum().to_numpy()
    g = len(score)
    se = float(np.sqrt((score**2).sum() * g / max(g - 1, 1)) / sxx)
    t = slope / se if se > 0 else (np.inf if slope != 0 else 0.0)
    p = float(2 * stats.t.sf(abs(t), max(g - 1, 1))) if np.isfinite(t) else 0.0
    return {"slope": slope, "se": se, "t": float(t), "p": p, "n": int(len(y)), "days": int(g)}


# {
#   "責務": {"pick_extreme": "発見の分位で固定したしきい値より、傾きの向きに極端な行に印を付ける"},
#   "引数": {"x": "dir*特徴", "ref": "しきい値を決める値(発見の期間のdir*特徴)", "q": "上位の割合の分位(0.8なら上位2割)", "sign": "発見の傾きの符号"},
#   "戻り値": ["印の配列(欠けはFalse)"]
# }
def pick_extreme(x, ref, q: float, sign: float) -> np.ndarray:
    x, ref = np.asarray(x, float), np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    with np.errstate(invalid="ignore"):
        if sign >= 0:
            return x >= np.quantile(ref, q)
        return x <= np.quantile(ref, 1 - q)
