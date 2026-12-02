# {
#   "責務": {"features": "各系列から、複数の時間幅の収益・変動・出来高・非対称性・極値・順位・標準化・差分・比・遅れ・移動統計・季節性・イベント距離・系列の組み合わせを、未来を使わず大量に作る"},
#   "補足": [
#     "特徴は取引日tの行に置き、t-1日(extra_lagがあればさらに前)までに確定した値だけを使います。窓はすべて過去向きで、標準化も過去の窓だけです",
#     "季節性とイベント距離は、予定が事前に分かるので、当日tの値をそのまま使います",
#     "系列ごとの特徴は、その系列の観測日の上で計算し、暦の格子へは『直前の観測』を最大10日だけ延ばして載せます(週末の為替は金曜の値)",
#     "窓は最大250なので、後ろから約300日ぶんの再計算で、既存の値と同じ結果になります(差分更新)"
#   ]
# }
import numpy as np
import pandas as pd

from fx_trader.engine.catalog import SeriesSpec
from fx_trader.flows.calendar import gotobi_mask

MAX_FFILL = 10
# 組み合わせ特徴を作る中核の系列(名前の前方一致で存在するものだけ使う)
CORE_PAIRS = (
    "fx:USD_JPY",
    "fx:EUR_JPY",
    "fx:GBP_JPY",
    "fx:AUD_JPY",
    "crypto:BTC",
    "crypto:ETH",
    "crypto:SOL",
    "crypto:XRP",
    "yahoo:^N225",
    "yahoo:^GSPC",
    "yahoo:^IXIC",
    "yahoo:^VIX",
    "yahoo:DX-Y.NYB",
    "yahoo:GC=F",
    "yahoo:CL=F",
    "yahoo:^TNX",
)
EVENT_CAP = 30
MIN_VALID = 200


# {
#   "責務": {"_z": "過去の窓だけで標準化する(窓の平均と標準偏差。現在の値を含む=観測日の値で、後で1日ずらす)"},
#   "引数": {"x": "Series", "w": "窓の長さ"}, "戻り値": {"z": "Series"}
# }
def _z(x: pd.Series, w: int) -> pd.Series:
    m = x.rolling(w, min_periods=max(5, w // 2))
    return (x - m.mean()) / m.std().replace(0, np.nan)


# {
#   "責務": {"_price_features": "価格型の系列の特徴(収益・変動・非対称性・極値・順位・標準化・遅れ・移動統計・出来高)"},
#   "引数": {"df": "日足(close必須。high/low/volume/rv があれば使う)"},
#   "戻り値": {"feats": "dict[名前, Series](観測日の上。まだ1日ずらしていない)"}
# }
def _price_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    c = df.close.astype(float)
    lc = np.log(c.where(c > 0))
    r = lc.diff()
    f: dict[str, pd.Series] = {}
    for w in (1, 2, 3, 5, 10, 20, 60):
        f[f"ret{w}"] = lc.diff(w)
    vol = {w: r.rolling(w, min_periods=max(3, w // 2)).std() for w in (5, 10, 20, 60)}
    for w, v in vol.items():
        f[f"vol{w}"] = v
    f["volratio_5_20"] = vol[5] / vol[20]
    f["volratio_20_60"] = vol[20] / vol[60]
    up = (r.clip(lower=0) ** 2).rolling(20, min_periods=10).sum()
    dn = (r.clip(upper=0) ** 2).rolling(20, min_periods=10).sum()
    f["asym20"] = (up - dn) / (up + dn).replace(0, np.nan)
    up60 = (r.clip(lower=0) ** 2).rolling(60, min_periods=30).sum()
    dn60 = (r.clip(upper=0) ** 2).rolling(60, min_periods=30).sum()
    f["asym60"] = (up60 - dn60) / (up60 + dn60).replace(0, np.nan)
    f["updown_cnt20"] = (r > 0).astype(float).rolling(20, min_periods=10).mean()
    for w in (20, 60, 250):
        f[f"dist_hi{w}"] = c / c.rolling(w, min_periods=w // 2).max() - 1
        f[f"dist_lo{w}"] = c / c.rolling(w, min_periods=w // 2).min() - 1
        f[f"rank{w}"] = c.rolling(w, min_periods=w // 2).rank(pct=True)
        f[f"z{w}"] = _z(c, w)
    for w in (5, 20, 60):
        f[f"ma_gap{w}"] = c / c.rolling(w, min_periods=max(3, w // 2)).mean() - 1
    f["retz1"] = r / vol[20].shift(1)
    f["retz5"] = lc.diff(5) / (vol[20].shift(1) * np.sqrt(5))
    f["retz20"] = lc.diff(20) / (vol[60].shift(1) * np.sqrt(20))
    for k in (2, 3, 4, 5):
        f[f"lag_ret{k}"] = r.shift(k - 1)
    f["skew20"] = r.rolling(20, min_periods=15).skew()
    f["kurt20"] = r.rolling(20, min_periods=15).kurt()
    f["maxret20"] = r.rolling(20, min_periods=10).max()
    f["minret20"] = r.rolling(20, min_periods=10).min()
    f["maxabs20"] = r.abs().rolling(20, min_periods=10).max()
    f["retrank60"] = r.rolling(60, min_periods=30).rank(pct=True)
    if df.high.notna().sum() > MIN_VALID and df.low.notna().sum() > MIN_VALID:
        hl = np.log((df.high / df.low).where((df.low > 0) & (df.high >= df.low)))
        f["hl1"] = hl
        f["hl5"] = hl.rolling(5, min_periods=3).mean()
        f["hlz20"] = _z(hl, 20)
        f["close_loc"] = ((df.close - df.low) / (df.high - df.low).replace(0, np.nan)).clip(0, 1)
        f["gap"] = (
            np.log(df.open.where(df.open > 0) / c.shift(1))
            if df.open.notna().sum() > MIN_VALID
            else np.nan
        )
    if df.rv.notna().sum() > MIN_VALID:
        lrv = np.log(df.rv.where(df.rv > 0))
        f["lrv1"] = lrv
        f["lrv5"] = lrv.rolling(5, min_periods=3).mean()
        f["lrv_z20"] = _z(lrv, 20)
        f["lrv_gap"] = lrv - lrv.rolling(60, min_periods=30).mean()
    if df.volume.notna().sum() > MIN_VALID:
        lv = np.log1p(df.volume.clip(lower=0))
        f["vol_z20"] = _z(lv, 20)
        f["vol_chg5"] = np.log(
            df.volume.rolling(5, min_periods=3).mean()
            / df.volume.rolling(20, min_periods=10).mean()
        )
        f["vol_rank60"] = lv.rolling(60, min_periods=30).rank(pct=True)
        f["ret_x_vol"] = r * f["vol_z20"]
    return f


# {
#   "責務": {"_level_features": "水準型の系列(金利・恐怖指数・建玉・比率)の特徴。差分・標準化・順位・位置・遅れ"},
#   "引数": {"df": "日足"}, "戻り値": {"feats": "dict[名前, Series]"}
# }
def _level_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    v = df.close.astype(float)
    d = v.diff()
    f: dict[str, pd.Series] = {"level": v}
    for w in (1, 5, 20):
        f[f"diff{w}"] = v.diff(w)
    for w in (20, 60, 250):
        f[f"z{w}"] = _z(v, w)
    for w in (60, 250):
        f[f"rank{w}"] = v.rolling(w, min_periods=w // 2).rank(pct=True)
        lo, hi = v.rolling(w, min_periods=w // 2).min(), v.rolling(w, min_periods=w // 2).max()
        f[f"pos{w}"] = (v - lo) / (hi - lo).replace(0, np.nan)
    f["dstd20"] = d.rolling(20, min_periods=10).std()
    f["dz1"] = d / d.rolling(60, min_periods=30).std().shift(1)
    f["lag_diff2"] = d.shift(1)
    f["lag_diff3"] = d.shift(2)
    f["ma_gap20"] = v - v.rolling(20, min_periods=10).mean()
    if (v > 0).all():
        f["pct5"] = np.log(v).diff(5)
        f["pct20"] = np.log(v).diff(20)
    return f


# {
#   "責務": {"_flow_features": "量型(出来高・取引数)の特徴。対数の変化・標準化・順位・短期/長期の比"},
#   "引数": {"df": "日足"}, "戻り値": {"feats": "dict[名前, Series]"}
# }
def _flow_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    x = df.close.astype(float).clip(lower=0)
    lv = np.log1p(x)
    f = {
        "chg1": lv.diff(),
        "chg5": lv.diff(5),
        "chg20": lv.diff(20),
        "lag_chg2": lv.diff().shift(1),
    }
    for w in (20, 60):
        f[f"z{w}"] = _z(lv, w)
    f["rank60"] = lv.rolling(60, min_periods=30).rank(pct=True)
    f["rank250"] = lv.rolling(250, min_periods=125).rank(pct=True)
    f["ratio5_20"] = np.log(
        x.rolling(5, min_periods=3).mean() / x.rolling(20, min_periods=10).mean()
    )
    f["dist_hi60"] = lv - lv.rolling(60, min_periods=30).max()
    return f


# {
#   "責務": {"_pnl_features": "日損益の流れの特徴。直近の損益の和・勝率・ばらつき・標準化・遅れ・ドローダウン"},
#   "補足": ["流れは取引のあった日だけ値がある。窓は『取引のあった日』の数で数える"],
#   "引数": {"df": "日足(closeが日損益bp)"}, "戻り値": {"feats": "dict[名前, Series]"}
# }
def _pnl_features(df: pd.DataFrame) -> dict[str, pd.Series]:
    p = df.close.astype(float)
    f: dict[str, pd.Series] = {}
    for w in (1, 3, 5, 10, 20):
        f[f"sum{w}"] = p.rolling(w, min_periods=max(1, w // 2)).sum()
    f["mean60"] = p.rolling(60, min_periods=20).mean()
    sd = p.rolling(20, min_periods=10).std()
    f["std20"] = sd
    f["z1"] = p / p.rolling(60, min_periods=20).std().shift(1)
    f["win5"] = (p > 0).astype(float).rolling(5, min_periods=3).mean()
    f["win20"] = (p > 0).astype(float).rolling(20, min_periods=10).mean()
    f["sharpe20"] = p.rolling(20, min_periods=10).mean() / sd.replace(0, np.nan)
    f["lag2"] = p.shift(1)
    f["lag3"] = p.shift(2)
    cum = p.fillna(0).cumsum()
    f["dd20"] = cum - cum.rolling(20, min_periods=5).max()
    f["worst20"] = p.rolling(20, min_periods=5).min()
    return f


# {
#   "責務": {"series_features": "1系列の特徴を作る(観測日の上、1日ずらす前)"},
#   "引数": {"spec": "SeriesSpec", "df": "日足"},
#   "戻り値": {"feats": "DataFrame(index=観測日, columns=特徴名。無効な列は除く)"}
# }
def series_features(spec: SeriesSpec, df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["close"])
    if len(df) < MIN_VALID // 2:
        return pd.DataFrame()
    fn = {
        "price": _price_features,
        "level": _level_features,
        "flow": _flow_features,
        "pnl": _pnl_features,
    }[spec.kind]
    f = fn(df)
    out = pd.DataFrame({k: v for k, v in f.items() if isinstance(v, pd.Series)}).replace(
        [np.inf, -np.inf], np.nan
    )
    return out


# {
#   "責務": {"to_calendar": "観測日の特徴を暦の日の格子へ載せ、使える日だけにする。直前の観測を最大10日延ばし、(1+extra_lag)日ずらす"},
#   "引数": {"feat": "DataFrame(観測日index)", "cal": "暦の日の番号の配列(連続)", "extra_lag": "確定の遅れ(日)"},
#   "戻り値": {"arr": "float32の2次元配列(len(cal)×特徴数)"}
# }
def to_calendar(feat: pd.DataFrame, cal: np.ndarray, extra_lag: int = 0) -> np.ndarray:
    lo = min(int(cal[0]) - 1 - extra_lag - MAX_FFILL, int(feat.index.min()))
    full = pd.RangeIndex(lo, int(cal[-1]) + 1)
    g = (
        feat[~feat.index.duplicated(keep="last")]
        .reindex(full)
        .ffill(limit=MAX_FFILL)
        .shift(1 + extra_lag)
    )
    return g.reindex(cal).to_numpy(dtype=np.float32)


# {
#   "責務": {"pair_features": "2つの価格系列の組み合わせ特徴。相対強弱・比の標準化・回帰残差・ローリング相関とベータ・共和分の乖離"},
#   "引数": {"a": "日足A", "b": "日足B"},
#   "戻り値": {"feats": "DataFrame(index=両方の観測がある日)"}
# }
def pair_features(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    j = pd.concat({"a": a.close, "b": b.close}, axis=1).dropna()
    j = j[(j.a > 0) & (j.b > 0)]
    if len(j) < 300:
        return pd.DataFrame()
    la, lb = np.log(j.a), np.log(j.b)
    ra, rb = la.diff(), lb.diff()
    f: dict[str, pd.Series] = {}
    for w in (1, 5, 20):
        f[f"rel{w}"] = la.diff(w) - lb.diff(w)
    sp = la - lb
    f["ratio_z60"] = _z(sp, 60)
    f["ratio_z250"] = _z(sp, 250)
    cov = ra.rolling(60, min_periods=40).cov(rb)
    beta = cov / rb.rolling(60, min_periods=40).var().replace(0, np.nan)
    f["beta60"] = beta
    resid1 = ra - beta.shift(1) * rb
    f["resid5"] = resid1.rolling(5, min_periods=4).sum() / (
        resid1.rolling(60, min_periods=30).std().shift(1) * np.sqrt(5)
    )
    f["resid1_z"] = resid1 / resid1.rolling(60, min_periods=30).std().shift(1)
    c20 = ra.rolling(20, min_periods=15).corr(rb)
    c60 = ra.rolling(60, min_periods=40).corr(rb)
    f["corr20"], f["corr60"], f["corr_chg"] = c20, c60, c20 - c60
    b250 = la.rolling(250, min_periods=150).cov(lb) / lb.rolling(
        250, min_periods=150
    ).var().replace(0, np.nan)
    f["coint_z120"] = _z(la - b250.shift(1) * lb, 120)
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)


# {
#   "責務": {"seasonal_features": "暦の季節性。曜日・月末・月の日・五十日・月・四半期末までの距離。予定が事前に分かるので当日の値を使う"},
#   "処理": ["曜日と週末の印を作る", "月の日・月末・月初の印を作る", "五十日は flows.calendar.gotobi_mask(日本の祝日と年末年始を除いた営業日で数え、休みは直前の営業日へ繰り上げ)で決める", "月の周期と四半期の位置を作る"],
#   "引数": {"cal": "取引日の番号の配列(1970年1月1日からの日数)"},
#   "戻り値": {"feats": "dict[名前, float32の配列]"}
# }
def seasonal_features(cal: np.ndarray) -> dict[str, np.ndarray]:
    dt = pd.to_datetime(cal.astype("int64") * 86_400, unit="s")
    dow = ((cal + 3) % 7).astype(int)
    f: dict[str, np.ndarray] = {}
    for k in range(5):
        f[f"season|dow{k}"] = (dow == k).astype(np.float32)
    f["season|weekend"] = (dow >= 5).astype(np.float32)
    dom = dt.day.to_numpy()
    dim = dt.days_in_month.to_numpy()
    f["season|dom"] = dom.astype(np.float32)
    f["season|month_end2"] = (dim - dom <= 1).astype(np.float32)
    f["season|month_start2"] = (dom <= 2).astype(np.float32)
    f["season|gotobi"] = gotobi_mask(cal.astype("int64")).astype(np.float32)
    mo = dt.month.to_numpy()
    f["season|month_sin"] = np.sin(2 * np.pi * mo / 12).astype(np.float32)
    f["season|month_cos"] = np.cos(2 * np.pi * mo / 12).astype(np.float32)
    qe = np.minimum(((mo - 1) % 3) * 31 + dom, 93)
    f["season|quarter_pos"] = (qe / 93).astype(np.float32)
    return f


# {
#   "責務": {"event_features": "指標・会合の種類ごとに、次までの日数・前回からの日数・当日か、を作る(上限30日)"},
#   "引数": {"cal": "取引日の番号", "events": "{種類: 昇順の取引日}"}, "戻り値": {"feats": "dict[名前, float32の配列]"}
# }
def event_features(cal: np.ndarray, events: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    f: dict[str, np.ndarray] = {}
    for kind, ev in events.items():
        i = np.searchsorted(ev, cal, side="left")
        nxt = np.where(i < len(ev), ev[np.minimum(i, len(ev) - 1)] - cal, EVENT_CAP)
        j = np.searchsorted(ev, cal, side="left") - 1
        prv = np.where(j >= 0, cal - ev[np.maximum(j, 0)], EVENT_CAP)
        f[f"event|{kind}_to_next"] = np.minimum(nxt, EVENT_CAP).astype(np.float32)
        f[f"event|{kind}_since_last"] = np.minimum(prv, EVENT_CAP).astype(np.float32)
        f[f"event|{kind}_today"] = (nxt == 0).astype(np.float32)
    return f


# {
#   "責務": {"clean_matrix": "特徴の行列から、有効な値が少ない・分散が0の列を除く"},
#   "引数": {"names": "列名", "mat": "float32行列"}, "戻り値": {"names": "残った列名", "mat": "残った行列"}
# }
def clean_matrix(names: list[str], mat: np.ndarray) -> tuple[list[str], np.ndarray]:
    ok = np.isfinite(mat).sum(0) >= MIN_VALID
    sd = np.nanstd(np.where(np.isfinite(mat), mat, np.nan), axis=0)
    ok &= np.nan_to_num(sd) > 1e-12
    return [n for n, k in zip(names, ok) if k], mat[:, ok]
