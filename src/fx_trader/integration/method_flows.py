# ruff: noqa: E501
# {
#   "責務": {"method_flows": "これまで日損益の流れになっていなかった手法(技術・季節性・相対値・群の先行遅行・歩進の線形・週末ギャップ・マクロ・分足の先行遅行)を、未来を使わない日損益の流れ(Stream)にする部品"},
#   "補足": [
#     "時間格子は毎時。時刻Hの判断は『Hまでの価格』だけを使い、約定は1分後(H+1分)の価格。保有はH+1分から次の格子のH+1分まで",
#     "費用は往復の費用(bp)を、ポジションの変化量×半分ずつ引く。暗号資産はスプレッド+レバレッジ手数料(SOL・DOGEは片道3bp)、為替は1bp",
#     "学習のある手法は、四半期ごとの再学習(その四半期より前に答えが分かった標本だけ)と、時間減衰(半減期)で重みを付ける",
#     "取引日は日本時間7:00境。データの無い日は流れに行を作らない(欠けは欠け)。データがあって建てなかった日は損益0・取引0"
#   ]
# }
import numpy as np
import pandas as pd

from fx_trader.integration.streams import Stream, trading_day

# 往復の費用(bp)。暗号資産: 実測スプレッド+レバレッジ手数料(BTC/ETH/XRPは0、SOL/DOGEは片道3bp=往復6bp)。LTCは実測が無いので、SOL並みを仮置き
COST_RT_BP = {
    "BTC": 2.7,
    "ETH": 5.7,
    "XRP": 4.1,
    "SOL": 5.1 + 6.0,
    "DOGE": 2.1 + 6.0,
    "LTC": 5.0 + 6.0,
    "FX": 1.0,
}
HOUR_MS = 3_600_000


# {
#   "責務": {"cost_rt": "銘柄名から往復の費用(bp)を返す"},
#   "引数": {"sym": "銘柄名(BTC・ETH_JPYなど。_JPYの付く為替はFX扱い)"},
#   "戻り値": {"c": "往復の費用(bp)"}
# }
def cost_rt(sym: str) -> float:
    if sym in COST_RT_BP:
        return COST_RT_BP[sym]
    if sym.endswith("_JPY") and sym[:3] not in COST_RT_BP:
        return COST_RT_BP["FX"]
    return COST_RT_BP.get(sym.split("_")[0], COST_RT_BP["FX"])


# {
#   "責務": {"position_pnl": "ポジション列から、毎時の損益(bp)と取引回数を出す。ポジションの変化量×往復費用/2を引く"},
#   "引数": {"pos": "(T,)各時刻の判断後のポジション(-1〜+1。nanは0)", "ret_bp": "(T,)次の格子までの収益(bp。nanは建てられない)", "cost_bp": "1単位の往復の費用(bp)"},
#   "戻り値": {"pnl": "(T,)毎時の損益", "ntr": "(T,)ポジションが変わった時刻を1とした回数"}
# }
def position_pnl(pos, ret_bp, cost_bp: float):
    pos = np.nan_to_num(np.asarray(pos, dtype=float))
    ret = np.asarray(ret_bp, dtype=float)
    ok = np.isfinite(ret)
    pos = np.where(ok, pos, 0.0)
    prev = np.concatenate([[0.0], pos[:-1]])
    chg = np.abs(pos - prev)
    pnl = pos * np.where(ok, ret, 0.0) - 0.5 * cost_bp * chg
    return pnl, (chg > 1e-9).astype(float)


# {
#   "責務": {"hourly_to_stream": "毎時の損益を、取引日(日本時間7:00境)ごとの流れにする。有効な時刻(価格がある時刻)のある日だけ行を作る"},
#   "引数": {"name": "流れの名前", "group": "仲間の名前", "ts_ms": "(T,)格子の時刻(UTCミリ秒)", "pnl": "(T,)", "ntr": "(T,)", "valid": "(T,)価格があり判断できた時刻", "start_day": "出力の最初の日(これより前は捨てる)", "end_day": "出力の最後の日"},
#   "戻り値": {"stream": "Stream。有効な日が無ければNone"}
# }
def hourly_to_stream(name, group, ts_ms, pnl, ntr, valid, start_day=None, end_day=None):
    day = trading_day(ts_ms)
    sel = np.asarray(valid, dtype=bool)
    if start_day is not None:
        sel &= day >= start_day
    if end_day is not None:
        sel &= day <= end_day
    if not sel.any():
        return None
    ud, inv = np.unique(day[sel], return_inverse=True)
    p = np.bincount(inv, np.asarray(pnl)[sel], minlength=len(ud))
    n = np.bincount(inv, np.asarray(ntr)[sel], minlength=len(ud))
    return Stream(name, group, ud, p, n.astype(np.int64))


# {
#   "責務": {"load_hourly": "1分足から、毎時の判断価格(H時点の直前の足の終値)と約定価格(H+1分の足の終値)の格子を作る"},
#   "引数": {"con": "sqlite接続", "source": "bars.source", "symbol": "銘柄", "price_types": "価格の種類(為替はbidとask、暗号はtrade)", "since_ms": "開始", "ffill_min": "0超なら、足が無い分(取引の無い分)を直前の終値で最大この分数まで引き継ぐ(暗号資産用)", "until_ms": "指定すると、この時刻以後に始まる足を読まない"},
#   "戻り値": {"s": "pandas.DataFrame(index=格子の時刻ms, 列 sig・ent)。価格が無い所はnan"}
# }
def load_hourly(
    con,
    source: str,
    symbol: str,
    price_types: tuple[str, ...],
    since_ms: int,
    ffill_min: int = 0,
    until_ms: int | None = None,
):
    cols = []
    for pt in price_types:
        q = (
            "select start_ms, close from bars where source=? and symbol=? and timeframe='1m' "
            "and price_type=? and start_ms>=? and start_ms<?"
        )
        if ffill_min == 0:
            q += " and (start_ms % 3600000) in (0, 3540000)"
        upper = 2**62 if until_ms is None else until_ms
        rows = con.execute(q, (source, symbol, pt, since_ms, upper)).fetchall()
        s = pd.Series({int(a): float(b) for a, b in rows}, dtype=float)
        cols.append(s)
    mid = sum(cols) / len(cols)
    if mid.empty:
        # 手元の価格がない銘柄は、空の格子にする(呼出し側の結合で全部が欠けになる)
        return pd.DataFrame({"sig": [], "ent": []}, index=pd.Index([], dtype=np.int64), dtype=float)
    grid = np.arange((since_ms // HOUR_MS + 1) * HOUR_MS, int(mid.index.max()) + HOUR_MS, HOUR_MS)
    mid = mid.sort_index()
    if ffill_min > 0:
        # 取引の無い分は足が無いので、直前の終値を最大ffill_min分だけ引き継ぐ(未来は使わない)
        tol = pd.Timedelta(minutes=ffill_min)
        mid.index = pd.to_datetime(mid.index, unit="ms")
        sig = mid.reindex(
            pd.to_datetime(grid - 60_000, unit="ms"), method="ffill", tolerance=tol
        ).to_numpy()
        ent = mid.reindex(pd.to_datetime(grid, unit="ms"), method="ffill", tolerance=tol).to_numpy()
    else:
        sig = mid.reindex(grid - 60_000).to_numpy()
        ent = mid.reindex(grid).to_numpy()
    return pd.DataFrame({"sig": sig, "ent": ent}, index=grid)


# {
#   "責務": {"forward_ret_bp": "約定価格から、次の格子までの収益(bp)を作る"},
#   "引数": {"ent": "(T,)約定価格", "h": "先の格子の数(通常1)"},
#   "戻り値": {"ret": "(T,)収益(bp)。後ろのh個と価格の無い所はnan"}
# }
def forward_ret_bp(ent, h: int = 1):
    ent = np.asarray(ent, dtype=float)
    out = np.full(len(ent), np.nan)
    out[:-h] = 1e4 * (ent[h:] / ent[:-h] - 1.0)
    return out


# {
#   "責務": {"hysteresis_position": "zの絶対値が入り口を超えたら逆張りで建て、出口より小さくなったら閉じる状態機械(未来を使わない)"},
#   "引数": {"z": "(T,)", "z_in": "入り口", "z_out": "出口"},
#   "戻り値": {"pos": "(T,)-1/0/+1。z>入り口で-1(売り)、z<-入り口で+1(買い)"}
# }
def hysteresis_position(z, z_in: float, z_out: float):
    z = np.asarray(z, dtype=float)
    pos = np.zeros(len(z))
    cur = 0.0
    for t in range(len(z)):
        v = z[t]
        if not np.isfinite(v):
            cur = 0.0
        elif cur == 0.0:
            if v > z_in:
                cur = -1.0
            elif v < -z_in:
                cur = 1.0
        elif (cur > 0 and v >= -z_out) or (cur < 0 and v <= z_out):
            cur = 0.0
        pos[t] = cur
    return pos


# {
#   "責務": {"tech_positions": "技術指標の規則のポジション列(全て、時刻Hまでの価格だけを使う)"},
#   "引数": {"sig": "(T,)判断価格", "kind": "mom・rev・donchian・rsi・boll・macross・lowvol_rev", "w": "窓(時間)"},
#   "戻り値": {"pos": "(T,)-1/0/+1"}
# }
def tech_positions(sig, kind: str, w: int):
    s = pd.Series(np.asarray(sig, dtype=float))
    lr = np.log(s).diff()
    if kind in ("mom", "rev"):
        r = np.log(s) - np.log(s.shift(w))
        pos = np.sign(r.to_numpy())
        return pos if kind == "mom" else -pos
    if kind == "donchian":
        hi = s.shift(1).rolling(w).max()
        lo = s.shift(1).rolling(w).min()
        raw = np.where(s > hi, 1.0, np.where(s < lo, -1.0, np.nan))
        return pd.Series(raw).ffill().fillna(0.0).to_numpy()
    if kind == "rsi":
        d = s.diff()
        up = d.clip(lower=0).ewm(alpha=1.0 / w, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1.0 / w, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        return np.where(rsi > 70, -1.0, np.where(rsi < 30, 1.0, 0.0))
    if kind == "boll":
        z = (s - s.rolling(w).mean()) / s.rolling(w).std()
        return hysteresis_position(z.to_numpy(), 2.0, 0.5)
    if kind == "macross":
        return np.sign((s.rolling(w).mean() - s.rolling(4 * w).mean()).to_numpy())
    if kind == "lowvol_rev":
        # 動きの小さい時(直前w時間の変動が、過去30日の中央値より小さい)だけ、直前w時間の動きの逆に建てる(補い合い候補)
        vol = lr.rolling(w).std()
        med = vol.rolling(24 * 30, min_periods=24 * 5).median().shift(1)
        r = np.log(s) - np.log(s.shift(w))
        pos = -np.sign(r.to_numpy())
        return np.where((vol < med).to_numpy(), pos, 0.0)
    raise ValueError(kind)


# {
#   "責務": {"bucket_forecast": "区分(時刻・曜日など)ごとの過去の収益の減衰つき平均を、その区分の次の出現の予想にする(直前までの出現だけを使う)"},
#   "引数": {"ret": "(T,)毎時の収益", "bucket": "(T,)区分の番号", "half_life": "半減期(その区分の出現回数)"},
#   "戻り値": {"f": "(T,)予想。標本の無い所はnan"}
# }
def bucket_forecast(ret, bucket, half_life: float):
    ret = np.asarray(ret, dtype=float)
    bucket = np.asarray(bucket)
    f = np.full(len(ret), np.nan)
    for b in np.unique(bucket):
        idx = np.where(bucket == b)[0]
        m = (
            pd.Series(ret[idx])
            .ewm(halflife=half_life, ignore_na=True, min_periods=30)
            .mean()
            .shift(1)
        )
        f[idx] = m.to_numpy()
    return f


# {
#   "責務": {"quarter_ids": "時刻(ミリ秒)を、暦の四半期の通し番号にする(再学習の区切り)"},
#   "引数": {"ts_ms": "(T,)"},
#   "戻り値": {"q": "(T,)整数"}
# }
def quarter_ids(ts_ms):
    d = pd.to_datetime(np.asarray(ts_ms, dtype=np.int64), unit="ms")
    return (d.year * 4 + (d.month - 1) // 3).to_numpy()


# {
#   "責務": {"ridge_walk_forward": "四半期ごとに、時間減衰の重みつきリッジ回帰を学び直し、次の四半期の予想を出す。答えが分かっていない標本(先読み期間にかかるもの)は学習に使わない"},
#   "引数": {"X": "(T,K)特徴(時刻Hまでで決まる)", "y": "(T,)先読み収益(bp)", "ts_ms": "(T,)", "horizon": "先読みの格子数", "half_life_h": "半減期(時間)", "lam": "リッジの強さ", "min_train": "学習に要る最小の標本数"},
#   "戻り値": {"pred": "(T,)予想(bp)。学習が足りない所はnan"}
# }
def ridge_walk_forward(
    X, y, ts_ms, horizon: int, half_life_h: float, lam: float = 10.0, min_train: int = 2000
):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    q = quarter_ids(ts_ms)
    pred = np.full(len(y), np.nan)
    for qq in np.unique(q):
        test = np.where(q == qq)[0]
        first = test[0]
        tr = np.arange(0, max(first - horizon, 0))
        ok = np.isfinite(y[tr]) & np.isfinite(X[tr]).all(1)
        tr = tr[ok]
        if len(tr) < min_train:
            continue
        age = (first - tr).astype(float)
        w = 0.5 ** (age / half_life_h)
        mu = np.average(X[tr], axis=0, weights=w)
        sd = np.sqrt(np.average((X[tr] - mu) ** 2, axis=0, weights=w)) + 1e-12
        Z = (X[tr] - mu) / sd
        ym = np.average(y[tr], weights=w)
        A = Z.T @ (Z * w[:, None]) + lam * np.eye(Z.shape[1])
        beta = np.linalg.solve(A, Z.T @ (w * (y[tr] - ym)))
        xt = X[test]
        okt = np.isfinite(xt).all(1)
        p = np.full(len(test), np.nan)
        p[okt] = ((xt[okt] - mu) / sd) @ beta + ym
        pred[test] = p
    return pred


# {
#   "責務": {"trailing_top_mask": "各時刻の|予想|が、直前の窓(過去の予想だけ)の上位share以内かを返す(未来を使わない閾値)"},
#   "引数": {"pred": "(T,)", "share": "上位の割合", "window": "窓(時間)"},
#   "戻り値": {"mask": "(T,)bool"}
# }
def trailing_top_mask(pred, share: float, window: int = 24 * 30):
    a = pd.Series(np.abs(np.asarray(pred, dtype=float)))
    thr = a.shift(1).rolling(window, min_periods=window // 3).quantile(1.0 - share)
    return (a >= thr).to_numpy()
