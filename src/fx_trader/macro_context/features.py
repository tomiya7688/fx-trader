# {
#   "責務": {"features": "前日までに確定した指数・変動・金利・ドル・商品・半導体・暗号株の日足から、取引日ごとの特徴の表を作る(すべて『日付<=取引日-1』)"},
#   "補足": [
#     "収益は対数収益の1日分、水準の特徴はその時点より前の252観測の百分位(その日を含まない過去だけ)にする",
#     "欠け(上場前など)はNaNのまま返し、学習側が訓練期間の平均で埋める",
#     "特徴は _CORE(米国の引け)・_ASIA_EU(日本・アジア・欧州の前日の引け)に分け、確定の区分を名前の接頭辞 us_ / as_ / eu_ で示す"
#   ]
# }
import numpy as np

from fx_trader.macro_context.breadth import breadth_stats, return_matrix
from fx_trader.macro_context.timing import asof_value
from fx_trader.macro_context.universe import ASIA_CLOSE, COUNTRY, EU_CLOSE

_CRYPTO_EQ = ("COIN", "MSTR", "MARA", "RIOT", "CLSK")


# {
#   "責務": {"log_ret": "終値の1観測分の対数収益(最初はNaN)"},
#   "引数": {"close": "終値"}, "戻り値": {"r": "対数収益"}
# }
def log_ret(close):
    c = np.asarray(close, dtype=float)
    return np.r_[np.nan, np.diff(np.log(np.where(c > 0, c, np.nan)))]


# {
#   "責務": {"trailing_pct": "各観測の値が、直前window観測(その観測を含まない)の中で何割の位置か(0〜1)"},
#   "引数": {"x": "値", "window": "過去の観測数", "min_obs": "最低の観測数"}, "戻り値": {"p": "百分位。足りなければNaN"}
# }
def trailing_pct(x, window: int = 252, min_obs: int = 60):
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    for i in range(min_obs, len(x)):
        h = x[max(0, i - window) : i]
        h = h[np.isfinite(h)]
        if len(h) >= min_obs and np.isfinite(x[i]):
            out[i] = (h < x[i]).mean() + 0.5 * (h == x[i]).mean()
    return out


# {
#   "責務": {"build_features": "取引日ごとの特徴の表を作る"},
#   "処理": ["各記号の収益・水準を観測日で計算する", "asof_value で取引日へ前日までの最新値として割り当てる", "個別株の散らばりと集中度を日足の収益から作る"],
#   "引数": {"panel": "記号→(日の番号, 終値)", "days": "取引日の番号"},
#   "戻り値": {"feat": "特徴名→長さlen(days)の配列(NaNあり)", "age_us": "米国の特徴の古さ(日)"}
# }
def build_features(panel, days):
    feat: dict[str, np.ndarray] = {}
    age_us = None

    def put(name, sym, series_fn):
        nonlocal age_us
        if sym not in panel:
            return
        d, c = panel[sym]
        v, age = asof_value(d, series_fn(c), days)
        feat[name] = v
        if name == "us_spx_r" and age_us is None:
            age_us = age

    def pre(sym):
        return "as_" if sym in ASIA_CLOSE else "eu_" if sym in EU_CLOSE else "us_"

    for sym, nm in (("^GSPC", "spx"), ("^IXIC", "ndx"), ("^DJI", "dji"), ("^RUT", "rut")):
        put(f"us_{nm}_r", sym, log_ret)
    put("us_rut_minus_spx", "^RUT", lambda c: log_ret(c) - _aligned(panel, "^RUT", "^GSPC"))
    for sym, nm in (
        ("^N225", "n225"),
        ("1306.T", "topix"),
        ("^HSI", "hsi"),
        ("000001.SS", "sse"),
        ("^KS11", "kospi"),
        ("^STOXX50E", "stoxx"),
        ("^FTSE", "ftse"),
        ("^GDAXI", "dax"),
    ):
        put(f"{pre(sym)}{nm}_r", sym, log_ret)
    for sym, nm in (
        ("^VIX", "vix"),
        ("^VIX9D", "vix9d"),
        ("^VVIX", "vvix"),
        ("^VXN", "vxn"),
        ("^MOVE", "move"),
        ("^SKEW", "skew"),
    ):
        put(f"us_{nm}_lvl", sym, lambda c: trailing_pct(c))
        put(f"us_{nm}_dlog", sym, log_ret)
    if "^VIX" in panel and "^VIX9D" in panel:
        d9, c9 = panel["^VIX9D"]
        d1, c1 = panel["^VIX"]
        m = np.isin(d1, d9)
        v9 = np.interp(d1, d9, c9, left=np.nan, right=np.nan)
        put("us_vix_term", "^VIX", lambda c: np.where(np.isin(d1, d9), np.log(v9 / c), np.nan))
        del m
    for sym, nm in (("^TNX", "tnx"), ("^FVX", "fvx"), ("^IRX", "irx"), ("^TYX", "tyx")):
        put(f"us_{nm}_d", sym, lambda c: np.r_[np.nan, np.diff(c)])
    if "^TNX" in panel and "^IRX" in panel:
        put(
            "us_curve_d",
            "^TNX",
            lambda c: np.r_[np.nan, np.diff(c - _aligned_level(panel, "^TNX", "^IRX"))],
        )
    for sym, nm in (
        ("DX-Y.NYB", "dxy"),
        ("GC=F", "gold"),
        ("SI=F", "silver"),
        ("CL=F", "oil"),
        ("HG=F", "copper"),
        ("ES=F", "es"),
        ("NQ=F", "nq"),
    ):
        put(f"us_{nm}_r", sym, log_ret)
    for sym in ("SMH", "SOXX", "ARKK", "XLK", "XLF", "XLE", "IBIT", "COIN", "MSTR"):
        put(f"us_{sym.lower()}_r", sym, log_ret)
    # 国別の大型株(利用者の仮説): 各株の前日の収益と、国ごとの平均。確定は現地の引け(日付<=取引日-1)
    for ccy, spec in COUNTRY.items():
        got = []
        for sym in spec["stocks"]:
            if sym in panel:
                put(f"cs_{sym}_r", sym, log_ret)
                got.append(sym)
        if got:
            feat[f"cs_{ccy}_mean_r"] = _mean_on_days(
                [(panel[s][0], log_ret(panel[s][1])) for s in got], days
            )
    # 暗号資産関連株の平均収益(日付をそろえて平均)
    cr = [(panel[s][0], log_ret(panel[s][1])) for s in _CRYPTO_EQ if s in panel]
    if cr:
        feat["us_crypto_eq_r"] = _mean_on_days(cr, days)
    # 個別株の散らばり・集中度
    bd, bm, bnames = return_matrix(panel)
    if len(bd):
        st = breadth_stats(bm, bnames)
        for nm, key in (
            ("us_top_disp", "disp"),
            ("us_top_up", "up"),
            ("us_mega_minus_rest", "mega_minus_rest"),
            ("us_top_eq", "eq"),
            ("us_top3_share", "top3_share"),
        ):
            feat[nm], _ = asof_value(bd, st[key], days)
    # 荒さには向きより動きの大きさが効くので、絶対値の特徴を別に持つ
    for nm in (
        "us_spx_r",
        "us_ndx_r",
        "us_crypto_eq_r",
        "us_smh_r",
        "us_dxy_r",
        "us_oil_r",
        "us_gold_r",
        "us_tnx_d",
        "us_mega_minus_rest",
    ):
        if nm in feat:
            feat["abs_" + nm] = np.abs(feat[nm])
    return feat, (age_us if age_us is not None else np.full(len(days), -1))


# {
#   "責務": {"_aligned": "記号Aの観測日に、記号Bの収益(同じ日付があれば)を合わせる。無い日は0"},
#   "引数": {"panel": "パネル", "a": "記号A", "b": "記号B"}, "戻り値": {"r": "Aの日付に合わせたBの対数収益"}
# }
def _aligned(panel, a, b):
    if b not in panel:
        return np.zeros(len(panel[a][0]))
    da, db = panel[a][0], panel[b][0]
    rb = log_ret(panel[b][1])
    pos = np.searchsorted(db, da)
    ok = (pos < len(db)) & (db[np.minimum(pos, len(db) - 1)] == da)
    return np.where(ok, rb[np.minimum(pos, len(db) - 1)], 0.0)


# {
#   "責務": {"_aligned_level": "記号Aの観測日に、記号Bの水準(同じ日付が無ければ直前の値)を合わせる。Bの観測が始まる前の日は未来の値を使わずnanにする"},
#   "処理": ["Aの各日について、Bの観測日がその日以前で最新の位置を求める", "位置が無い日(Bより前)はnanにする", "残りはBの水準を取る"],
#   "引数": {"panel": "パネル", "a": "記号A", "b": "記号B"}, "戻り値": {"v": "水準(Bの観測前の日はnan)"}
# }
def _aligned_level(panel, a, b):
    da, db = panel[a][0], panel[b][0]
    raw = np.searchsorted(db, da, side="right") - 1
    # 直前のBが無い日は位置が-1になる。0に丸めると、Bの先頭の値(未来の値)を使ってしまう
    level = np.full(len(da), np.nan)
    found = raw >= 0
    level[found] = np.asarray(panel[b][1], dtype=float)[raw[found]]
    return level


# {
#   "責務": {"_mean_on_days": "日付の違う収益の系列を、日の番号ごとに平均する(その日にある銘柄だけ)し、取引日へ前日までの最新値で割り当てる"},
#   "引数": {"series": "(日の番号, 収益)のリスト", "days": "取引日"}, "戻り値": {"v": "平均収益"}
# }
def _mean_on_days(series, days):
    all_d = np.unique(np.concatenate([d for d, _ in series]))
    acc = np.zeros(len(all_d))
    cnt = np.zeros(len(all_d))
    for d, r in series:
        idx = np.searchsorted(all_d, d)
        ok = np.isfinite(r)
        np.add.at(acc, idx[ok], r[ok])
        np.add.at(cnt, idx[ok], 1)
    mean = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    v, _ = asof_value(all_d, mean, days)
    return v
