# {
#   "責務": {"dataset": "パネル(5分の格子)から、1時間ごとの判断時点の特徴の表と、先の損益(bp)を作る"},
#   "補足": [
#     "判断は毎時0分。その時点までに閉じた5分足だけで特徴を作る(窓は過去だけ)",
#     "入りは判断の次の5分足の終値(約定の遅れ5分の仮定)、出は入りからH本後。遅れ1と4本の2通りを持つ",
#     "対象行は、判断の5分にGMOの約定があった行(判断時点で分かる条件)",
#     "特徴の名前は 手法_系列_窓 の形。数百本あり、探索で試した特徴数として数える"
#   ]
# }
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.discovery.panel import BIN_MS, SYMBOLS, T0_MS

WINDOWS = (1, 2, 3, 6, 12, 24, 48, 96, 288, 864)
HORIZONS = (12, 48)
DELAYS = (1, 4)
_DAY_SHIFT_MS = 2 * 3_600_000


# {
#   "責務": {"Dataset": "探索用の表。行は(銘柄,判断時点)"},
#   "フィールド": {
#     "X": "特徴(行×特徴, float32、欠けはNaN)", "names": "特徴名", "sym": "銘柄の番号", "idx": "5分の格子の番号",
#     "ts_ms": "判断時点(UTCミリ秒)", "day": "取引日の番号(日本時間7:00境)",
#     "y": "先の損益の辞書 {(H,d): bp(買いの総損益。費用前)}"
#   }
# }
@dataclass
class Dataset:
    X: np.ndarray
    names: list
    sym: np.ndarray
    idx: np.ndarray
    ts_ms: np.ndarray
    day: np.ndarray
    y: dict


def _roll(s: pd.Series, w: int, how: str) -> np.ndarray:
    r = s.rolling(w, min_periods=max(1, int(w * 0.8)))
    return getattr(r, how)().to_numpy(dtype=np.float64)


# {
#   "責務": {"_symbol_features": "1銘柄の特徴を、5分の全格子で計算して辞書にする(後で判断時点だけ取り出す)"},
#   "引数": {"pan": "パネル", "si": "銘柄の番号"},
#   "戻り値": {"feats": "dict 名前→配列(格子の長さ)", "close": "穴埋めしたGMO終値"}
# }
def _symbol_features(pan: dict, si: int, tag: str) -> tuple[dict, np.ndarray]:
    gc = pd.Series(pan["gmo_close"][si]).ffill()
    lg = np.log(gc)
    r_g = lg.diff().fillna(0.0) * 1e4
    bc = pd.Series(pan["bn_close"][si])
    r_b = np.log(bc).diff() * 1e4  # 前の足が無い所はNaN。ffillしない(欠けは欠け)
    stale = (pan["gmo_n"][si] == 0).astype(float)
    rng = (
        pd.Series(np.where(gc > 0, (pan["gmo_high"][si] - pan["gmo_low"][si]) / gc, np.nan)).fillna(
            0
        )
        * 1e4
    )
    vol = pd.Series(np.log1p(np.nan_to_num(pan["gmo_vol"][si])))
    q = pan["bn_qvol"][si]
    logq = pd.Series(np.log1p(q))
    logtr = pd.Series(np.log1p(pan["bn_trades"][si]))
    taker = pd.Series((2 * pan["bn_taker_q"][si] - q) / np.where(q > 0, q, np.nan))
    gap = r_b - r_g  # BinanceとGMOの5分の動きの差(先行遅行の素)
    ab = r_g.abs()
    feats = {}
    cl = lg * 1e4
    for w in WINDOWS:
        feats[f"{tag}_rg_sum_{w}"] = _roll(r_g, w, "sum")
        feats[f"{tag}_rb_sum_{w}"] = _roll(r_b, w, "sum")
        if w >= 3:
            feats[f"{tag}_rg_std_{w}"] = _roll(r_g, w, "std")
            feats[f"{tag}_rb_std_{w}"] = _roll(r_b, w, "std")
            hi, lo = _roll(cl, w, "max"), _roll(cl, w, "min")
            feats[f"{tag}_pos_{w}"] = (cl.to_numpy() - lo) / np.where(hi > lo, hi - lo, np.nan)
            feats[f"{tag}_dd_{w}"] = cl.to_numpy() - hi
            feats[f"{tag}_up_{w}"] = cl.to_numpy() - lo
        if w >= 12:
            feats[f"{tag}_skew_{w}"] = _roll(r_g, w, "skew")
            feats[f"{tag}_kurt_{w}"] = _roll(r_g, w, "kurt")
        for nm, sr in (
            ("ab", ab),
            ("rng", rng),
            ("lvol", vol),
            ("lq", logq),
            ("ltr", logtr),
            ("tk", taker),
            ("stale", pd.Series(stale)),
            ("gap", gap),
        ):
            m = _roll(sr, w, "mean")
            feats[f"{tag}_{nm}_mean_{w}"] = m
            if w <= 96:
                long = _roll(sr, 864, "mean")
                feats[f"{tag}_{nm}_rel_{w}"] = (
                    m - long
                    if nm in ("tk", "gap", "stale")
                    else m / np.where(long != 0, long, np.nan)
                )
    feats[f"{tag}_rg_last"] = r_g.to_numpy()
    return feats, gc.to_numpy()


# {
#   "責務": {"_calendar": "時刻とイベントの特徴(予定は事前に分かるので、将来の予定までの時間も使える)"},
#   "引数": {"ts_ms": "判断時点", "root": "根"},
#   "戻り値": {"feats": "dict"}
# }
def _calendar(ts_ms: np.ndarray, root: Path) -> dict:
    h = ((ts_ms // 3_600_000) % 24).astype(float)
    dow = (((ts_ms // 86_400_000) + 4) % 7).astype(float)  # 0=月曜
    jst_h = (h + 9) % 24
    f = {
        "cal_hour_sin": np.sin(2 * np.pi * h / 24),
        "cal_hour_cos": np.cos(2 * np.pi * h / 24),
        "cal_dow": dow,
        "cal_weekend": (dow >= 5).astype(float),
        "cal_jst_hour": jst_h,
        "cal_since_funding_h": h % 8,
        "cal_jst_open_h": (jst_h - 7) % 24,
    }
    dt = pd.to_datetime(ts_ms, unit="ms")
    f["cal_dom"] = dt.day.to_numpy().astype(float)
    f["cal_month_end"] = (dt.days_in_month.to_numpy() - dt.day.to_numpy()).astype(float)
    with closing(sqlite3.connect(f"file:{root}/data/external.sqlite3?mode=ro", uri=True)) as c:
        ev = pd.DataFrame(
            c.execute("select kind, ts_ms from events order by ts_ms").fetchall(),
            columns=["kind", "ts"],
        )
    for kind, g in ev.groupby("kind"):
        t = np.sort(g["ts"].to_numpy())
        k = np.searchsorted(t, ts_ms, side="right")
        prev = np.where(k > 0, ts_ms - t[np.maximum(k - 1, 0)], np.nan) / 3.6e6
        nxt = np.where(k < len(t), t[np.minimum(k, len(t) - 1)] - ts_ms, np.nan) / 3.6e6
        f[f"cal_ev_{kind}_since_h"] = np.minimum(prev, 400)
        f[f"cal_ev_{kind}_until_h"] = np.minimum(nxt, 400)
    return f


# {
#   "責務": {"_daily_external": "日足の外部系列(fng、ステーブルコイン供給、coinbase、ECB為替)を、確定の翌日のUTC0時から使える形にする"},
#   "引数": {"ts_ms": "判断時点", "root": "根"},
#   "戻り値": {"feats": "dict"}
# }
def _daily_external(ts_ms: np.ndarray, root: Path) -> dict:
    with closing(sqlite3.connect(f"file:{root}/data/external.sqlite3?mode=ro", uri=True)) as c:
        s = pd.DataFrame(
            c.execute("select source, series_id, date, value from series").fetchall(),
            columns=["src", "sid", "date", "v"],
        )
    f = {}
    day_ms = (ts_ms // 86_400_000) * 86_400_000
    for (src, sid), g in s.groupby(["src", "sid"]):
        if sid in ("ECB_DFR", "ECB_MLF", "ECB_MRO"):
            continue
        g = g.sort_values("date")
        t = (
            pd.to_datetime(g["date"]).to_numpy().astype("datetime64[ms]").astype(np.int64)
            + 2 * 86_400_000
        )  # 当日値は翌々日0時から(安全側)
        v = g["v"].to_numpy(dtype=float)
        k = np.searchsorted(t, day_ms, side="right") - 1
        ok = k >= 0
        cur = np.where(ok, v[np.maximum(k, 0)], np.nan)
        prv = np.where(k >= 1, v[np.maximum(k - 1, 0)], np.nan)
        prv7 = np.where(k >= 7, v[np.maximum(k - 7, 0)], np.nan)
        base = f"ext_{src}_{sid}"
        if sid.endswith("volume") or sid == "stablecoin_total_usd":
            with np.errstate(all="ignore"):
                f[f"{base}_chg1"] = np.log(cur / prv)
                f[f"{base}_chg7"] = np.log(cur / prv7)
        elif src == "fng":
            f[f"{base}_lvl"] = cur
            f[f"{base}_chg1"] = cur - prv
            f[f"{base}_chg7"] = cur - prv7
        else:
            with np.errstate(all="ignore"):
                f[f"{base}_ret1"] = np.log(cur / prv)
                f[f"{base}_ret7"] = np.log(cur / prv7)
    return f


# {
#   "責務": {"build_dataset": "パネルから、探索用の表(Dataset)を作る"},
#   "引数": {"pan": "パネル", "root": "根", "step": "判断の間隔(5分の本数。12=毎時)"},
#   "戻り値": {"ds": "Dataset"}
# }
def build_dataset(pan: dict, root: Path, step: int = 12) -> Dataset:
    nb = pan["gmo_close"].shape[1]
    per = []
    closes = []
    for si, s in enumerate(SYMBOLS):
        f, gc = _symbol_features(pan, si, s)
        per.append(f)
        closes.append(gc)
    # 市場全体と、他銘柄の特徴(銘柄をまたぐ依存の素)
    rg = {w: np.vstack([per[i][f"{SYMBOLS[i]}_rg_sum_{w}"] for i in range(4)]) for w in WINDOWS}
    ab = {w: np.vstack([per[i][f"{SYMBOLS[i]}_ab_mean_{w}"] for i in range(4)]) for w in WINDOWS}
    gidx_all = np.arange(0, nb - max(HORIZONS) - 10, step)
    rows = []
    for si, s in enumerate(SYMBOLS):
        gidx = gidx_all
        ok = (pan["gmo_n"][si][gidx] > 0) & (gidx > max(WINDOWS))
        # 入り・出の価格が両方とも実在(穴埋めでない)の銘柄・時期だけ。穴だらけの期間は除く
        gidx = gidx[ok]
        f = {k: v[gidx] for k, v in per[si].items()}
        for w in WINDOWS:
            mk = np.nanmean(rg[w][:, gidx], axis=0)
            f[f"mkt_rg_sum_{w}"] = mk
            f[f"mkt_rel_rg_{w}"] = rg[w][si, gidx] - mk
            f[f"mkt_ab_mean_{w}"] = np.nanmean(ab[w][:, gidx], axis=0)
            for oi, o in enumerate(SYMBOLS):
                if oi != si:
                    f[f"x{o}_rg_sum_{w}"] = rg[w][oi, gidx]
        for oi, o in enumerate(SYMBOLS):
            if oi != si:
                for nm in ("tk_mean_12", "tk_mean_96", "gap_mean_12", "rb_sum_12", "lq_rel_12"):
                    f[f"x{o}_{nm}"] = per[oi][f"{o}_{nm}"][gidx]
        # 自分の名前の特徴は、銘柄をまたいで同じ名前にそろえる(接頭辞を own に)
        f = {
            (k.replace(f"{s}_", "own_", 1) if k.startswith(f"{s}_") else k): v for k, v in f.items()
        }
        # 他銘柄の特徴名は、銘柄の入れ替えでそろわないので、x+序数に直す
        g = {}
        for k, v in f.items():
            if k.startswith("x") and k[1:4] in SYMBOLS or (k.startswith("x") and k[1:4] == "SOL"):
                o = k[1:4] if k[1:4] in SYMBOLS else k[1:4]
                g["xo%s" % ((SYMBOLS.index(o) - si) % 4) + k[4:]] = v
            else:
                g[k] = v
        ts = T0_MS + gidx.astype(np.int64) * BIN_MS + BIN_MS  # 5分足の終わり
        g.update(_calendar(ts, root))
        g.update(_daily_external(ts, root))
        g.update(extra_features(ts, s, root))
        c = closes[si]
        y = {}
        for H in HORIZONS:
            for d in DELAYS:
                e, x = gidx + d, gidx + d + H
                with np.errstate(all="ignore"):
                    y[(H, d)] = np.log(c[x] / c[e]) * 1e4
        rows.append((si, gidx, ts, g, y))
    names = None
    Xs, sym, idx, tss, ys = [], [], [], [], {k: [] for k in rows[0][4]}
    for si, gidx, ts, g, y in rows:
        if names is None:
            names = sorted(g)
        Xs.append(
            np.column_stack([g.get(n, np.full(len(gidx), np.nan)) for n in names]).astype(
                np.float32
            )
        )
        sym.append(np.full(len(gidx), si))
        idx.append(gidx)
        tss.append(ts)
        for k in ys:
            ys[k].append(y[k])
    X = np.vstack(Xs)
    ts = np.concatenate(tss)
    order = np.argsort(ts, kind="stable")
    X, sym, idx, ts = X[order], np.concatenate(sym)[order], np.concatenate(idx)[order], ts[order]
    return Dataset(
        X,
        names,
        sym,
        idx,
        ts,
        (ts + _DAY_SHIFT_MS) // 86_400_000,
        {k: np.concatenate(v)[order] for k, v in ys.items()},
    )


# {
#   "責務": {"extra_features": "追加で集めたデータ(Binance先物の資金調達率・建玉・ロング/ショート比・プレミアム、オンチェーンの日次)を、判断時点で既知の値に直す"},
#   "引数": {"ts_ms": "判断時点", "sym": "銘柄名(BTC等)", "root": "根"},
#   "戻り値": {"feats": "dict 名前→配列"},
#   "補足": ["時間足の値は、その時間の終わりまで待って使う(1時間の足の開始時刻+1時間 <= 判断時点)", "日次は翌々日0時から使う(確定の遅れを安全側に取る)"]
# }
def extra_features(ts_ms: np.ndarray, sym: str, root: Path) -> dict:
    f = {}
    path = root / "data" / "discovery" / "extra.sqlite3"
    if not path.exists():
        return f
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as c:
        fu = pd.DataFrame(
            c.execute(
                "select ts_ms, rate from funding where sym=? order by ts_ms", (sym,)
            ).fetchall(),
            columns=["t", "v"],
        )
        pr = pd.DataFrame(
            c.execute(
                "select ts_ms, c from premium_1h where sym=? order by ts_ms", (sym,)
            ).fetchall(),
            columns=["t", "v"],
        )
        me = pd.DataFrame(
            c.execute(
                "select ts_ms, oi_val, top_cnt_ls, top_pos_ls, glob_ls, taker_ls from metrics_1h where sym=? order by ts_ms",
                (sym,),
            ).fetchall(),
            columns=["t", "oi", "tcl", "tpl", "gl", "tk"],
        )
        cm = pd.DataFrame(
            c.execute(
                "select metric, date, v from cm_daily where asset=?",
                ("btc" if sym == "BTC" else "eth" if sym == "ETH" else "none",),
            ).fetchall(),
            columns=["m", "d", "v"],
        )
        bc = pd.DataFrame(
            c.execute("select chart, date, v from bc_daily where date>='2020-01-01'").fetchall(),
            columns=["m", "d", "v"],
        )

    def asof(t, v, lag_ms):
        k = np.searchsorted(t + lag_ms, ts_ms, side="right") - 1
        return np.where(k >= 0, v[np.maximum(k, 0)], np.nan)

    if len(fu):
        t, v = fu["t"].to_numpy(), fu["v"].to_numpy(float)
        f["x2_funding"] = asof(t, v, 0)
        f["x2_funding_ma3"] = asof(t, pd.Series(v).rolling(3).mean().to_numpy(), 0)
    if len(pr):
        t, v = pr["t"].to_numpy(), pr["v"].to_numpy(float)
        f["x2_premium"] = asof(t, v, 3_600_000)
        f["x2_premium_ma24"] = asof(t, pd.Series(v).rolling(24).mean().to_numpy(), 3_600_000)
    if len(me):
        t = me["t"].to_numpy()
        for col in ("oi", "tcl", "tpl", "gl", "tk"):
            v = me[col].to_numpy(float)
            f[f"x2_{col}"] = asof(t, v, 3_600_000)
            sv = pd.Series(v)
            f[f"x2_{col}_rel168"] = asof(
                t, (sv - sv.rolling(168, min_periods=100).mean()).to_numpy(), 3_600_000
            )  # 水準の変化に直した版
        oi = me["oi"].to_numpy(float)
        with np.errstate(all="ignore"):
            f["x2_oi_chg24"] = asof(t, np.log(oi / np.r_[np.full(24, np.nan), oi[:-24]]), 3_600_000)
            f["x2_oi_chg6"] = asof(t, np.log(oi / np.r_[np.full(6, np.nan), oi[:-6]]), 3_600_000)
    day_ms = (ts_ms // 86_400_000) * 86_400_000
    for df, tag in ((cm, "cm"), (bc, "bc")):
        for m, g in df.groupby("m"):
            g = g.sort_values("d")
            t = (
                pd.to_datetime(g["d"]).to_numpy().astype("datetime64[ms]").astype(np.int64)
                + 2 * 86_400_000
            )
            v = g["v"].to_numpy(float)
            k = np.searchsorted(t, day_ms, side="right") - 1
            cur = np.where(k >= 0, v[np.maximum(k, 0)], np.nan)
            p7 = np.where(k >= 7, v[np.maximum(k - 7, 0)], np.nan)
            with np.errstate(all="ignore"):
                f[f"x2_{tag}_{m}_chg7"] = (
                    np.log((cur + 1e-9) / (p7 + 1e-9)) if (v > 0).all() else cur - p7
                )
    return f
