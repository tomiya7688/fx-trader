# ruff: noqa: E501
"""第2弾: 新しく集めた時間足・日足(Binance先物の資金調達・プレミアム、Deribit DVOL、Coinbase/Bitstampの価格差、ステーブル、イベント日程)から、
GMOの1分足で費用込みの流れを作る(2021-05〜。外部の系列が始まる日から合図が出る)。

使い方: nice -n 10 .venv/bin/python scripts/research/newc_slow_run.py [fund prem dvol cb stable cal ...]
費用: 1往復=実測スプレッド+片道手数料x2(BTC2.7・ETH5.7・XRP4.1・SOL11.1・DOGE8.1bp)。入りは合図の1分後の終値。
出力: results/streams/newC_<族>.csv.gz (day,stream,group,pnl_bp,trades)
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.new_methods import daily_stream, hold_trades

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "streams"
SMALL = ROOT / "data" / "newC" / "small"
DB = ROOT / "data" / "fx_trader.sqlite3"
EXT = ROOT / "data" / "external.sqlite3"
T0 = 1619827200000  # 2021-05-01 00:00 UTC。BTC・ETH・XRPのGMO1分足が揃う(SOL・DOGEは2023-08から)
MIN = 60_000
HOUR = 3_600_000
COST = {"BTC": 2.7, "ETH": 5.7, "XRP": 4.1, "SOL": 11.1, "DOGE": 8.1}
CRYPTO = ["BTC", "ETH", "XRP", "SOL", "DOGE"]
GMO = {"BTC": "BTC_JPY", "ETH": "ETH_JPY", "XRP": "XRP", "SOL": "SOL", "DOGE": "DOGE"}
BIN = {a: f"{a}USDT" for a in CRYPTO}


# {
#   "責務": {"load_close": "GMOの1分足の終値を、T0からの1分格子に載せ、欠けは前の値で埋める"},
#   "戻り値": {"close": "資産ごとの終値配列の辞書", "n": "格子の長さ"}
# }
def load_close():
    end = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
    n = (end - T0) // MIN
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    out = {}
    for a, s in GMO.items():
        df = pd.read_sql_query(
            "select start_ms ts, cast(close as real) c from bars where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade' and start_ms>=?",
            con,
            params=(s, T0),
        )
        arr = np.full(n, np.nan)
        i = (df["ts"].to_numpy() - T0) // MIN
        ok = (i >= 0) & (i < n)
        arr[i[ok]] = df["c"].to_numpy(dtype=float)[ok]
        out[a] = pd.Series(arr).ffill().to_numpy()
    con.close()
    return out, n


# {
#   "責務": {"run_signal": "合図の時刻(ms)と向き(+1/-1/0)から、保有holdの取引を作り、費用を引いた日ごとの流れにして追加する"},
#   "引数": {"rows": "出力", "close": "終値配列", "tau": "合図が分かる時刻ms", "sig": "向き", "hold": "保有分", "asset": "資産", "name": "名前", "group": "仲間", "delay": "入りまでの分(既定1)"}
# }
def run_signal(rows, close, tau, sig, hold, asset, name, group, delay=1):
    tau = np.asarray(tau, dtype=np.int64)
    sig = np.asarray(sig, dtype=float)
    m = (sig != 0) & (tau >= T0)
    if m.sum() < 5:
        return
    idx = (tau[m] - T0) // MIN
    o = np.argsort(idx, kind="stable")
    ent, ret = hold_trades(close, idx[o], sig[m][o], hold, delay)
    if len(ent):
        rows.append(daily_stream(T0 + ent * MIN, ret, COST[asset], name, group))


# {
#   "責務": {"zscore": "直前w個(自分を含まない)の平均・標準偏差でのz値(未来を使わない)"},
#   "引数": {"x": "系列", "w": "窓"},
#   "戻り値": {"z": "z値の配列(窓が足りない所はNaN)"}
# }
def zscore(x, w: int, minp: int | None = None) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    mu = s.rolling(w, min_periods=minp or w // 2).mean().shift(1)
    sd = s.rolling(w, min_periods=minp or w // 2).std().shift(1)
    return ((s - mu) / sd.replace(0, np.nan)).to_numpy()


def _modes(z, th):
    """z>thで+1、z<-thで-1。"""
    return np.where(z > th, 1.0, np.where(z < -th, -1.0, 0.0))


def fam_fund(close, rows):
    """Binance先物の資金調達率(8時間)の偏り: 直近90回のzが極端なら、決済の直後から保有(逆張り=混んだ側の反対、順張りは同じ側)。"""
    for a in CRYPTO:
        f = pd.read_csv(SMALL / f"binance_funding_{BIN[a]}.csv.gz").sort_values("calc_time")
        r = f["last_funding_rate"].to_numpy(dtype=float)
        tau = f["calc_time"].to_numpy(dtype=np.int64)
        z = zscore(r, 90, 30)
        for th in (1.0, 2.0):
            s = _modes(z, th)
            for hold in (60, 240, 480):
                for mode, sg in (("contra", -1.0), ("trend", 1.0)):
                    run_signal(
                        rows,
                        close[a],
                        tau,
                        s * sg,
                        hold,
                        a,
                        f"fund_{a}_z{th:g}_{mode}_h{hold}",
                        f"fund_{a}",
                    )
        # 決済の1時間前から90分(資金調達の支払いを避ける・取る動き): 直前の率の符号の逆/同じ向き
        sgn = np.sign(r)
        pos = np.abs(r) > np.nanpercentile(np.abs(r), 70)
        for mode, sg in (("contra", -1.0), ("trend", 1.0)):
            run_signal(
                rows,
                close[a],
                tau - 60 * MIN,
                np.where(pos, sgn * sg, 0.0),
                90,
                a,
                f"fundwin_{a}_{mode}",
                f"fund_{a}",
                delay=1,
            )


def fam_prem(close, rows):
    """Binanceのプレミアム指数(先物-指数の乖離、1時間足)の偏り: 直近168時間のzが極端なら、足の終わりから保有。"""
    for a in CRYPTO:
        f = pd.read_csv(SMALL / f"binance_premium_{BIN[a]}.csv.gz")
        f = f[f["open_time"] > 1.6e12].sort_values("open_time")
        x = f["close"].to_numpy(dtype=float)
        tau = f["open_time"].to_numpy(dtype=np.int64) + HOUR
        z = zscore(x, 168, 48)
        for th in (1.5, 2.5):
            s = _modes(z, th)
            for hold in (60, 240):
                for mode, sg in (("contra", -1.0), ("trend", 1.0)):
                    run_signal(
                        rows,
                        close[a],
                        tau,
                        s * sg,
                        hold,
                        a,
                        f"prem_{a}_z{th:g}_{mode}_h{hold}",
                        f"prem_{a}",
                    )


def fam_dvol(close, rows):
    """Deribit DVOL(暗黙変動): (1) 3時間の変化のz(上昇は下落の合図/順張り)、(2) 暗黙-実現の差のzで、直近4時間の動きを逆張り/順張り(ボラ売りが有利な局面=行き過ぎは戻る)。"""
    for cur in ("BTC", "ETH"):
        d = pd.read_csv(SMALL / f"deribit_dvol_{cur}_1h.csv.gz").sort_values("ts_ms")
        d = d[d["ts_ms"] >= T0 - 30 * 86400000].reset_index(drop=True)
        tau = d["ts_ms"].to_numpy(dtype=np.int64) + HOUR
        iv = d["c"].to_numpy(dtype=float)
        ch = np.r_[np.full(3, np.nan), np.diff(np.log(iv), 3)]
        z1 = zscore(ch, 720, 240)
        # 実現変動(BTCの1分足から1時間ごとの前24時間の年率化標準偏差、%)
        c_b = close["BTC" if cur == "BTC" else "ETH"]
        tgrid = (tau - T0) // MIN
        rv = np.full(len(tau), np.nan)
        lr = np.diff(np.log(c_b), prepend=np.nan)
        sq = np.nan_to_num(lr * lr)
        cs = np.cumsum(sq)
        for k, ti in enumerate(tgrid):
            if ti >= 1440 and ti < len(cs):
                rv[k] = np.sqrt((cs[ti] - cs[ti - 1440]) / 1440 * 525600) * 100
        spread = iv - rv
        z2 = zscore(spread, 720, 240)
        # 直前4時間の動き(bp)
        r4 = np.full(len(tau), np.nan)
        for k, ti in enumerate(tgrid):
            if ti >= 240 and ti < len(c_b):
                r4[k] = (c_b[ti] / c_b[ti - 240] - 1) * 1e4
        for a in CRYPTO:
            for th in (1.5, 2.5):
                s1 = _modes(z1, th)
                for hold in (60, 240):
                    for mode, sg in (("contra", -1.0), ("trend", 1.0)):
                        run_signal(
                            rows,
                            close[a],
                            tau,
                            s1 * sg,
                            hold,
                            a,
                            f"dvolchg_{cur}_{a}_z{th:g}_{mode}_h{hold}",
                            f"dvol_{a}",
                        )
            rich = z2 > 1.0  # 暗黙が実現より高い=ボラ売りが有利な局面
            cheap = z2 < -1.0
            big = np.abs(r4) > 60
            for hold in (120, 240):
                fade = np.where(rich & big, -np.sign(r4), 0.0)
                follow = np.where(cheap & big, np.sign(r4), 0.0)
                run_signal(
                    rows,
                    close[a],
                    tau,
                    fade,
                    hold,
                    a,
                    f"dvolrich_fade_{cur}_{a}_h{hold}",
                    f"dvol_{a}",
                )
                run_signal(
                    rows,
                    close[a],
                    tau,
                    follow,
                    hold,
                    a,
                    f"dvolcheap_follow_{cur}_{a}_h{hold}",
                    f"dvol_{a}",
                )
                run_signal(
                    rows,
                    close[a],
                    tau,
                    np.where(big & ~rich, -np.sign(r4), 0.0),
                    hold,
                    a,
                    f"dvolnotrich_fade_{cur}_{a}_h{hold}",
                    f"dvol_{a}",
                )


def fam_cb(close, rows):
    """Coinbase・Bitstampと、Binance現物の価格差(米国の需要): 時間足の差の直近168時間のz。プレミアムは買い、ディスカウントは売り(順張り)と、その逆(逆張り)。"""
    con = sqlite3.connect(f"file:{ROOT / 'data' / 'binance.sqlite3'}?mode=ro", uri=True)
    for a, venues in (
        ("BTC", ("coinbase_BTC-USD", "bitstamp_btcusd")),
        ("ETH", ("coinbase_ETH-USD", "bitstamp_ethusd")),
        ("XRP", ("bitstamp_xrpusd",)),
    ):
        b = pd.read_sql_query(
            "select ts_ms, close c from spot_klines_1m where symbol=? and ts_ms>=? and ts_ms%3600000=3540000",
            con,
            params=(BIN[a], T0 - 20 * 86400000),
        )
        b = b.set_index((b["ts_ms"] // HOUR) * HOUR)["c"]
        for v in venues:
            p = SMALL / f"{v}_1h.csv.gz"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            if "ts" in df:
                t, c = df["ts"] * 1000, df["close"]
            else:
                t, c = df["timestamp"] * 1000, df["close"]
            x = pd.Series(c.to_numpy(dtype=float), index=(t // HOUR * HOUR).to_numpy())
            j = pd.concat([x.rename("v"), b.rename("b")], axis=1).dropna()
            prem = (np.log(j["v"]) - np.log(j["b"])) * 1e4
            z = zscore(prem.to_numpy(), 168, 48)
            tau = j.index.to_numpy(dtype=np.int64) + HOUR
            for th in (1.5, 2.5):
                s = _modes(z, th)
                for hold in (60, 240):
                    for mode, sg in (("trend", 1.0), ("contra", -1.0)):
                        run_signal(
                            rows,
                            close[a],
                            tau,
                            s * sg,
                            hold,
                            a,
                            f"cbprem_{v.split('_')[0]}_{a}_z{th:g}_{mode}_h{hold}",
                            f"cbprem_{a}",
                        )
            # 時間の変化(差の3時間変化)
            ch = prem.diff(3).to_numpy()
            zc = zscore(ch, 168, 48)
            for hold in (60, 240):
                run_signal(
                    rows,
                    close[a],
                    tau,
                    _modes(zc, 2.0),
                    hold,
                    a,
                    f"cbpremchg_{v.split('_')[0]}_{a}_trend_h{hold}",
                    f"cbprem_{a}",
                )
    con.close()


def fam_stable(close, rows):
    """ステーブルコインのドル乖離と供給(DefiLlama): USDT/USDC/DAIの価格の1日のz(下振れは危機=売り/逆張り)と、USDT供給の7日増加(増加は買い)。日の取引(24時間)。"""
    for nm in ("USDT", "USDC", "DAI"):
        p = SMALL / f"llama_price_{nm}.csv.gz"
        if not p.exists():
            continue
        df = pd.read_csv(p).sort_values("timestamp")
        px = df["price"].to_numpy(dtype=float)
        tau = df["timestamp"].to_numpy(dtype=np.int64) * 1000 + 10 * MIN
        z = zscore(px - 1.0, 90, 30)
        for a in CRYPTO:
            for th in (1.5, 2.5):
                s = _modes(z, th)
                for mode, sg in (("premium_buy", 1.0), ("premium_sell", -1.0)):
                    run_signal(
                        rows,
                        close[a],
                        tau,
                        s * sg,
                        1440,
                        a,
                        f"stable_{nm}dev_{a}_z{th:g}_{mode}",
                        f"stable_{a}",
                    )
    for nm in ("USDT", "USDC"):
        p = SMALL / f"llama_supply_{nm}.csv.gz"
        if not p.exists():
            continue
        df = pd.read_csv(p).sort_values("date")
        c = df["circ"].to_numpy(dtype=float)
        g7 = np.r_[np.full(7, np.nan), c[7:] / c[:-7] - 1]
        tau = df["date"].to_numpy(dtype=np.int64) * 1000 + 10 * MIN
        z = zscore(g7, 180, 60)
        for a in CRYPTO:
            for th in (1.0, 2.0):
                s = _modes(z, th)
                for mode, sg in (("grow_buy", 1.0), ("grow_sell", -1.0)):
                    run_signal(
                        rows,
                        close[a],
                        tau,
                        s * sg,
                        1440,
                        a,
                        f"stable_{nm}supply_{a}_z{th:g}_{mode}",
                        f"stable_{a}",
                    )


def fam_cal(close, rows):
    """カレンダー: 米CPI・雇用統計・FOMCの前後と、Binance資金調達の決済・Deribit満期(毎週金曜8時UTC)の前後。前: 発表の2時間前から5分前まで。後: 発表5分後から2時間(最初の5分の向きに順張り/逆張り)。"""
    con = sqlite3.connect(f"file:{EXT}?mode=ro", uri=True)
    ev = pd.read_sql_query("select kind, ts_ms from events where ts_ms>=?", con, params=(T0,))
    con.close()
    ev = ev[ev["ts_ms"] < 1.7918e12]  # 2026-11末まで
    ev_sets = {
        k: g["ts_ms"].to_numpy(dtype=np.int64)
        for k, g in ev.groupby("kind")
        if k in ("us_cpi", "nfp", "fomc", "boj")
    }
    days = pd.date_range("2021-05-07", "2026-11-27", freq="W-FRI", tz="UTC")
    ev_sets["opt_expiry"] = np.asarray(
        (days + pd.Timedelta(hours=8)).tz_localize(None).astype("datetime64[ms]").astype("int64"),
        dtype=np.int64,
    )
    for k, t in ev_sets.items():
        for a in CRYPTO:
            c = close[a]
            for pre_h in (60, 120, 240):
                for sg, nm in ((1.0, "long"), (-1.0, "short")):
                    # 前: 発表の120分前の1分後に入り、115分保有=発表の5分前に出る
                    run_signal(
                        rows,
                        c,
                        t - pre_h * MIN,
                        np.full(len(t), sg),
                        pre_h - 5,
                        a,
                        f"cal_{k}_{a}_pre{pre_h}_{nm}",
                        f"cal_{k}",
                    )
            # 後: 発表から5分の動きの向き
            i0 = (t - T0) // MIN
            ok = (i0 >= 0) & (i0 + 5 < len(c))
            r5 = np.where(
                ok, c[np.clip(i0 + 5, 0, len(c) - 1)] / c[np.clip(i0, 0, len(c) - 1)] - 1, 0.0
            )
            sgn = np.sign(r5) * (np.abs(r5) * 1e4 > 3)
            for mode, sg in (("follow", 1.0), ("fade", -1.0)):
                run_signal(
                    rows, c, t + 5 * MIN, sgn * sg, 115, a, f"cal_{k}_{a}_post_{mode}", f"cal_{k}"
                )


# {
#   "責務": {"load_fx": "円クロス4本(米ドル円・ユーロ円・ポンド円・豪ドル円)のFXCM1分足の中値を、T0からの1分格子に載せる。費用はGMO外貨の売買差の中央値(bp)の往復"},
#   "副作用": {"COST": "外貨の費用を追加する"},
#   "戻り値": {"close": "通貨ごとの終値配列"}
# }
def load_fx(n: int):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    out = {}
    for sym in ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"):
        q = pd.read_sql_query(
            "select start_ms ts, price_type p, cast(close as real) c from bars where source='fxcm' and symbol=? and timeframe='1m' and start_ms>=?",
            con,
            params=(sym, T0),
        )
        a = q[q.p == "ask"].set_index("ts")["c"]
        b = q[q.p == "bid"].set_index("ts")["c"]
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        arr = np.full(n, np.nan)
        i = (j.index.to_numpy() - T0) // MIN
        ok = (i >= 0) & (i < n)
        arr[i[ok]] = ((j["a"] + j["b"]) / 2).to_numpy()[ok]
        out[sym] = pd.Series(arr).ffill().to_numpy()
        g = pd.read_sql_query(
            "select price_type p, start_ms ts, cast(close as real) c from bars where source='gmo_fx' and symbol=? and timeframe='1m' and start_ms>=?",
            con,
            params=(sym, 1698796800000),
        )
        ga = g[g.p == "ask"].set_index("ts")["c"]
        gb = g[g.p == "bid"].set_index("ts")["c"]
        jj = pd.concat([ga.rename("a"), gb.rename("b")], axis=1).dropna()
        COST[sym] = float(np.median((jj["a"] - jj["b"]) / ((jj["a"] + jj["b"]) / 2)) * 1e4)
    con.close()
    return out


def fam_macro(close, rows):
    """米財務省の利回り曲線(2年・10年・10年-2年の1日の変化)とTGA残高の5日の変化で、翌日(24時間)の円クロス・暗号の向きを決める(順張り・逆張り)。翌日の0:05UTCに入る(公表は前日の夕方のNY時間)。"""
    y = pd.read_csv(SMALL / "ust_yield_curve.csv.gz")
    y["d"] = pd.to_datetime(y["Date"], format="%m/%d/%Y")
    y = y.sort_values("d").drop_duplicates("d").reset_index(drop=True)
    tau = (
        y["d"].astype("datetime64[ms]").astype("int64").to_numpy(dtype=np.int64)
        + 86400000
        + 5 * MIN
    )
    feats = {
        "y2": y["2 Yr"].diff().to_numpy(),
        "y10": y["10 Yr"].diff().to_numpy(),
        "curve": (y["10 Yr"] - y["2 Yr"]).diff().to_numpy(),
    }
    t = pd.read_csv(SMALL / "ust_tga_balance.csv.gz")
    t = t[
        t["account_type"].str.contains("Opening Balance", na=False)
        & t["account_type"].str.contains("TGA", na=False)
    ]
    t = (
        t.assign(
            d=pd.to_datetime(t["record_date"]),
            v=pd.to_numeric(t["open_today_bal"], errors="coerce"),
        )
        .dropna(subset=["v"])
        .sort_values("d")
        .drop_duplicates("d")
    )
    ttau = (
        t["d"].astype("datetime64[ms]").astype("int64").to_numpy(dtype=np.int64)
        + 86400000
        + 5 * MIN
    )
    tga5 = (t["v"].pct_change(5)).to_numpy()
    fx = load_fx(len(close["BTC"]))
    close = {**close, **fx}
    assets = list(COST)
    for a in assets:
        for fn, f in feats.items():
            z = zscore(f, 120, 40)
            for th in (1.0, 2.0):
                s = _modes(z, th)
                for mode, sg in (("follow", 1.0), ("fade", -1.0)):
                    run_signal(
                        rows,
                        close[a],
                        tau,
                        s * sg,
                        1440,
                        a,
                        f"macro_{fn}_{a}_z{th:g}_{mode}",
                        f"macro_{fn}",
                    )
        z = zscore(tga5, 120, 40)
        for th in (1.0, 2.0):
            s = _modes(z, th)
            for mode, sg in (("drain_short", -1.0), ("drain_long", 1.0)):
                run_signal(
                    rows,
                    close[a],
                    ttau,
                    s * sg,
                    1440,
                    a,
                    f"macro_tga_{a}_z{th:g}_{mode}",
                    "macro_tga",
                )


FAMS = {
    "fund": fam_fund,
    "prem": fam_prem,
    "dvol": fam_dvol,
    "cb": fam_cb,
    "stable": fam_stable,
    "cal": fam_cal,
    "macro": fam_macro,
}


def main() -> None:
    names = sys.argv[1:] or list(FAMS)
    close, _ = load_close()
    for nm in names:
        rows: list = []
        FAMS[nm](close, rows)
        if not rows:
            print(nm, "流れなし(データ不足)", flush=True)
            continue
        df = pd.concat(rows, ignore_index=True)
        df = df.groupby(["day", "stream", "group"], as_index=False).agg(
            pnl_bp=("pnl_bp", "sum"), trades=("trades", "sum")
        )
        df["pnl_bp"] = df["pnl_bp"].round(4)
        df.to_csv(OUT / f"newC_{nm}.csv.gz", index=False)
        print("保存", nm, df["stream"].nunique(), "流れ", len(df), "行", flush=True)


if __name__ == "__main__":
    main()
