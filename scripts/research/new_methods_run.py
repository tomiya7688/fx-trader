# ruff: noqa: E501
"""新しい他の手法(B担当)の候補を、費用込み・前向きで測って流れ(csv.gz)に保存する。

使い方: nice -n 10 .venv/bin/python scripts/research/new_methods_run.py [族名 ...]
族名: cal_hour cal_day revert basis posit pair xsec fx。省略で全部。
出力: results/streams/newB_<族名>.csv.gz、results/new_methods/metrics_<族名>.csv
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.core import day_index
from fx_trader.analysis.new_methods import (
    daily_stream,
    hold_trades,
    stream_metrics,
    walkforward_sign,
)

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "fx_trader.sqlite3"
BN = ROOT / "data" / "binance.sqlite3"
OUT = ROOT / "results" / "streams"
MET = ROOT / "results" / "new_methods"
T0 = 1654041600000  # 2022-06-01 00:00 UTC。この日からBinanceの4銘柄が揃う
MIN = 60_000
# GMOの銘柄 -> (GMO側の記号, Binance側の記号, 1往復の費用bp=実測スプレッド+手数料(片道)x2)
ASSETS = {
    "BTC": ("BTC_JPY", "BTCUSDT", 2.7),
    "ETH": ("ETH_JPY", "ETHUSDT", 5.7),
    "XRP": ("XRP", "XRPUSDT", 4.1),
    "SOL": ("SOL", "SOLUSDT", 5.1 + 6.0),
    "DOGE": ("DOGE", None, 2.1 + 6.0),
}


# {
#   "責務": {"load_grid": "GMO・Binance・FXの1分足の終値を、T0から現在までの1分格子に載せ、欠けは前の値で埋める"},
#   "引数": {"sql": "取得SQL(ts_ms, c の2列)", "db": "DBのパス", "n": "格子の長さ"},
#   "戻り値": {"arr": "終値の配列(最初の欠けはNaN)"}
# }
def load_grid(sql: str, db: Path, n: int, params=()) -> np.ndarray:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    df = pd.read_sql_query(sql, con, params=params)
    con.close()
    arr = np.full(n, np.nan)
    i = ((df["ts_ms"].to_numpy() - T0) // MIN).astype(np.int64)
    ok = (i >= 0) & (i < n)
    arr[i[ok]] = df["c"].to_numpy(dtype=float)[ok]
    return pd.Series(arr).ffill().to_numpy()


# {
#   "責務": {"load_all": "5銘柄のGMO終値、4銘柄のBinance現物終値、米ドル円の中値を1分格子で返す"},
#   "戻り値": {"d": "gmo, bn, usdjpy, fx_age(米ドル円の最後の更新からの分数), n, ts(各本の時刻ms)"}
# }
def load_all():
    end = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
    n = (end - T0) // MIN
    gmo, bn = {}, {}
    for a, (gs, bs, _) in ASSETS.items():
        gmo[a] = load_grid(
            "select start_ms ts_ms, cast(close as real) c from bars where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade' and start_ms>=?",
            DB,
            n,
            (gs, T0),
        )
        if bs:
            bn[a] = load_grid(
                "select ts_ms, close c from spot_klines_1m where symbol=? and ts_ms>=?",
                BN,
                n,
                (bs, T0),
            )
    bid = load_grid(
        "select start_ms ts_ms, cast(close as real) c from bars where source='fxcm' and symbol='USD_JPY' and price_type='bid' and start_ms>=?",
        DB,
        n,
        (T0,),
    )
    ask = load_grid(
        "select start_ms ts_ms, cast(close as real) c from bars where source='fxcm' and symbol='USD_JPY' and price_type='ask' and start_ms>=?",
        DB,
        n,
        (T0,),
    )
    usd = (bid + ask) / 2
    chg = np.r_[True, np.diff(usd) != 0]
    last = np.where(chg, np.arange(n), 0)
    age = np.arange(n) - np.maximum.accumulate(last)
    return {
        "gmo": gmo,
        "bn": bn,
        "usdjpy": usd,
        "fx_age": age,
        "n": n,
        "ts": T0 + np.arange(n) * MIN,
    }


def _emit(rows, name, group, ts, ret, cost):
    rows.append(daily_stream(ts, ret, cost, name, group))


# {
#   "責務": {"fam_cal_hour": "時刻(UTC1時間)ごとの収益の符号を、直前の窓だけで決めて四半期ごとに再学習し、その時間帯だけ保有する(時間帯の季節性)"},
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_cal_hour(d):
    rows = []
    ts = d["ts"]
    hr = np.arange(0, d["n"] - 62, 60)
    for a, (_, _, cost) in ASSETS.items():
        c = d["gmo"][a]
        ent = hr + 1
        ret = (c[ent + 60] / c[ent] - 1) * 1e4
        ok = np.isfinite(ret)
        g = (ts[hr] // 3_600_000) % 24
        dy = day_index(ts[hr])
        for lb in (120, 365):
            for tm in (1.5, 2.5):
                s = walkforward_sign(g[ok], ret[ok], dy[ok], lb, tm)
                m = s != 0
                _emit(
                    rows,
                    f"{a}_calhour_lb{lb}_t{tm}",
                    f"cal_hour_{a}",
                    ts[hr][ok][m],
                    s[m] * ret[ok][m],
                    cost,
                )
    return rows


# {
#   "責務": {"fam_cal_day": "曜日・月内の位置(1〜5日…)ごとの日本時間7時区切りの1日の収益の符号を、前向きに決めて保有する(曜日・月内の季節性)"},
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_cal_day(d):
    rows = []
    ts = d["ts"]
    st = np.where((ts // MIN) % 1440 == 22 * 60)[0]
    st = st[st + 1441 < d["n"]]
    jst = pd.to_datetime(
        ts[st] + 9 * 3_600_000 + 24 * 3_600_000, unit="ms"
    )  # 保有する日の日付(日本時間)
    dow, dom = jst.day_of_week.to_numpy(), jst.day.to_numpy()
    keys = {"dow": dow, "dom5": (dom - 1) // 5}
    for a, (_, _, cost) in ASSETS.items():
        c = d["gmo"][a]
        ret = (c[st + 1441] / c[st + 1] - 1) * 1e4
        ok = np.isfinite(ret)
        dy = day_index(ts[st])
        for kn, k in keys.items():
            for lb in (365, 730):
                for tm in (1.5, 2.5):
                    s = walkforward_sign(k[ok], ret[ok], dy[ok], lb, tm)
                    m = s != 0
                    _emit(
                        rows,
                        f"{a}_cal{kn}_lb{lb}_t{tm}",
                        f"cal_day_{a}",
                        ts[st][ok][m],
                        s[m] * ret[ok][m],
                        cost,
                    )
    return rows


# {
#   "責務": {"fam_revert": "直近k分の動きが、直前7日の標準偏差のz倍を超えたら、逆(または順)に張って保有する(動きの小さい日にも合図が出る正規化)"},
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_revert(d):
    rows = []
    ts = d["ts"]
    for a, (_, _, cost) in ASSETS.items():
        c = d["gmo"][a]
        lr = np.r_[0, np.diff(np.log(c))]
        sd = pd.Series(lr).rolling(10080, min_periods=5000).std().to_numpy()
        # 7日の標準偏差を、1日前の位置の値で使う(未来を使わない)
        sdd = pd.Series(lr).rolling(1440, min_periods=700).std().to_numpy()
        lo_gate = sdd <= pd.Series(sdd).rolling(43200, min_periods=20000).quantile(0.33).to_numpy()
        for k in (15, 60, 240):
            rk = np.r_[np.full(k, np.nan), np.log(c[k:] / c[:-k])]
            z = rk / (sd * np.sqrt(k))
            for zt in (2.0, 3.0):
                idx = np.where(np.abs(z) > zt)[0]
                for dr, nm in ((-1, "rev"), (1, "mom")):
                    e, r = hold_trades(c, idx, dr * np.sign(z[idx]), k)
                    _emit(rows, f"{a}_{nm}_k{k}_z{zt}", f"revert_{a}", ts[e], r, cost)
                    if nm == "rev" and k == 60 and zt == 2.0:
                        g = lo_gate[idx]
                        e2, r2 = hold_trades(c, idx[g], -np.sign(z[idx][g]), k)
                        _emit(rows, f"{a}_rev_lowvol_k{k}_z{zt}", f"revert_{a}", ts[e2], r2, cost)
    return rows


# {
#   "責務": {"fam_basis": "GMOの円建て価格と、Binanceの米ドル建て価格×米ドル円の差(ベーシス)が、直前1日の平均から大きく離れたら、GMO側を収れんの向きに張る"},
#   "処理": ["米ドル円が3分以上更新されない時間(週末など)は合図を出さない"],
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_basis(d):
    rows = []
    ts = d["ts"]
    for a, (_, bs, cost) in ASSETS.items():
        if not bs:
            continue
        c = d["gmo"][a]
        b = np.log(c) - np.log(d["bn"][a]) - np.log(d["usdjpy"])
        s = pd.Series(b)
        mu = s.rolling(1440, min_periods=700).mean().to_numpy()
        sg = s.rolling(1440, min_periods=700).std().to_numpy()
        z = (b - mu) / sg
        live = d["fx_age"] <= 3
        for zt in (2.0, 3.0):
            idx = np.where((np.abs(z) > zt) & live)[0]
            for h in (15, 60):
                e, r = hold_trades(c, idx, -np.sign(z[idx]), h)
                _emit(rows, f"{a}_basis_z{zt}_h{h}", f"basis_{a}", ts[e], r, cost)
    return rows


# {
#   "責務": {"fam_posit": "Binance先物の建玉・ロング/ショート比・テイカー比・資金調達率の日の偏り(直前30日のz)で、翌1日の向きを決める(順・逆の両方を登録)"},
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_posit(d):
    rows = []
    ts = d["ts"]
    con = sqlite3.connect(f"file:{BN}?mode=ro", uri=True)
    st = np.where((ts // MIN) % 1440 == 22 * 60)[0]
    st = st[st + 1441 < d["n"]]
    day_ts = ts[st]
    for a, (_, bs, cost) in ASSETS.items():
        if not bs:
            continue
        m = pd.read_sql_query(
            "select ts_ms, open_interest_value oi, global_ls_ratio gls, top_pos_ls_ratio tpl, taker_ls_vol_ratio tkr from um_metrics_5m where symbol=? and ts_ms>=?",
            con,
            params=(bs, T0),
        )
        f = pd.read_sql_query(
            "select ts_ms, rate from um_funding_rate where symbol=? and ts_ms>=?",
            con,
            params=(bs, T0),
        )
        m = m.set_index("ts_ms")
        f = f.set_index("ts_ms")
        fund = f["rate"].rolling(3).mean()  # 直近3回(24時間)の資金調達率
        feats = {
            "gls": np.log(m["gls"]),
            "tpl": np.log(m["tpl"]),
            "tkr": np.log(m["tkr"]),
            "oi_chg": np.log(m["oi"]).diff(288),
            "fund": fund,
        }
        c = d["gmo"][a]
        for fn, ser in feats.items():
            ser = ser.replace([np.inf, -np.inf], np.nan).dropna()
            ix = ser.index.to_numpy()
            pos = np.searchsorted(ix, day_ts, side="right") - 1
            val = pd.Series(np.where(pos >= 0, ser.to_numpy()[np.maximum(pos, 0)], np.nan))
            # 直近30日(日ごとの標本)に対するz。当日の値を含めず、前日までの平均・標準偏差を使う
            mu = val.shift(1).rolling(30, min_periods=20).mean()
            sg = val.shift(1).rolling(30, min_periods=20).std()
            zz = ((val - mu) / sg).to_numpy()
            ok = np.isfinite(zz) & (np.abs(zz) > 1.0)
            for dr, nm in ((-1, "contra"), (1, "follow")):
                ii = st[ok]
                e, r = hold_trades(c, ii, dr * np.sign(zz[ok]), 1440)
                _emit(rows, f"{a}_posit_{fn}_{nm}", f"posit_{a}", ts[e], r, cost)
    con.close()
    return rows


# {
#   "責務": {"fam_pair": "2銘柄の価格比の対数が、直前7日の平均から大きく離れたら、高い方を売り安い方を買って収れんを待つ(市場に中立の組取引)"},
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_pair(d):
    rows = []
    ts = d["ts"]
    for x, y in (("BTC", "ETH"), ("ETH", "SOL"), ("XRP", "DOGE"), ("BTC", "SOL")):
        lr = np.log(d["gmo"][x]) - np.log(d["gmo"][y])
        s = pd.Series(lr)
        z = (
            (s - s.rolling(10080, min_periods=5000).mean())
            / s.rolling(10080, min_periods=5000).std()
        ).to_numpy()
        ratio = np.exp(lr)
        cost = ASSETS[x][2] + ASSETS[y][2]
        for zt in (2.0, 3.0):
            idx = np.where(np.abs(z) > zt)[0]
            for h in (360, 1440):
                e, r = hold_trades(ratio, idx, -np.sign(z[idx]), h)
                _emit(rows, f"{x}{y}_pair_z{zt}_h{h}", "pair", ts[e], r, cost)
    return rows


# {
#   "責務": {"fam_xsec": "5銘柄の直前L日の収益で順位をつけ、上位2を買い下位2を売る(または逆)を、日本時間7時区切りで毎日入れ替える(銘柄間の相対値)"},
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_xsec(d):
    rows = []
    ts = d["ts"]
    st = np.where((ts // MIN) % 1440 == 22 * 60)[0]
    st = st[(st >= 7 * 1440) & (st + 1441 < d["n"])]
    names = list(ASSETS)
    costs = np.array([ASSETS[a][2] for a in names])
    P = np.vstack([d["gmo"][a] for a in names])
    fwd = (P[:, st + 1441] / P[:, st + 1] - 1) * 1e4
    for L in (1, 3, 7):
        past = P[:, st] / P[:, st - L * 1440] - 1
        rk = past.argsort(axis=0).argsort(axis=0)
        w = (
            np.where(rk >= 3, 1.0, np.where(rk <= 1, -1.0, 0.0)) * 0.25
        )  # 上位2を買い・下位2を売る(各0.25)
        gross = (w * fwd).sum(axis=0)
        cst = (np.abs(w) * costs[:, None]).sum(axis=0)
        for dr, nm in ((1, "mom"), (-1, "rev")):
            ok = np.isfinite(gross)
            rows.append(
                daily_stream(ts[st][ok], dr * gross[ok] - cst[ok], 0.0, f"xsec_{nm}_L{L}", "xsec")
            )
    return rows


# {
#   "責務": {"fam_fx": "GMO外貨の4本で、(1)時間帯の季節性(前向き)、(2)五十日(5・10・15・20・25・30日)の仲値前の買い(文献の固定規則)を、実測スプレッドの費用で測る"},
#   "引数": {"d": "load_allの結果(使わない)"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_fx(d):
    rows = []
    t0 = int(pd.Timestamp("2023-11-01", tz="UTC").timestamp() * 1000)
    end = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
    n = (end - t0) // MIN
    ts = t0 + np.arange(n) * MIN
    for sym in ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"):
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        q = pd.read_sql_query(
            "select start_ms ts_ms, price_type p, cast(close as real) c from bars where source='gmo_fx' and symbol=? and timeframe='1m' and start_ms>=?",
            con,
            params=(sym, t0),
        )
        con.close()
        bid = q[q.p == "bid"].set_index("ts_ms")["c"]
        ask = q[q.p == "ask"].set_index("ts_ms")["c"]
        j = pd.concat([bid.rename("b"), ask.rename("a")], axis=1).dropna()
        mid = np.full(n, np.nan)
        i = ((j.index.to_numpy() - t0) // MIN).astype(np.int64)
        ok = (i >= 0) & (i < n)
        mid[i[ok]] = ((j["b"] + j["a"]) / 2).to_numpy()[ok]
        mid = pd.Series(mid).ffill().to_numpy()
        cost = float(np.median((j["a"] - j["b"]) / ((j["a"] + j["b"]) / 2)) * 1e4)
        hr = np.arange(0, n - 62, 60)
        ent = hr + 1
        ret = (mid[ent + 60] / mid[ent] - 1) * 1e4
        ok = np.isfinite(ret) & (ret != 0)
        g = (ts[hr] // 3_600_000) % 24
        dy = day_index(ts[hr])
        for lb in (180, 365):
            for tm in (2.0, 3.0):
                s = walkforward_sign(g[ok], ret[ok], dy[ok], lb, tm)
                m = s != 0
                _emit(
                    rows,
                    f"{sym}_fxhour_lb{lb}_t{tm}",
                    "fx_hour",
                    ts[hr][ok][m],
                    s[m] * ret[ok][m],
                    cost,
                )
        # 五十日: 日本時間8:30に買い、9:55(仲値)に決済。UTCでは23:30→00:55
        jst = pd.to_datetime(ts + 9 * 3_600_000, unit="ms")
        a0 = np.where((jst.hour == 8) & (jst.minute == 30))[0]
        a0 = a0[a0 + 100 < n]
        dom = jst.day.to_numpy()[a0]
        dw = jst.dayofweek.to_numpy()[a0]
        gotobi = np.isin(dom, [5, 10, 15, 20, 25, 30]) & (dw < 5)
        e, r = hold_trades(mid, a0[gotobi], np.ones(gotobi.sum()), 85)
        _emit(rows, f"{sym}_gotobi_long", "fx_gotobi", ts[e], r, cost)
        e, r = hold_trades(mid, a0[~gotobi & (dw < 5)], np.ones((~gotobi & (dw < 5)).sum()), 85)
        _emit(rows, f"{sym}_nongotobi_long", "fx_gotobi", ts[e], r, cost)
    return rows


# {
#   "責務": {"fam_basis2": "ベーシスの収れんを、約定できる条件に厳しくして測り直す(GMOの足が入りの時刻と出の時刻に実在する・遅れ3分・最後の約定価格の売買差の跳ね返りを避けるため保有を長く)"},
#   "処理": ["合図の時刻・入り・出の3本とも、GMOに約定のある分足であること", "米ドル円が3分以上更新されない時間は合図を出さない"],
#   "引数": {"d": "load_allの結果"},
#   "戻り値": {"rows": "流れの表のリスト"}
# }
def fam_basis2(d):
    rows = []
    ts = d["ts"]
    n = d["n"]
    for a, (gs, bs, cost) in ASSETS.items():
        if not bs:
            continue
        c = d["gmo"][a]
        has = np.zeros(n, dtype=bool)
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        q = pd.read_sql_query(
            "select start_ms ts_ms from bars where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade' and start_ms>=?",
            con,
            params=(gs, T0),
        )
        con.close()
        i = ((q["ts_ms"].to_numpy() - T0) // MIN).astype(np.int64)
        has[i[(i >= 0) & (i < n)]] = True
        b = np.log(c) - np.log(d["bn"][a]) - np.log(d["usdjpy"])
        s = pd.Series(b)
        z = (
            (s - s.rolling(1440, min_periods=700).mean()) / s.rolling(1440, min_periods=700).std()
        ).to_numpy()
        live = d["fx_age"] <= 3
        for zt in (2.0, 3.0):
            idx = np.where((np.abs(z) > zt) & live & has)[0]
            for h in (60, 240):
                idx2 = idx[(idx + 3 + h < n)]
                idx2 = idx2[has[idx2 + 3] & has[idx2 + 3 + h]]
                e, r = hold_trades(c, idx2, -np.sign(z[idx2]), h, delay=3)
                _emit(rows, f"{a}_basis2_z{zt}_h{h}", f"basis2_{a}", ts[e], r, cost)
    return rows


FAMS = {
    "cal_hour": fam_cal_hour,
    "cal_day": fam_cal_day,
    "revert": fam_revert,
    "basis": fam_basis,
    "basis2": fam_basis2,
    "posit": fam_posit,
    "pair": fam_pair,
    "xsec": fam_xsec,
    "fx": fam_fx,
}


# {
#   "責務": {"main": "指定した族を順に測り、流れ(csv.gz)と指標(csv)を書き出す"},
#   "副作用": ["results/streams/newB_<族>.csv.gz と results/new_methods/metrics_<族>.csv を書く"]
# }
def main(argv):
    names = argv or list(FAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)
    d = load_all()
    for fam in names:
        rows = [r for r in FAMS[fam](d) if len(r)]
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(OUT / f"newB_{fam}.csv.gz", index=False)
        recs = []
        for s, g in df.groupby("stream"):
            m = stream_metrics(g["day"].to_numpy(), g["pnl_bp"].to_numpy())
            if m:
                m["stream"] = s
                m["group"] = g["group"].iloc[0]
                m["trades"] = int(g["trades"].sum())
                recs.append(m)
        pd.DataFrame(recs).to_csv(MET / f"metrics_{fam}.csv", index=False)
        print(fam, len(df), "rows", len(recs), "streams", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
