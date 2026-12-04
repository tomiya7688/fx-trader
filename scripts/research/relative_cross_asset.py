# ruff: noqa: E501
# {
#   "責務": {"relative_cross_asset": "円の強弱と、リスクオン/オフ(株価指数・暗号資産・金・金利・原油・ドル指数・VIX)の同時と先行遅行の相関を、全期間・前半・後半・直近365日で測る。分足ではHayashi-Yoshidaも測る"},
#   "補足": ["使い方: relative_cross_asset.py データのフォルダ 出力のJSON", "日足は、各資産の引けの時刻(UTC)の近似(米国21時、日経6時)で、円の強弱の24時間の変化と同じ窓にそろえる。遅れは日数で、x(円)が先行ならk>0"]
# }
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from relative_lib import BAR, CRYPTO, PAIRS, T0_CR, hour_rows, load_crypto, load_fx

from fx_trader.relative import cross_asset, strength

REPO = Path(__file__).resolve().parents[2]
# 資産ごとの引けの時刻(UTC時)の近似
ASSETS = {
    "^GSPC": 21,
    "^IXIC": 21,
    "^VIX": 21,
    "^TNX": 21,
    "DX-Y.NYB": 21,
    "GC=F": 21,
    "CL=F": 21,
    "^N225": 6,
}


# {
#   "責務": {"daily_close": "Yahooの日足の終値を、(UTCの日付(日数), 終値)の配列にする(data/yahoo_aux.sqlite3を読み取り専用で開く)"},
#   "引数": {"sym": "銘柄"}, "戻り値": {"days": "UTC日の通し番号", "close": "終値"}
# }
def daily_close(sym):
    con = sqlite3.connect(f"file:{REPO / 'data/yahoo_aux.sqlite3'}?mode=ro", uri=True)
    a = np.array(
        con.execute(
            "select start_ms, close from bars where source='yahoo_1d' and symbol=? order by start_ms",
            (sym,),
        ).fetchall(),
        dtype=np.float64,
    )
    return (a[:, 0] // 86_400_000).astype(np.int64), a[:, 1]


# {
#   "責務": {"anchored_change": "円の強弱(JPY)の、引けの時刻に終わる24時間の変化(日ごと)。時刻hのUTC日dの値は、日dのh時までの24時間"},
#   "引数": {"logp": "(T,28)", "t0": "開始", "n": "長さ", "hour": "UTC時", "ccy": "通貨の番号(JPY=3)"},
#   "戻り値": {"days": "UTC日の番号", "ch": "強弱の変化(bp)"}
# }
def anchored_change(logp, t0, n, hour, ccy=3):
    rows = hour_rows(t0, n)
    ts = t0 + (rows + 1) * BAR
    sel = (ts // 3_600_000) % 24 == hour
    rows, ts = rows[sel], ts[sel]
    rows = rows[rows >= 288]
    base, quote = strength.pair_index(PAIRS)
    ch = strength.strength_changes(logp, base, quote, 8, (288,), rows)["change"][288][:, ccy] * 1e4
    days = (t0 + (rows + 1) * BAR) // 86_400_000
    return days.astype(np.int64), ch


# {
#   "責務": {"corr_table": "遅れごとの相関を、期間(全期間・前半・後半・直近365日)で並べる"},
#   "引数": {"x": "(D,)", "y": "(D,)", "lags": "日数"}, "戻り値": {"table": "期間→{遅れ→(相関, 95%の半幅)}"}
# }
def corr_table(x, y, lags):
    n = len(x)
    out = {}
    for name, sl in (
        ("all", slice(0, n)),
        ("first", slice(0, n // 2)),
        ("second", slice(n // 2, n)),
        ("r365", slice(max(0, n - 365), n)),
    ):
        r = cross_asset.xcorr_with_ci(x[sl], y[sl], lags)
        out[name] = {
            int(k): (float(c), float(h))
            for k, c, h in zip(r["lags"], r["corr"], r["half_width"], strict=True)
        }
    return out


if __name__ == "__main__":
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    t0, lfx, n = load_fx(data)
    res = {"daily": {}, "hy": {}}
    lags = [-2, -1, 0, 1, 2, 3]
    jp = {h: anchored_change(lfx, t0, n, h) for h in (21, 6)}
    for sym, hr in ASSETS.items():
        d, c = daily_close(sym)
        r = np.diff(np.log(c)) if sym not in ("^TNX", "^VIX") else np.diff(c)  # 金利とVIXは水準の差
        rd = d[1:]
        jd, jc = jp[hr]
        common, i1, i2 = np.intersect1d(jd, rd, return_indices=True)
        x, y = jc[i1], r[i2] * (1e4 if sym not in ("^TNX", "^VIX") else 1.0)
        # 遅れ: x(円)の日dと、y(資産)の日d+k。連続した営業日でなく暦日の差なので、日の番号の並びで合わせる
        res["daily"][sym] = {"n": len(x), **corr_table(x, y, lags)}
    # 暗号資産(BTC、14銘柄の平均)の24時間の収益(同じ引けの時刻)
    lcr, ncr = load_crypto(data, REPO / "data/binance.sqlite3")
    for hr in (21,):
        rows = hour_rows(T0_CR, ncr)
        ts = T0_CR + (rows + 1) * BAR
        sel = (((ts // 3_600_000) % 24) == hr) & (rows >= 288)
        rr = rows[sel]
        d = (T0_CR + (rr + 1) * BAR) // 86_400_000
        for nm, j in (("BTC", 0), ("MKT14", None)):
            if j is None:
                ret = 1e4 * np.nanmean(lcr[rr] - lcr[rr - 288], axis=1)
            else:
                ret = 1e4 * (lcr[rr, j] - lcr[rr - 288, j])
            jd, jc = jp[hr]
            common, i1, i2 = np.intersect1d(jd, d, return_indices=True)
            res["daily"][f"crypto_{nm}"] = {"n": len(i1), **corr_table(jc[i1], ret[i2], lags)}
    # 時刻ごとの強弱(JPY)とBTCの1時間の相関(分足寄りの近い遅れ。時間の遅れ)
    rows = hour_rows(T0_CR, ncr)
    rows = rows[rows >= 288]
    tsr = T0_CR + (rows + 1) * BAR
    kfx = (tsr - t0) // BAR - 1
    base, quote = strength.pair_index(PAIRS)
    cj = strength.strength_changes(lfx, base, quote, 8, (12,), kfx)["change"][12][:, 3] * 1e4
    btc = 1e4 * (lcr[rows, 0] - lcr[rows - 12, 0])
    hl = cross_asset.xcorr_with_ci(cj, btc, [-6, -3, -2, -1, 0, 1, 2, 3, 6])
    res["hourly_jpy_btc"] = {
        int(k): (float(c), float(h))
        for k, c, h in zip(hl["lags"], hl["corr"], hl["half_width"], strict=True)
    }
    # Hayashi-Yoshida: 分足のUSD_JPY(FXCM bid)とBTCUSDT(Binance)。時刻は足の終わり、遅れは秒
    con = sqlite3.connect(f"file:{REPO / 'data/fx_trader.sqlite3'}?mode=ro", uri=True)
    cb = sqlite3.connect(f"file:{REPO / 'data/binance.sqlite3'}?mode=ro", uri=True)
    for label, a_ms in (
        ("2025-06", 1748736000000),
        ("2026-03", 1772323200000),
        ("2026-09", 1788220800000),
    ):
        b_ms = a_ms + 14 * 86_400_000
        fx = np.array(
            con.execute(
                "select start_ms, close from bars where source='fxcm' and symbol='USD_JPY' and timeframe='1m' and price_type='bid' and start_ms>=? and start_ms<? order by start_ms",
                (a_ms, b_ms),
            ).fetchall(),
            dtype=np.float64,
        )
        bt = np.array(
            cb.execute(
                "select ts_ms, close from spot_klines_1m where symbol='BTCUSDT' and ts_ms>=? and ts_ms<? order by ts_ms",
                (a_ms, b_ms),
            ).fetchall(),
            dtype=np.float64,
        )
        if len(fx) < 1000 or len(bt) < 1000:
            continue
        lags = np.array(
            [-600, -300, -180, -120, -60, -30, 0, 30, 60, 120, 180, 300, 600], dtype=float
        )
        r = cross_asset.hy_lead_lag(
            (fx[:, 0] + 60_000) / 1000.0,
            np.log(fx[:, 1]),
            (bt[:, 0] + 60_000) / 1000.0,
            np.log(bt[:, 1]),
            lags,
            n_boot=50,
        )
        res["hy"][label] = {
            "best_lag": r["best_lag"],
            "best_corr": r["best_corr"],
            "corr0": r["corr0"],
            "lag_ci": r["lag_ci"],
            "curve": {int(k): float(c) for k, c in zip(r["lags"], r["corr"], strict=True)},
        }
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print("done")
