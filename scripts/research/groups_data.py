# ruff: noqa: E501
# {
#   "責務": {"groups_data": "資産グループの測定(groups_*.py)で使う実データの読み込みと、時刻をそろえた収益の表(panel)を作る。重い読み込みは scratchpad のキャッシュ(npz)へ保存する"},
#   "補足": ["5分足は scan の npz(GMOの足)。DOGE・LTC は data/fx_trader.sqlite3 の1分足。日足は yahoo(data/yahoo_aux.sqlite3)・ECBの参照レート・Coinbaseの終値(data/external.sqlite3)"]
# }
import os
import sqlite3

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCAN = os.environ.get(
    "GROUPS_SCAN", "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
)
CACHE = os.environ.get(
    "GROUPS_CACHE",
    "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/groups/",
)
os.makedirs(CACHE, exist_ok=True)
CRYPTO5 = ["BTC", "ETH", "XRP", "SOL"]
FX6 = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"]
B5 = 300_000


# {
#   "責務": {"_ro": "data/ 配下のsqliteを読み取り専用で開く"}
# }
def _ro(name):
    return sqlite3.connect(f"file:{ROOT}/data/{name}.sqlite3?mode=ro", uri=True)


# {
#   "責務": {"load5": "5分足(scan の npz)を、時刻のSeries(終値)にして返す"},
#   "引数": {"sym": "銘柄"}, "戻り値": {"close": "pandas.Series(index=UTCミリ秒)", "volume": "Series"}
# }
def load5(sym):
    z = np.load(SCAN + f"{sym}.npz")
    idx = int(z["t0"]) + np.arange(len(z["close"])) * B5
    v = z["volume"] if "volume" in z.files else np.full(len(idx), np.nan)
    return pd.Series(z["close"], index=idx), pd.Series(v, index=idx)


# {
#   "責務": {"gmo_hourly": "GMO暗号資産の1分足から、時間足の終値を返す(キャッシュ)。取引が無い時間は直前の値を6時間まで持ち越す"},
#   "引数": {"sym": "DOGE/LTCなど"}, "戻り値": {"close": "Series(index=UTCミリ秒、1時間刻み)"}
# }
def gmo_hourly(sym):
    f = CACHE + f"gmo_h_{sym}.npz"
    if os.path.exists(f):
        z = np.load(f)
        return pd.Series(z["c"], index=z["t"])
    c = _ro("fx_trader")
    rows = c.execute(
        "select start_ms, close from bars where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade' order by start_ms",
        (sym,),
    ).fetchall()
    s = pd.Series(
        [float(r[1]) for r in rows], index=pd.to_datetime([r[0] for r in rows], unit="ms")
    )
    h = s.resample("1h").last().ffill(limit=6)
    t = h.index.as_unit("ms").asi8
    np.savez(f, t=t, c=h.values)
    return pd.Series(h.values, index=t)


# {
#   "責務": {"hourly_panel": "指定した銘柄の時間足の対数収益を、同じ時刻の表(行=時刻、列=銘柄)にして返す。scan の5分足は時間足の最後の終値"},
#   "引数": {"syms": "銘柄の一覧", "start_ms": "開始(任意)"}, "戻り値": {"ts": "UTCミリ秒(各時間の開始)", "logp": "(行, 銘柄)の対数価格"}
# }
def hourly_prices(syms, start_ms=None):
    cols = {}
    for s in syms:
        if os.path.exists(SCAN + f"{s}.npz"):
            c, _ = load5(s)
            h = c.groupby((c.index // 3_600_000) * 3_600_000).last().ffill(limit=6)
        else:
            h = gmo_hourly(s)
        cols[s] = h
    df = pd.DataFrame(cols).sort_index()
    if start_ms:
        df = df[df.index >= start_ms]
    return df.index.values.astype(np.int64), np.log(df.values.astype(float))


# {
#   "責務": {"yahoo_daily": "yahoo の日足の終値を、日付(UTC日)つきのSeriesで返す"},
#   "引数": {"sym": "シンボル(1321.T、^GSPC など)"}, "戻り値": {"close": "Series(index=日付)"}
# }
def yahoo_daily(sym):
    c = _ro("yahoo_aux")
    rows = c.execute(
        "select start_ms, close from bars where source='yahoo_1d' and symbol=? order by start_ms",
        (sym,),
    ).fetchall()
    s = pd.Series(
        [float(r[1]) for r in rows],
        index=pd.to_datetime([r[0] for r in rows], unit="ms").normalize(),
    )
    return s[~s.index.duplicated(keep="last")]


# {
#   "責務": {"ecb_daily": "ECBの参照レート(ユーロ建ての1ユーロあたり)の日足を返す"}, "引数": {"series_id": "EURUSD など"}, "戻り値": {"s": "Series(index=日付)"}
# }
def ecb_daily(series_id):
    c = _ro("external")
    rows = c.execute(
        "select date, value from series where source='ecb' and series_id=? order by date",
        (series_id,),
    ).fetchall()
    return pd.Series([r[1] for r in rows], index=pd.to_datetime([r[0] for r in rows]))


# {
#   "責務": {"coinbase_daily": "Coinbase の日の終値(BTC-USD、ETH-USD)を返す"}, "引数": {"sym": "BTC/ETH"}, "戻り値": {"s": "Series(index=日付)"}
# }
def coinbase_daily(sym):
    c = _ro("external")
    rows = c.execute(
        "select date, value from series where source='coinbase' and series_id=? order by date",
        (f"{sym}-USD_close",),
    ).fetchall()
    return pd.Series([r[1] for r in rows], index=pd.to_datetime([r[0] for r in rows]))


# {
#   "責務": {"ecb_currency_returns": "ECBの参照レートから、通貨のユーロ建ての日次の対数収益(通貨が強くなると正)を返す。EUR自身は含めない"},
#   "戻り値": {"df": "DataFrame(index=日付, 列=通貨コード)"}
# }
def ecb_currency_returns():
    cols = {}
    for c in ("AUD", "CAD", "CHF", "CNY", "GBP", "JPY", "NZD", "USD"):
        s = ecb_daily(f"EUR{c}")
        cols[c] = -np.log(s).diff()
    return pd.DataFrame(cols).dropna(how="all")
