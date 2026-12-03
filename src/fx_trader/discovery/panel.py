# {
#   "責務": {"panel": "暗号資産の1分足(GMO、Binance現物)を5分の格子にそろえた、探索用のパネルを作って保存・読込する"},
#   "補足": [
#     "格子は UTC 1970-01-01 からの5分の番号。値が無い5分はNaN(出来高系は0ではなくNaN)",
#     "GMOは約定のあった5分だけ値を持つ(gmo_n>0)。価格の穴埋めは使う側で行い、穴かどうかの印を残す",
#     "保存先は data/discovery/panel_5m.npz(再生成できる派生物)"
#   ]
# }
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

BIN_MS = 300_000
SYMBOLS = ("BTC", "ETH", "XRP", "SOL")
_BINANCE = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "XRP": "XRPUSDT", "SOL": "SOLUSDT"}
T0_MS = 1_618_434_000_000  # GMOの暗号資産の足の始まり(2021-04-15)


# {
#   "責務": {"_agg": "1分の行を5分の格子へ集約する(先頭・最大・最小・末尾・合計)"},
#   "引数": {"ts": "1分の開始(UTCミリ秒)", "cols": "open,high,low,close,vol(,extra...)の配列の列", "nbins": "格子の数"},
#   "戻り値": {"out": "dict(open,high,low,close,vol,n,各extraの合計)"}
# }
def _agg(ts, o, h, lo, c, extras, nbins):
    b = ((ts - T0_MS) // BIN_MS).astype(np.int64)
    ok = (b >= 0) & (b < nbins)
    b, o, h, lo, c = b[ok], o[ok], h[ok], lo[ok], c[ok]
    extras = [e[ok] for e in extras]
    out = {}
    nan = np.full(nbins, np.nan)
    op, hi, lw, cl = nan.copy(), nan.copy(), nan.copy(), nan.copy()
    # 昇順の行なので、最初と最後の添字で先頭・末尾を取る
    first = np.r_[True, b[1:] != b[:-1]]
    last = np.r_[b[1:] != b[:-1], True]
    op[b[first]] = o[first]
    cl[b[last]] = c[last]
    np.maximum.at(hi := np.full(nbins, -np.inf), b, h)
    np.minimum.at(lw := np.full(nbins, np.inf), b, lo)
    hi[~np.isfinite(hi)] = np.nan
    lw[~np.isfinite(lw)] = np.nan
    out.update(open=op, high=hi, low=lw, close=cl)
    out["n"] = np.bincount(b, minlength=nbins)[:nbins]
    out["extras"] = [np.bincount(b, weights=e, minlength=nbins)[:nbins] for e in extras]
    return out


# {
#   "責務": {"build_panel": "データベースから、4銘柄のGMOとBinance現物を5分の格子にそろえる"},
#   "引数": {"fx_db": "GMOの足のsqlite", "bn_db": "Binanceのsqlite", "end_ms": "格子の終わり(UTCミリ秒)"},
#   "戻り値": {"panel": "dict(t0_ms, symbols, 'gmo_close'等の(銘柄,格子)配列)"}
# }
def build_panel(fx_db: Path, bn_db: Path, end_ms: int) -> dict:
    nbins = int((end_ms - T0_MS) // BIN_MS)
    keys = (
        "gmo_open",
        "gmo_high",
        "gmo_low",
        "gmo_close",
        "gmo_vol",
        "gmo_n",
        "bn_open",
        "bn_high",
        "bn_low",
        "bn_close",
        "bn_qvol",
        "bn_taker_q",
        "bn_trades",
    )
    pan = {k: np.full((len(SYMBOLS), nbins), np.nan) for k in keys}
    for si, s in enumerate(SYMBOLS):
        with closing(sqlite3.connect(f"file:{fx_db}?mode=ro", uri=True)) as c:
            r = np.array(
                c.execute(
                    "select start_ms, cast(open as real), cast(high as real), cast(low as real),"
                    " cast(close as real), cast(coalesce(volume,'0') as real) from bars"
                    " where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade' order by start_ms",
                    (s,),
                ).fetchall(),
                dtype=float,
            )
        a = _agg(r[:, 0].astype(np.int64), r[:, 1], r[:, 2], r[:, 3], r[:, 4], [r[:, 5]], nbins)
        for k in ("open", "high", "low", "close"):
            pan[f"gmo_{k}"][si] = a[k]
        pan["gmo_vol"][si] = np.where(a["n"] > 0, a["extras"][0], np.nan)
        pan["gmo_n"][si] = a["n"]
        with closing(sqlite3.connect(f"file:{bn_db}?mode=ro", uri=True)) as c:
            r = np.array(
                c.execute(
                    "select ts_ms, open, high, low, close, quote_volume, taker_buy_quote, trades"
                    " from spot_klines_1m where symbol=? order by ts_ms",
                    (_BINANCE[s],),
                ).fetchall(),
                dtype=float,
            )
        a = _agg(
            r[:, 0].astype(np.int64),
            r[:, 1],
            r[:, 2],
            r[:, 3],
            r[:, 4],
            [r[:, 5], r[:, 6], r[:, 7]],
            nbins,
        )
        for k in ("open", "high", "low", "close"):
            pan[f"bn_{k}"][si] = a[k]
        has = a["n"] > 0
        for name, e in zip(("bn_qvol", "bn_taker_q", "bn_trades"), a["extras"], strict=True):
            pan[name][si] = np.where(has, e, np.nan)
    pan["t0_ms"] = np.array(T0_MS)
    pan["symbols"] = np.array(SYMBOLS)
    return pan


# {
#   "責務": {"load_panel": "保存したパネルを読む。無ければ作って保存する"},
#   "引数": {"root": "プロジェクトの根", "rebuild": "Trueなら作り直す"},
#   "戻り値": {"panel": "dict"},
#   "副作用": {"ファイル": "data/discovery/panel_5m.npz を書く"}
# }
def load_panel(root: Path, rebuild: bool = False) -> dict:
    path = root / "data" / "discovery" / "panel_5m.npz"
    if path.exists() and not rebuild:
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    pan = build_panel(
        root / "data" / "fx_trader.sqlite3", root / "data" / "binance.sqlite3", 1_796_095_620_000
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **pan)
    return pan
