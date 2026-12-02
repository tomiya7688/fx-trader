# {
#   "責務": {"raw_cache": "価格DBの1分足から、時間足(1h)の始値・高値・安値・終値・出来高をnpzに書き出す。DBは読み取り専用で開く"},
#   "補足": [
#     "分析のたびに1.1億行のDBを読まないための一度きりのキャッシュです。保存先は E:/program_files/soft/claude/tmp/fx_cache",
#     "FXCMは bid と ask の両方、暗号資産(gmo_crypto)は trade を書き出す。時間足の集計は、その時間に含まれる1分足だけで作る(未来を使わない)",
#     "使い方: python scripts/research/raw_cache.py [--only fxcm|gmo_crypto]"
#   ]
# }
import argparse
import sqlite3
import time
from pathlib import Path

import numpy as np

DB = Path(__file__).resolve().parents[2] / "data" / "fx_trader.sqlite3"
OUT = Path("E:/program_files/soft/claude/tmp/fx_cache")
HOUR_MS = 3_600_000
FX_SYMBOLS = (
    "USD_JPY",
    "EUR_JPY",
    "GBP_JPY",
    "AUD_JPY",
    "EUR_USD",
    "GBP_USD",
    "AUD_USD",
    "NZD_JPY",
    "CAD_JPY",
    "CHF_JPY",
)
CRYPTO_SYMBOLS = (
    "BTC_JPY",
    "ETH_JPY",
    "XRP_JPY",
    "SOL_JPY",
    "DOGE_JPY",
    "LTC_JPY",
    "BCH_JPY",
    "ADA_JPY",
    "DOT_JPY",
    "LINK_JPY",
    "XLM_JPY",
    "ATOM_JPY",
)


# {
#   "責務": {"hourly": "1銘柄・1価格種別の1分足を読み、1時間足に集計して保存する"},
#   "引数": {"con": "読み取り専用の接続", "source": "取得元", "symbol": "銘柄", "price_type": "bid/ask/trade"},
#   "戻り値": {"rows": "保存した時間足の本数(データが無ければ0)"},
#   "副作用": ["OUTにnpzを書く"]
# }
def hourly(con: sqlite3.Connection, source: str, symbol: str, price_type: str) -> int:
    cur = con.execute(
        "select start_ms, open, high, low, close, volume from bars "
        "where source=? and symbol=? and timeframe='1m' and price_type=? order by start_ms",
        (source, symbol, price_type),
    )
    ts, o, h, lo, c, v = [], [], [], [], [], []
    while True:
        chunk = cur.fetchmany(500_000)
        if not chunk:
            break
        a = np.array(chunk, dtype=object)
        ts.append(a[:, 0].astype(np.int64))
        o.append(a[:, 1].astype(np.float64))
        h.append(a[:, 2].astype(np.float64))
        lo.append(a[:, 3].astype(np.float64))
        c.append(a[:, 4].astype(np.float64))
        v.append(np.where(a[:, 5] == None, 0.0, a[:, 5]).astype(np.float64))  # noqa: E711
    if not ts:
        return 0
    ts, o, h, lo, c, v = (np.concatenate(x) for x in (ts, o, h, lo, c, v))
    hour = ts // HOUR_MS
    # 時間ごとの先頭・末尾の位置(時刻順に並んでいる)
    first = np.flatnonzero(np.r_[True, hour[1:] != hour[:-1]])
    last = np.r_[first[1:] - 1, len(hour) - 1]
    out = {
        "t": hour[first] * HOUR_MS,
        "o": o[first],
        "h": np.maximum.reduceat(h, first),
        "l": np.minimum.reduceat(lo, first),
        "c": c[last],
        "v": np.add.reduceat(v, first),
        "n": (last - first + 1).astype(np.int32),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{source}_{symbol}_{price_type}_1h.npz", **out)
    return len(first)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("fxcm", "gmo_crypto"))
    args = ap.parse_args()
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=30)
    jobs = []
    if args.only in (None, "gmo_crypto"):
        jobs += [("gmo_crypto", s, "trade") for s in CRYPTO_SYMBOLS]
    if args.only in (None, "fxcm"):
        jobs += [("fxcm", s, pt) for s in FX_SYMBOLS for pt in ("bid", "ask")]
    for source, symbol, pt in jobs:
        t0 = time.time()
        n = hourly(con, source, symbol, pt)
        print(f"{source} {symbol} {pt}: {n}本 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
