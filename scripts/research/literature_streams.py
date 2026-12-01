# 文献の手法(strategies.literature)を日足で動かし、銘柄×手法の日の損益の流れをCSVにする
# 使い方: literature_streams.py 出力CSV [既存の流れのCSV]
#   既存の流れを渡すと、それと文献の流れを1つにまとめたCSVも「出力CSV.merged.csv」に書く
# データ: 暗号資産はCoinbaseの日足の終値(external.sqlite3、高安なし)とGMOの1分足、
#         株とETFと指数はYahooの日足(yahoo_aux.sqlite3)。手法は strategies.literature と同じ
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.streams import Stream, load_streams, save_streams, streams_from_trades
from fx_trader.predict.series import Series
from fx_trader.strategies.literature import (
    LITERATURE_NAMES,
    literature_positions,
    position_pnl_bp,
)

DATA = Path(__file__).resolve().parents[2] / "data"
# 片道の費用(bp)。暗号資産と株は研究の前提と同じ1bp
COST_BP = 1.0
_DAY_SHIFT = 2 * 3_600_000
_DAY = 86_400_000
EQ_SYMBOLS = ["SPY", "QQQ", "IWM", "1321.T", "1306.T", "^GSPC", "^IXIC", "^N225", "GC=F", "CL=F"]


# {
#   "責務": {"to_series": "日足のDataFrameをSeriesにする"},
#   "引数": {"df": "列 t(UTCミリ秒)、o、h、l、c"},
#   "戻り値": {"series": "足"}
# }
def to_series(df: pd.DataFrame) -> Series:
    return Series(
        df["t"].to_numpy(np.int64), df["o"].to_numpy(float), df["h"].to_numpy(float),
        df["l"].to_numpy(float), df["c"].to_numpy(float), np.zeros(len(df)),
    )  # fmt: skip


# {
#   "責務": {"coinbase_daily": "Coinbaseの日足の終値を、高安なしの日足にする"},
#   "引数": {"symbol": "BTCかETH"},
#   "戻り値": {"df": "日足(o=h=l=c)"}
# }
def coinbase_daily(symbol: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DATA / 'external.sqlite3'}?mode=ro", uri=True)
    rows = con.execute(
        "select date, value from series where source='coinbase' and series_id=? order by date",
        (f"{symbol}-USD_close",),
    ).fetchall()
    day = pd.to_datetime([r[0] for r in rows]).values.astype("datetime64[ms]").astype(np.int64)
    close = np.array([r[1] for r in rows], dtype=float)
    return pd.DataFrame({"t": day, "o": close, "h": close, "l": close, "c": close})


# {
#   "責務": {"gmo_daily": "GMOコインの1分足を、日本時間7時境の日足にまとめる"},
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"df": "日足"}
# }
def gmo_daily(symbol: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DATA / 'fx_trader.sqlite3'}?mode=ro", uri=True)
    df = pd.read_sql(
        "select start_ms t, cast(open as real) o, cast(high as real) h, cast(low as real) l, "
        "cast(close as real) c from bars where source='gmo_crypto' and symbol=? "
        "and price_type='trade' order by start_ms",
        con,
        params=(symbol,),
    )
    g = df.groupby((df["t"] + _DAY_SHIFT) // _DAY)
    return pd.DataFrame(
        {
            "t": g["t"].first(),
            "o": g["o"].first(),
            "h": g["h"].max(),
            "l": g["l"].min(),
            "c": g["c"].last(),
        }
    ).reset_index(drop=True)


# {
#   "責務": {"yahoo_daily": "Yahooの日足を返す"},
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"df": "日足(価格が0以下の行を除く)"}
# }
def yahoo_daily(symbol: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DATA / 'yahoo_aux.sqlite3'}?mode=ro", uri=True)
    df = pd.read_sql(
        "select start_ms t, cast(open as real) o, cast(high as real) h, cast(low as real) l, "
        "cast(close as real) c from bars where source='yahoo_1d' and symbol=? order by start_ms",
        con,
        params=(symbol,),
    )
    return df[(df["c"] > 0) & (df["o"] > 0) & (df["h"] > 0) & (df["l"] > 0)].reset_index(drop=True)


# {
#   "責務": {"build_streams": "銘柄×手法の流れを作る"},
#   "処理": ["銘柄ごとに日足を読み、手法ごとに向きと費用後の損益を求め、日ごとに足す"],
#   "引数": {"names": "手法の名前"},
#   "戻り値": {"streams": "Streamの一覧(取引の無い流れは除く)"}
# }
def build_streams(names) -> list[Stream]:
    sources = {"cbBTC": coinbase_daily("BTC"), "cbETH": coinbase_daily("ETH")}
    for sym in ("BTC", "ETH", "XRP", "SOL"):
        sources[f"gmo{sym}"] = gmo_daily(sym)
    for sym in EQ_SYMBOLS:
        sources[sym] = yahoo_daily(sym)
    out: list[Stream] = []
    for asset, df in sources.items():
        series = to_series(df)
        for name, pos in literature_positions(series, names).items():
            pnl = position_pnl_bp(series.close, pos, COST_BP)
            held = np.concatenate([[0.0], pos[:-1]])
            # 持っていた足の日にだけ「取引あり」とする。損益は全日で足す
            ts = series.ts_ms
            stream = streams_from_trades(f"lit:{name}:{asset}", f"lit:{name}", ts, pnl)
            active = np.bincount(
                np.unique((ts + _DAY_SHIFT) // _DAY, return_inverse=True)[1],
                (held != 0).astype(float),
            )
            if active.sum() == 0:
                continue
            out.append(
                Stream(stream.name, stream.group, stream.days, stream.pnl_bp, active.astype(int))
            )
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1])
    streams = build_streams(LITERATURE_NAMES)
    save_streams(streams, target)
    print(f"{len(streams)}本の流れを保存しました: {target}")
    if len(sys.argv) > 2:
        merged = streams + load_streams(Path(sys.argv[2]))
        merged_path = target.with_suffix(".merged.csv")
        save_streams(merged, merged_path)
        print(f"既存と合わせた{len(merged)}本を保存しました: {merged_path}")
