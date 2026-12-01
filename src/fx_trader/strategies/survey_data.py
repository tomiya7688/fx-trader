# ruff: noqa: E501
# {
#   "責務": {"survey_data": "調査(docs/features/survey-log.md)で試す手法の入力データを読む。Binanceの先物の公開アーカイブ(zip)と、GMO・FXCMの1分足を、配列にして作業場所へ保存して再利用する"},
#   "補足": [
#     "作業場所は環境変数 FX_SURVEY_WORK(既定 /tmp/fx_survey)。data/ には書かない",
#     "Binanceのzipは data.binance.vision の先物(um)の月次(fundingRate、premiumIndexKlines、klines)と日次(metrics)",
#     "時刻はすべてUTCミリ秒。足の時刻は足の始まり。特徴は足の終わり(+60秒)に使える"
#   ]
# }
import io
import os
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

MIN_MS = 60_000
DB_PATH = Path("data/fx_trader.sqlite3")


# {
#   "責務": {"work_dir": "作業場所のパスを返す(なければ作る)"},
#   "戻り値": {"path": "Path"}
# }
def work_dir() -> Path:
    p = Path(os.environ.get("FX_SURVEY_WORK", "/tmp/fx_survey"))
    p.mkdir(parents=True, exist_ok=True)
    return p


# {
#   "責務": {"_read_zip_csv": "zipの中の1つのCSVをDataFrameにする。ヘッダの有無の両方に対応"},
#   "引数": {"path": "zipのパス"},
#   "戻り値": {"df": "DataFrame(空の時はNone)"}
# }
def _read_zip_csv(path: Path):
    try:
        with zipfile.ZipFile(path) as z:
            raw = z.read(z.namelist()[0])
    except zipfile.BadZipFile, OSError:
        return None
    df = pd.read_csv(io.BytesIO(raw))
    if df.columns[0].lstrip("-").isdigit():
        # 古いファイルはヘッダが無い。列名を位置で付け直す
        names = {
            12: [
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_volume",
                "count",
                "taker_buy_volume",
                "taker_buy_quote_volume",
                "ignore",
            ],
            3: ["calc_time", "funding_interval_hours", "last_funding_rate"],
        }.get(df.shape[1])
        if names is None:
            return None
        df = pd.read_csv(io.BytesIO(raw), header=None, names=names)
    return df


# {
#   "責務": {"load_perp": "Binance先物の1分足・プレミアム・資金調達率・建玉を銘柄ごとに読み、1分の表にそろえる"},
#   "引数": {"sym": "例 BTCUSDT", "raw_dir": "zipの置き場"},
#   "戻り値": {"df": "index=足の始まり(UTCミリ秒)。列 close、volume、taker_buy、count、prem、funding、oi、oi_value、top_ls、acc_ls、taker_ls"},
#   "副作用": {"ファイル": "作業場所にpickleを作る"}
# }
def load_perp(sym: str, raw_dir: Path) -> pd.DataFrame:
    cache = work_dir() / f"perp_{sym}.pkl"
    if cache.exists():
        cached = pd.read_pickle(cache)
        if cached["oi"].notna().sum() > 1000:
            return cached
        # 建玉などの列が空の古い保存。metricsだけ読み直して足す
        parts = {"uk": [], "pm": [], "fr": [], "mt": []}
        for f in sorted(raw_dir.glob(f"mt_{sym}_*.zip")):
            df = _read_zip_csv(f)
            if df is not None and len(df):
                parts["mt"].append(df)
        return _add_metrics(cached, parts["mt"], cache)
    parts = {"uk": [], "pm": [], "fr": [], "mt": []}
    for f in sorted(raw_dir.glob(f"*_{sym}_*.zip")):
        kind = f.name[:2]
        df = _read_zip_csv(f)
        if df is not None and len(df):
            parts[kind].append(df)
    for k in ("uk", "pm"):
        parts[k] = [d.dropna(subset=["open_time"]).astype({"open_time": "int64"}) for d in parts[k]]
    kl = pd.concat(parts["uk"]).drop_duplicates("open_time").set_index("open_time").sort_index()
    out = pd.DataFrame(
        {
            "close": kl["close"], "volume": kl["volume"], "taker_buy": kl["taker_buy_volume"],
            "count": kl["count"],
        }
    )  # fmt: skip
    if parts["pm"]:
        pm = pd.concat(parts["pm"]).drop_duplicates("open_time").set_index("open_time")
        out["prem"] = pm["close"]
    if parts["fr"]:
        fr = pd.concat(parts["fr"]).drop_duplicates("calc_time").set_index("calc_time")
        # 資金調達率は精算の時刻から次の精算まで有効。1分の表へ前方埋めする
        fr.index = fr.index.astype("int64")
        out["funding"] = (
            fr["last_funding_rate"].reindex(out.index.union(fr.index)).ffill().reindex(out.index)
        )
    out.index = out.index.astype("int64")
    out.index.name = "ts"
    return _add_metrics(out, parts["mt"], cache)


# {
#   "責務": {"_add_metrics": "日次のmetrics(建玉、買い売り比)を1分の表へ足して保存する"},
#   "引数": {"out": "1分の表", "mt_parts": "metricsのDataFrameの一覧", "cache": "保存先"},
#   "戻り値": {"df": "列を足した表"},
#   "副作用": {"ファイル": "pickleを書く"}
# }
def _add_metrics(out: pd.DataFrame, mt_parts, cache: Path) -> pd.DataFrame:
    if mt_parts:
        mt = pd.concat(mt_parts)
        ts = (
            pd.to_datetime(mt["create_time"], utc=True)
            .astype("datetime64[ms, UTC]")
            .astype("int64")
        )
        mt = mt.assign(ts=ts.astype("int64")).drop_duplicates("ts").set_index("ts").sort_index()
        mt.index = mt.index.astype("int64")
        # 5分ごとの値は、その時刻の終わりに確定したものとして、次の1分から使う
        cols = {
            "sum_open_interest": "oi", "sum_open_interest_value": "oi_value",
            "count_toptrader_long_short_ratio": "top_ls", "count_long_short_ratio": "acc_ls",
            "sum_taker_long_short_vol_ratio": "taker_ls",
        }  # fmt: skip
        for src, dst in cols.items():
            if src in mt:
                out[dst] = (
                    mt[src].reindex(out.index.union(mt.index)).ffill(limit=10).reindex(out.index)
                )
    out.to_pickle(cache)
    return out


# {
#   "責務": {"load_gmo_close": "GMO暗号資産の1分足の終値(約定価格)を読む"},
#   "引数": {"sym": "BTC、ETH、XRP、SOL"},
#   "戻り値": {"s": "Series(index=足の始まり、値=終値)"},
#   "副作用": {"ファイル": "作業場所にpickleを作る(DBは読み取り専用で開く)"}
# }
def load_gmo_close(sym: str) -> pd.Series:
    cache = work_dir() / f"gmo_{sym}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    uri = f"file:{DB_PATH}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=120)) as c:
        rows = c.execute(
            "select start_ms, close from bars where source='gmo_crypto' and symbol=? "
            "and timeframe='1m' and price_type='trade' order by start_ms",
            (sym,),
        ).fetchall()
    s = pd.Series([float(r[1]) for r in rows], index=[r[0] for r in rows], name=sym)
    s.index.name = "ts"
    s = s[~s.index.duplicated()]
    s.to_pickle(cache)
    return s


# {
#   "責務": {"load_fx": "FXCMの円クロスの1分足の買値(ask)と売値(bid)の終値を読み、1時間に集約せず1分のまま返す"},
#   "引数": {"sym": "例 USD_JPY"},
#   "戻り値": {"df": "index=足の始まり。列 bid、ask(終値)"},
#   "副作用": {"ファイル": "作業場所にpickleを作る"}
# }
def load_fx(sym: str) -> pd.DataFrame:
    cache = work_dir() / f"fx_{sym}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    uri = f"file:{DB_PATH}?mode=ro"
    cols = {}
    with closing(sqlite3.connect(uri, uri=True, timeout=120)) as c:
        for pt in ("bid", "ask"):
            rows = c.execute(
                "select start_ms, close from bars where source='fxcm' and symbol=? "
                "and timeframe='1m' and price_type=? order by start_ms",
                (sym, pt),
            ).fetchall()
            s = pd.Series([float(r[1]) for r in rows], index=[r[0] for r in rows])
            cols[pt] = s[~s.index.duplicated()]
    df = pd.DataFrame(cols).dropna()
    df.index.name = "ts"
    df.to_pickle(cache)
    return df


# {
#   "責務": {"load_events": "外部の指標発表(FOMC、雇用統計、CPIなど)の時刻を読む"},
#   "引数": {"kinds": "種類の一覧"},
#   "戻り値": {"ts": "UTCミリ秒の配列(昇順)"}
# }
def load_events(kinds) -> np.ndarray:
    uri = "file:data/external.sqlite3?mode=ro"
    q = ",".join("?" for _ in kinds)
    with closing(sqlite3.connect(uri, uri=True, timeout=60)) as c:
        rows = c.execute(
            f"select ts_ms from events where kind in ({q}) order by ts_ms", list(kinds)
        ).fetchall()
    return np.array([r[0] for r in rows], dtype=np.int64)
