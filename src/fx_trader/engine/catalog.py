# {
#   "責務": {"catalog": "手元の全系列(為替・暗号資産・株・指数・マクロ・Binance・COT・損益の流れ)を、名前・頻度・期間・確定時刻つきで登録し、日の格子(日本時間7:00境の取引日)へそろえて読む"},
#   "補足": [
#     "日の番号は integration.streams.trading_day と同じです(日本時間7:00に始まる取引日。UTC日付の0時=その暦日の番号)",
#     "取引日dの値は、翌日7:00(日本時間)に確定します。確定が遅い系列は extra_lag(日)で、さらに遅らせて使います(未来を使わないため)",
#     "5分格子(scan/*.npz)があるものは、重い1分足のDBを読まずにそこから日足を作ります"
#   ]
# }
import glob
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.streams import trading_day

DAY_SHIFT_MS = 2 * 3_600_000
DAY_MS = 86_400_000
GRID_MS = 300_000
# 日足の列(系列ごとに使う列だけ埋める)
DAILY_COLS = ("open", "high", "low", "close", "volume", "rv")
# 為替・暗号資産の5分格子の名前
SCAN_FX = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "NZD_JPY", "CAD_JPY")
SCAN_CRYPTO = ("BTC", "ETH", "SOL", "XRP")
BINANCE_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
BINANCE_METRICS = (
    "open_interest",
    "open_interest_value",
    "top_count_ls_ratio",
    "top_pos_ls_ratio",
    "global_ls_ratio",
    "taker_ls_vol_ratio",
)
ECB_RATES = ("ECB_DFR", "ECB_MLF", "ECB_MRO")


# {
#   "責務": {"SeriesSpec": "目録の1系列。名前・分類・元の頻度・種類・確定の遅れ・読み方を持つ"},
#   "フィールド": {
#     "name": "系列の一意な名前", "group": "分類(fx/crypto/equity/macro/binance/cot/stream)",
#     "freq": "元の頻度(1秒/1分/5分/8時間/日/週)", "kind": "price(収益)/level(水準・差分)/flow(量)/pnl(日損益)",
#     "extra_lag": "取引日dの値を使える日の遅れ(0なら d+1日の朝から)", "source": "読み方の種類",
#     "params": "読み方の引数", "confirm": "確定時刻の説明", "usable": "日の格子で使えるか(期間が短いものはFalse)"
#   }
# }
@dataclass(frozen=True)
class SeriesSpec:
    name: str
    group: str
    freq: str
    kind: str
    source: str
    params: dict = field(default_factory=dict)
    extra_lag: int = 0
    confirm: str = "取引日の終わり(翌日7:00)に確定"
    usable: bool = True


# {
#   "責務": {"date_to_day": "日付文字列(YYYY-MM-DD)を、取引日の番号(1970-01-01からの日数)に直す"},
#   "引数": {"dates": "日付文字列の配列"},
#   "戻り値": {"days": "整数の配列"}
# }
def date_to_day(dates) -> np.ndarray:
    return (
        pd.to_datetime(pd.Series(dates)).astype("datetime64[s]").astype("int64") // 86_400
    ).to_numpy()


# {
#   "責務": {"find_scratch": "作業用の場所(scratchpad)の候補を返す。環境変数 FX_TRADER_SCRATCH、または /tmp/claude-*/**/scratchpad で scan/ を持つ場所"},
#   "戻り値": {"paths": "候補のPathの一覧(新しい順)"}
# }
def find_scratch() -> list[Path]:
    import os

    found = []
    env = os.environ.get("FX_TRADER_SCRATCH")
    if env:
        found += [Path(p) for p in env.split(os.pathsep) if p]
    for p in glob.glob("/tmp/claude-*/*/*/scratchpad") + glob.glob("/tmp/claude-*/*/scratchpad"):
        found.append(Path(p))
    found = [p for p in found if (p / "scan").is_dir() or (p / "out").is_dir()]
    return sorted(set(found), key=lambda p: -p.stat().st_mtime)


# {
#   "責務": {"Paths": "データの置き場所の束(各sqlite3と作業用の場所)"},
#   "フィールド": {"data": "dataディレクトリ", "scratch": "作業用の場所(なければNone)"}
# }
@dataclass(frozen=True)
class Paths:
    data: Path
    scratch: Path | None = None

    # {
    #   "責務": {"db": "データ配下のSQLiteの絶対パスを返す(存在しなければNone)"},
    #   "引数": {"name": "例: external"}, "戻り値": {"path": "Pathまたは None"}
    # }
    def db(self, name: str) -> Path | None:
        p = self.data / f"{name}.sqlite3"
        return p if p.exists() else None


# {
#   "責務": {"build_catalog": "存在するデータだけを見て、登録する系列の一覧(SeriesSpec)を作る"},
#   "処理": ["5分格子・Yahoo・外部・Binance・COT・損益の流れの順に、存在を確認しながら登録する", "DBの中身の一覧は軽い問い合わせ(DISTINCTではなく小さい表)だけで取る"],
#   "引数": {"paths": "Paths", "max_streams": "損益の流れの登録数の上限(日数の多い順)"},
#   "戻り値": {"specs": "SeriesSpecの一覧"}
# }
def build_catalog(paths: Paths, max_streams: int = 80) -> list[SeriesSpec]:
    specs: list[SeriesSpec] = []
    scan = paths.scratch / "scan" if paths.scratch else None
    if scan and scan.is_dir():
        for s in SCAN_FX + SCAN_CRYPTO:
            if (scan / f"{s}.npz").exists():
                grp = "fx" if s in SCAN_FX else "crypto"
                specs.append(SeriesSpec(f"{grp}:{s}", grp, "5分", "price", "scan", {"sym": s}))
    # GMOの取扱い銘柄のうち5分格子に無いもの(DOGE・LTC)は、1分足のDBから日足を作る
    if paths.db("fx_trader"):
        for s in ("DOGE", "LTC"):
            specs.append(
                SeriesSpec(
                    f"crypto:{s}",
                    "crypto",
                    "1分",
                    "price",
                    "bars",
                    {"source": "gmo_crypto", "symbol": s, "price_type": "trade"},
                )
            )
    yahoo = paths.db("yahoo_aux")
    if yahoo:
        con = sqlite3.connect(f"file:{yahoo}?mode=ro", uri=True)
        syms = (
            [r[0] for r in con.execute("select distinct symbol from bars where source='yahoo_1d'")]
            if _has(con, "bars")
            else []
        )
        con.close()
        for s in syms:
            grp = "equity" if not s.startswith("^") and "=" not in s and "-" not in s else "macro"
            specs.append(SeriesSpec(f"yahoo:{s}", grp, "日", "price", "yahoo", {"symbol": s}))
    ext = paths.db("external")
    if ext:
        for sid, src, lag, kind in (
            ("BTC-USD_close", "coinbase", 1, "price"),
            ("ETH-USD_close", "coinbase", 1, "price"),
            ("BTC-USD_volume", "coinbase", 1, "flow"),
            ("ETH-USD_volume", "coinbase", 1, "flow"),
            ("stablecoin_total_usd", "defillama", 1, "level"),
            ("crypto_fng", "fng", 1, "level"),
        ):
            note = "UTC日の終わり(日本時間9:00)に確定。7:00より遅いので1日遅らせる"
            specs.append(
                SeriesSpec(
                    f"ext:{src}:{sid}",
                    "macro" if src != "coinbase" else "crypto",
                    "日",
                    kind,
                    "ext",
                    {"source": src, "series_id": sid},
                    lag,
                    note,
                )
            )
        for sid in ("EURUSD", "EURJPY", "EURGBP", "EURCHF", "EURAUD", "EURCAD", "EURNZD", "EURCNY"):
            specs.append(
                SeriesSpec(
                    f"ext:ecb:{sid}",
                    "fx",
                    "日",
                    "price",
                    "ext",
                    {"source": "ecb", "series_id": sid},
                    0,
                    "欧州中央銀行の参照レート(CET14:15頃)。取引日の内に確定",
                )
            )
        for sid in ECB_RATES:
            specs.append(
                SeriesSpec(
                    f"ext:ecb:{sid}",
                    "macro",
                    "日",
                    "level",
                    "ext",
                    {"source": "ecb", "series_id": sid},
                )
            )
        specs += _cot_specs(ext)
    bn = paths.db("binance")
    if bn:
        for s in BINANCE_SYMBOLS:
            b = s[:-4]
            specs.append(
                SeriesSpec(
                    f"bn:{b}:spot",
                    "binance",
                    "1分",
                    "price",
                    "bn_klines",
                    {"symbol": s, "col": "close"},
                )
            )
            specs.append(
                SeriesSpec(
                    f"bn:{b}:quote_volume",
                    "binance",
                    "1分",
                    "flow",
                    "bn_klines",
                    {"symbol": s, "col": "quote_volume"},
                )
            )
            specs.append(
                SeriesSpec(
                    f"bn:{b}:trades",
                    "binance",
                    "1分",
                    "flow",
                    "bn_klines",
                    {"symbol": s, "col": "trades"},
                )
            )
            specs.append(
                SeriesSpec(
                    f"bn:{b}:taker_buy_ratio",
                    "binance",
                    "1分",
                    "level",
                    "bn_klines",
                    {"symbol": s, "col": "taker_ratio"},
                )
            )
            for m in BINANCE_METRICS:
                specs.append(
                    SeriesSpec(
                        f"bn:{b}:{m}",
                        "binance",
                        "5分",
                        "level",
                        "bn_metrics",
                        {"symbol": s, "col": m},
                    )
                )
            specs.append(
                SeriesSpec(
                    f"bn:{b}:funding", "binance", "8時間", "level", "bn_funding", {"symbol": s}
                )
            )
        # 板・約定・プレミアム・先物の1分足は1週間〜1か月しかなく、日の格子では使えない(目録には載せる)
        for t, f in (
            ("um_bookdepth_5m", "5分"),
            ("spot_aggtrades_1m", "1分"),
            ("um_premium_1m", "1分"),
            ("um_klines_1m", "1分"),
        ):
            specs.append(
                SeriesSpec(
                    f"bn:BTC:{t}",
                    "binance",
                    f,
                    "level",
                    "short",
                    {"table": t},
                    usable=False,
                    confirm="期間が短く日の格子では使わない",
                )
            )
    if paths.scratch:
        specs += _stream_specs(paths, max_streams)
    return specs


# {
#   "責務": {"_has": "SQLiteにその表があるか"},
#   "引数": {"con": "接続", "table": "表名"}, "戻り値": {"ok": "真偽"}
# }
def _has(con, table: str) -> bool:
    return con.execute("select 1 from sqlite_master where name=?", (table,)).fetchone() is not None


# {
#   "責務": {"_cot_specs": "CFTCの建玉(週次)の系列を登録する。投機筋・資産運用・ディーラーの純ポジション比と建玉"},
#   "補足": ["火曜の値が金曜(日本時間では土曜早朝)に出るので、日付に3日足した後に使う(extra_lag=3)"],
#   "引数": {"ext": "external.sqlite3のパス"}, "戻り値": {"specs": "SeriesSpecの一覧"}
# }
def _cot_specs(ext: Path) -> list[SeriesSpec]:
    con = sqlite3.connect(f"file:{ext}?mode=ro", uri=True)
    codes = (
        [r for r in con.execute("select distinct code,name from cot")] if _has(con, "cot") else []
    )
    con.close()
    out = []
    for code, name in codes:
        for m in ("net_lev", "net_asset", "oi"):
            out.append(
                SeriesSpec(
                    f"cot:{name}:{m}",
                    "cot",
                    "週",
                    "level",
                    "cot",
                    {"code": code, "col": m},
                    3,
                    "火曜の値を金曜15:30(米東部)に公表=日本時間の土曜早朝。日付から3日遅らせる",
                )
            )
    return out


# {
#   "責務": {"_stream_files": "日の損益の流れのCSV(stream,day,pnl_bp)の候補を返す"},
#   "引数": {"paths": "Paths"}, "戻り値": {"files": "Pathの一覧(重複する流れ名は先のファイルを採用)"}
# }
def _stream_files(paths: Paths) -> list[Path]:
    files = []
    files += sorted((paths.data).glob("streams_*.csv"))
    if paths.scratch:
        files += (
            [paths.scratch / "streams_cr_fx.csv"]
            + sorted((paths.scratch / "out").glob("streams_*.csv"))
            + sorted((paths.scratch / "mr").glob("streams_*.csv"))
        )
    return [f for f in files if f.exists()]


# {
#   "責務": {"load_stream_table": "損益の流れのCSVをすべて読み、流れ名ごとの日損益の表(day×stream)にする。tick/ll6_trades.csv(秒の約定の損益)は日に合算して加える"},
#   "引数": {"paths": "Paths"},
#   "戻り値": {"table": "DataFrame(index=取引日の番号, columns=流れ名, 値=損益bp。取引の無い日はNaN)"}
# }
def load_stream_table(paths: Paths) -> pd.DataFrame:
    frames: dict[str, pd.Series] = {}
    for f in _stream_files(paths):
        df = pd.read_csv(f, usecols=["stream", "day", "pnl_bp"])
        for name, g in df.groupby("stream"):
            frames.setdefault(f"pnl:{name}", g.groupby("day").pnl_bp.sum())
    if paths.scratch and (paths.scratch / "tick" / "ll6_trades.csv").exists():
        t = pd.read_csv(paths.scratch / "tick" / "ll6_trades.csv")
        t["day"] = trading_day(t.ts_s.to_numpy() * 1000)
        for (sym, lag), g in t.groupby(["sym", "lag"]):
            frames.setdefault(f"pnl:ll6:{sym}:lag{lag}", g.groupby("day").pnl_bp.sum())
    return pd.DataFrame(frames).sort_index()


# {
#   "責務": {"_stream_specs": "損益の流れを、日数の多い順に上限まで目録に載せる"},
#   "引数": {"paths": "Paths", "max_streams": "上限"}, "戻り値": {"specs": "SeriesSpecの一覧"}
# }
def _stream_specs(paths: Paths, max_streams: int) -> list[SeriesSpec]:
    table = load_stream_table(paths)
    if table.empty:
        return []
    counts = table.count().sort_values(ascending=False)
    return [
        SeriesSpec(
            n,
            "stream",
            "秒" if ":ll6:" in n else "日",
            "pnl",
            "stream",
            {"name": n},
            0,
            "取引日の損益。翌日7:00に確定",
        )
        for n in counts[counts >= 60].index[:max_streams]
    ]


# {
#   "責務": {"load_daily": "1系列の日足(取引日×open/high/low/close/volume/rv)を読む"},
#   "処理": ["sourceごとの読み方で日に集約する(日本時間7:00境)", "最後の日が未確定(データの終わりが境の1時間以上手前)なら捨てる"],
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "この日以降だけ読む(差分の更新用。Noneは全部)", "stream_table": "損益の流れの表(省略時は読む)"},
#   "戻り値": {"df": "DataFrame(index=day, columns=DAILY_COLS)。空もありうる"}
# }
def load_daily(
    spec: SeriesSpec,
    paths: Paths,
    since_day: int | None = None,
    stream_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    fn = {
        "scan": _load_scan,
        "bars": _load_bars,
        "yahoo": _load_yahoo,
        "ext": _load_ext,
        "cot": _load_cot,
        "bn_klines": _load_bn_klines,
        "bn_metrics": _load_bn_metrics,
        "bn_funding": _load_bn_funding,
    }.get(spec.source)
    if spec.source == "stream":
        table = stream_table if stream_table is not None else load_stream_table(paths)
        s = table[spec.params["name"]].dropna()
        df = pd.DataFrame({"close": s})
    elif fn is None:
        return pd.DataFrame(columns=DAILY_COLS)
    else:
        df = fn(spec, paths, since_day)
    df = df.reindex(columns=DAILY_COLS).sort_index()
    df.index.name = "day"
    if since_day is not None:
        df = df[df.index >= since_day]
    return df


# {
#   "責務": {"_ro": "読み取り専用でSQLiteを開く"}, "引数": {"p": "パス"}, "戻り値": {"con": "接続"}
# }
def _ro(p: Path):
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=60)


# {
#   "責務": {"_load_scan": "5分格子(t0,close,volume,high,low)から日足を作る。rvは連続する格子の対数収益の二乗和の平方根"},
#   "補足": ["有効な足が24本(2時間)未満の日はNaN。最後の日は境の1時間以上手前で終わっていたら捨てる"],
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "未使用(全期間を読む。軽い)"}, "戻り値": {"df": "日足"}
# }
def _load_scan(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    z = np.load(paths.scratch / "scan" / f"{spec.params['sym']}.npz")
    t0 = int(z["t0"])
    close = z["close"].astype(float)
    n = len(close)
    ts = t0 + GRID_MS * np.arange(n, dtype=np.int64)
    day = trading_day(ts)
    ok = np.isfinite(close) & (close > 0)
    hi = z["high"].astype(float) if "high" in z.files else close
    lo = z["low"].astype(float) if "low" in z.files else close
    vol = z["volume"].astype(float) if "volume" in z.files else np.full(n, np.nan)
    df = pd.DataFrame(
        {
            "day": day,
            "close": np.where(ok, close, np.nan),
            "high": np.where(ok, hi, np.nan),
            "low": np.where(ok, lo, np.nan),
            "volume": vol,
        }
    )
    lr = np.full(n, np.nan)
    both = ok[1:] & ok[:-1]
    lr[1:][both] = np.log(close[1:][both] / close[:-1][both])
    df["r2"] = lr**2
    g = df.groupby("day")
    out = pd.DataFrame(
        {
            "open": g.close.first(),
            "high": g.high.max(),
            "low": g.low.min(),
            "close": g.close.last(),
            "volume": g.volume.sum(min_count=1),
            "rv": np.sqrt(g.r2.sum(min_count=1)),
            "cnt": g.close.count(),
        }
    )
    out = out[out.cnt >= 24].drop(columns="cnt")
    last_end = ts[-1] + GRID_MS
    last_day = int(trading_day(ts[-1]))
    if last_end < (last_day + 1) * DAY_MS - DAY_SHIFT_MS - 3_600_000 and last_day in out.index:
        out = out.drop(index=last_day)
    return out


# {
#   "責務": {"_day_sql": "SQLiteの ts_ms 列から取引日の番号を作る式"}, "引数": {"col": "列名"}, "戻り値": {"sql": "式"}
# }
def _day_sql(col: str) -> str:
    return f"cast(({col}+{DAY_SHIFT_MS})/{DAY_MS} as integer)"


# {
#   "責務": {"_load_bars": "fx_trader.sqlite3 の bars(1分足、文字列の価格)から日足を作る。rvは作らない"},
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "この日以降だけ読む"}, "戻り値": {"df": "日足"}
# }
def _load_bars(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    p = spec.params
    lo = (since_day * DAY_MS - DAY_SHIFT_MS) if since_day is not None else 0
    con = _ro(paths.db("fx_trader"))
    d = _day_sql("start_ms")
    q = (
        f"select {d} d, min(start_ms), max(start_ms), max(cast(high as real)), min(cast(low as real)), sum(cast(volume as real)), count(*) "
        f"from bars where source=? and symbol=? and timeframe='1m' and price_type=? and start_ms>=? group by d"
    )
    rows = con.execute(q, (p["source"], p["symbol"], p["price_type"], lo)).fetchall()
    first = {
        r[0]: r[1]
        for r in con.execute(
            f"select {d} d, cast(open as real), min(start_ms) from bars where source=? and symbol=? and timeframe='1m' and price_type=? and start_ms>=? group by d",
            (p["source"], p["symbol"], p["price_type"], lo),
        ).fetchall()
    }
    last = {
        r[0]: r[1]
        for r in con.execute(
            f"select {d} d, cast(close as real), max(start_ms) from bars where source=? and symbol=? and timeframe='1m' and price_type=? and start_ms>=? group by d",
            (p["source"], p["symbol"], p["price_type"], lo),
        ).fetchall()
    }
    con.close()
    df = pd.DataFrame(
        rows, columns=["day", "t_min", "t_max", "high", "low", "volume", "cnt"]
    ).set_index("day")
    df["open"] = pd.Series(first)
    df["close"] = pd.Series(last)
    df = df[df.cnt >= 24]
    return _drop_open_day(df, df.t_max.max() if len(df) else 0)


# {
#   "責務": {"_drop_open_day": "最後の日が未確定なら捨てる"}, "引数": {"df": "日足", "last_ms": "データの最後の時刻(ms)"}, "戻り値": {"df": "整えた日足"}
# }
def _drop_open_day(df: pd.DataFrame, last_ms) -> pd.DataFrame:
    if not len(df):
        return df
    last_day = int(trading_day(int(last_ms)))
    if (
        int(last_ms) + 60_000 < (last_day + 1) * DAY_MS - DAY_SHIFT_MS - 3_600_000
        and last_day in df.index
    ):
        df = df.drop(index=last_day)
    return df[[c for c in df.columns if c in DAILY_COLS]]


# {
#   "責務": {"_load_yahoo": "yahoo_aux.sqlite3 の日足(bars、timeframe='1m'の名前だが中身は日足)を読む"},
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "未使用"}, "戻り値": {"df": "日足"}
# }
def _load_yahoo(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    con = _ro(paths.db("yahoo_aux"))
    rows = con.execute(
        "select start_ms, cast(open as real), cast(high as real), cast(low as real), cast(close as real), cast(volume as real) "
        "from bars where source='yahoo_1d' and symbol=? order by start_ms",
        (spec.params["symbol"],),
    ).fetchall()
    con.close()
    df = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close", "volume"])
    df["day"] = trading_day(df.ms.to_numpy())
    df = df.drop(columns="ms").drop_duplicates("day", keep="last").set_index("day")
    df.loc[~(df.close > 0), :] = np.nan
    return df.dropna(subset=["close"]).assign(volume=lambda x: x.volume.where(x.volume > 0))


# {
#   "責務": {"_load_ext": "external.sqlite3 の series(日付×値)を日足(closeだけ)で読む"},
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "未使用"}, "戻り値": {"df": "日足"}
# }
def _load_ext(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    con = _ro(paths.db("external"))
    rows = con.execute(
        "select date, value from series where source=? and series_id=? order by date",
        (spec.params["source"], spec.params["series_id"]),
    ).fetchall()
    con.close()
    if not rows:
        return pd.DataFrame(columns=DAILY_COLS)
    d = pd.DataFrame(rows, columns=["date", "close"])
    d["day"] = date_to_day(d.date)
    return d.drop(columns="date").drop_duplicates("day", keep="last").set_index("day")


# {
#   "責務": {"_load_cot": "COTの週次を日の格子の番号(火曜の日付)で読む。net_lev=(投機筋の買い-売り)/建玉、net_asset=(資産運用の買い-売り)/建玉、oi=建玉"},
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "未使用"}, "戻り値": {"df": "日足(週の日付だけ値がある)"}
# }
def _load_cot(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    con = _ro(paths.db("external"))
    rows = con.execute(
        "select date, oi, lev_long, lev_short, asset_long, asset_short from cot where code=? order by date",
        (spec.params["code"],),
    ).fetchall()
    con.close()
    d = pd.DataFrame(rows, columns=["date", "oi", "ll", "ls", "al", "as_"])
    d["day"] = date_to_day(d.date)
    oi = d.oi.where(d.oi > 0)
    val = {"net_lev": (d.ll - d.ls) / oi, "net_asset": (d.al - d.as_) / oi, "oi": d.oi}[
        spec.params["col"]
    ]
    return (
        pd.DataFrame({"close": val.to_numpy()}, index=pd.Index(d.day))
        .dropna()
        .loc[lambda x: ~x.index.duplicated(keep="last")]
    )


# {
#   "責務": {"_load_bn_klines": "Binance現物の1分足を日に集約する。close/quote_volume/trades/taker_ratio(taker買い比率)"},
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "この日以降だけ"}, "戻り値": {"df": "日足"}
# }
def _load_bn_klines(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    sym, col = spec.params["symbol"], spec.params["col"]
    lo = (since_day * DAY_MS - DAY_SHIFT_MS) if since_day is not None else 0
    con = _ro(paths.db("binance"))
    d = _day_sql("ts_ms")
    if col == "close":
        q = f"select {d} d, max(high), min(low), sum(volume), max(ts_ms), count(*) from spot_klines_1m where symbol=? and ts_ms>=? group by d"
        rows = con.execute(q, (sym, lo)).fetchall()
        o = {
            r[0]: r[1]
            for r in con.execute(
                f"select {d} d, open, min(ts_ms) from spot_klines_1m where symbol=? and ts_ms>=? group by d",
                (sym, lo),
            ).fetchall()
        }
        c = {
            r[0]: r[1]
            for r in con.execute(
                f"select {d} d, close, max(ts_ms) from spot_klines_1m where symbol=? and ts_ms>=? group by d",
                (sym, lo),
            ).fetchall()
        }
        con.close()
        df = pd.DataFrame(rows, columns=["day", "high", "low", "volume", "t_max", "cnt"]).set_index(
            "day"
        )
        df["open"], df["close"] = pd.Series(o), pd.Series(c)
        df = df[df.cnt >= 600]
        return _drop_open_day(df, df.t_max.max() if len(df) else 0)
    expr = {
        "quote_volume": "sum(quote_volume)",
        "trades": "sum(trades)",
        "taker_ratio": "sum(taker_buy_quote)/nullif(sum(quote_volume),0)",
    }[col]
    rows = con.execute(
        f"select {d} d, {expr}, count(*), max(ts_ms) from spot_klines_1m where symbol=? and ts_ms>=? group by d",
        (sym, lo),
    ).fetchall()
    con.close()
    df = pd.DataFrame(rows, columns=["day", "close", "cnt", "t_max"]).set_index("day")
    df = df[df.cnt >= 600]
    return _drop_open_day(df, df.t_max.max() if len(df) else 0)


# {
#   "責務": {"_load_bn_metrics": "Binance先物の5分の指標(建玉・長短比・taker比)を日平均で読む"},
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "この日以降だけ"}, "戻り値": {"df": "日足"}
# }
def _load_bn_metrics(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    col = spec.params["col"]
    lo = (since_day * DAY_MS - DAY_SHIFT_MS) if since_day is not None else 0
    con = _ro(paths.db("binance"))
    rows = con.execute(
        f"select {_day_sql('ts_ms')} d, avg({col}), count(*), max(ts_ms) from um_metrics_5m where symbol=? and ts_ms>=? group by d",
        (spec.params["symbol"], lo),
    ).fetchall()
    con.close()
    df = pd.DataFrame(rows, columns=["day", "close", "cnt", "t_max"]).set_index("day")
    df = df[df.cnt >= 100]
    return _drop_open_day(df, df.t_max.max() if len(df) else 0)


# {
#   "責務": {"_load_bn_funding": "Binance先物の資金調達率を、取引日ごとの合計(日の調達率)にして読む"},
#   "引数": {"spec": "SeriesSpec", "paths": "Paths", "since_day": "未使用"}, "戻り値": {"df": "日足"}
# }
def _load_bn_funding(spec: SeriesSpec, paths: Paths, since_day=None) -> pd.DataFrame:
    con = _ro(paths.db("binance"))
    rows = con.execute(
        f"select {_day_sql('ts_ms')} d, sum(rate), count(*), max(ts_ms) from um_funding_rate where symbol=? group by d",
        (spec.params["symbol"],),
    ).fetchall()
    con.close()
    df = pd.DataFrame(rows, columns=["day", "close", "cnt", "t_max"]).set_index("day")
    df = df[df.cnt >= 2]
    return df[["close"]]


# {
#   "責務": {"load_events": "external.sqlite3 の events(NFP・CPI・FOMC・日銀・ECB・BOE)を、種類ごとの取引日の番号の配列にする。予定は事前に分かるので、未来の予定も使ってよい"},
#   "引数": {"paths": "Paths"}, "戻り値": {"events": "{種類: 昇順の取引日の配列}"}
# }
def load_events(paths: Paths) -> dict[str, np.ndarray]:
    p = paths.db("external")
    if not p:
        return {}
    con = _ro(p)
    rows = con.execute("select kind, ts_ms from events order by ts_ms").fetchall()
    con.close()
    out: dict[str, list[int]] = {}
    for k, ts in rows:
        out.setdefault(k, []).append(int(trading_day(ts)))
    return {k: np.unique(v) for k, v in out.items()}
