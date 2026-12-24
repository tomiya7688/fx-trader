# ruff: noqa: E501
# {
#   "責務": {"commodity_lib": "金・連動トークン・ドル円・DAI・暗号資産の分足を、UTCの分(整数)と終値の組へそろえて読む研究用の部品(キャッシュつき)"},
#   "補足": ["時刻は『UTCのエポック分』。Binanceの2025年以降の現物は時刻がマイクロ秒なので桁で見分ける", "HistDataの時刻は実測でニューヨーク現地時間(夏時間あり)なので、UTCに直す(冬+5時間・夏+4時間)", "GMOの約定CSVの時刻はUTC", "欠けた分は補間しない(取引の無い時間は『存在しない』)"]
# }
import glob
import gzip
import io
import sqlite3
import zipfile
from pathlib import Path

import numpy as np

DATA = Path("/tmp/w/data")
CACHE = (
    Path(__file__).resolve().parents[2] / "data" / "research_cache"
)  # 一時の /tmp は使わず、data/ の中(gitignore済み)
REPO = Path(__file__).resolve().parents[2]  # リポジトリの根(設定の data/ と同じ場所)
DB = (REPO / "data" / "fx_trader.sqlite3").as_posix()


# {
#   "責務": {"_cached": "計算結果を npz に置き、あればそれを返す"},
#   "引数": {"name": "キャッシュ名", "fn": "作る関数(分の配列と値の配列を返す)"},
#   "戻り値": {"pair": "(分の配列, 値の配列)"}
# }
def _cached(name, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.npz"
    if p.exists():
        z = np.load(p)
        return z["m"], z["v"]
    m, v = fn()
    np.savez(p, m=m, v=v)
    return m, v


# {
#   "責務": {"_dedupe": "分で並べ、同じ分は最後の値を残す"},
#   "引数": {"m": "分", "v": "値"},
#   "戻り値": {"pair": "並べ直した(分, 値)"}
# }
def _dedupe(m, v):
    o = np.argsort(m, kind="stable")
    m, v = m[o], v[o]
    keep = np.r_[m[1:] != m[:-1], True]
    return m[keep], v[keep]


# {
#   "責務": {"binance_1m": "Binanceの1分足(月次・日次zip)を読み、終値を返す"},
#   "引数": {"kind": "spot か futures_um", "sym": "銘柄"},
#   "戻り値": {"pair": "(UTC分, 終値)"}
# }
def binance_1m(kind: str, sym: str):
    def make():
        ms, cs = [], []
        for f in sorted(glob.glob(str(DATA / "binance" / kind / sym / "*.zip"))):
            with zipfile.ZipFile(f) as z:
                raw = z.read(z.namelist()[0]).decode()
            for ln in raw.splitlines():
                p = ln.split(",")
                if not p[0][:1].isdigit():
                    continue
                t = int(p[0])
                t = t // 1000 if t > 10**14 else t  # マイクロ秒をミリ秒へ
                ms.append(t // 60000)
                cs.append(float(p[4]))
        return _dedupe(np.array(ms, dtype=np.int64), np.array(cs))

    return _cached(f"bn_{kind}_{sym}", make)


# {
#   "責務": {"_in_dst": "ニューヨークの現地の日付・時が、夏時間(3月の第2日曜2時〜11月の第1日曜2時)か"},
#   "引数": {"days": "現地の日付のエポック日", "hour": "現地の時", "year": "年"},
#   "戻り値": {"flag": "夏時間ならTrue"}
# }
def _in_dst(days: int, hour: int, year: int) -> bool:
    key = year
    if key not in _DST:
        mar1 = int(np.datetime64(f"{year}-03-01", "D").astype("int64"))
        nov1 = int(np.datetime64(f"{year}-11-01", "D").astype("int64"))
        first_sun = lambda d: d + (6 - (d + 3) % 7) % 7  # noqa: E731
        _DST[key] = (first_sun(mar1) + 7, first_sun(nov1))
    a, b = _DST[key]
    return (days > a or (days == a and hour >= 2)) and (days < b or (days == b and hour < 1))


_DST: dict = {}


# {
#   "責務": {"gold_spot_1m": "HistDataのXAUUSD(ドル/オンス)の1分足終値をUTC分で返す"},
#   "戻り値": {"pair": "(UTC分, 終値)"}
# }
def gold_spot_1m():
    def make():
        ms, cs = [], []
        for f in sorted(glob.glob(str(DATA / "histdata" / "xauusd" / "*.zip"))):
            with zipfile.ZipFile(f) as z:
                name = [n for n in z.namelist() if n.endswith(".csv")][0]
                raw = z.read(name).decode()
            for ln in raw.splitlines():
                p = ln.split(";")
                if len(p) < 5:
                    continue
                s = p[0]
                # 時刻はニューヨークの現地時間(夏時間あり。実測で、夏は固定ESTだと1時間ずれる)。UTCのエポック分へ直す
                days = int(np.datetime64(f"{s[0:4]}-{s[4:6]}-{s[6:8]}", "D").astype("int64"))
                loc = days * 1440 + int(s[9:11]) * 60 + int(s[11:13])
                mins = loc + (240 if _in_dst(days, int(s[9:11]), int(s[0:4])) else 300)
                ms.append(mins)
                cs.append(float(p[4]))
        return _dedupe(np.array(ms, dtype=np.int64), np.array(cs))

    return _cached("gold_hd", make)


# {
#   "責務": {"fxcm_1m": "FXCMの1分足(DBのbars)の終値をUTC分で返す"},
#   "引数": {"sym": "USD_JPY など", "source": "fxcm / gmo_crypto / gmo_fx"},
#   "戻り値": {"pair": "(UTC分, 終値)"}
# }
def db_1m(source: str, sym: str):
    def make():
        c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)  # 記録中のDBなので immutable は使わない
        # 気配の取得元は買値と売値の中値、暗号資産は約定の足だけを使う(混ぜない)
        kinds = "('trade')" if source == "gmo_crypto" else "('bid','ask')"
        rows = c.execute(
            "select start_ms, avg(cast(close as real)) from bars where source=? and symbol=?"
            f" and timeframe='1m' and price_type in {kinds}"
            " group by start_ms having count(*)=? order by start_ms",
            (source, sym, 1 if source == "gmo_crypto" else 2),
        ).fetchall()
        a = np.array(rows, dtype=np.float64)
        return _dedupe((a[:, 0] // 60000).astype(np.int64), a[:, 1])

    return _cached(f"db_{source}_{sym}", make)


# {
#   "責務": {"dai_ticks": "GMOのDAI(円建て)の約定を、UTC秒と価格で返す"},
#   "戻り値": {"pair": "(UTC秒, 価格)"}
# }
def dai_ticks():
    def make():
        ts, ps = [], []
        for f in sorted(glob.glob(str(DATA / "gmo" / "DAI" / "*.csv.gz"))):
            for ln in gzip.open(f, "rt").read().splitlines()[1:]:
                p = ln.split(",")
                ts.append(np.datetime64(p[4].replace(" ", "T"), "ms").astype("int64") / 1000.0)
                ps.append(float(p[3]))
        o = np.argsort(ts, kind="stable")
        return np.array(ts)[o], np.array(ps)[o]

    return _cached("dai_ticks", make)


# {
#   "責務": {"last_per_minute": "秒つきの約定を、分ごとの最後の価格にする"},
#   "引数": {"t": "UTC秒", "p": "価格"},
#   "戻り値": {"pair": "(UTC分, 最後の価格)"}
# }
def last_per_minute(t, p):
    m = (np.asarray(t) // 60).astype(np.int64)
    keep = np.r_[m[1:] != m[:-1], True]
    return m[keep], np.asarray(p)[keep]


# {
#   "責務": {"align": "複数の(分, 値)を、共通の分の格子(全部がある分)にそろえる"},
#   "引数": {"series": "(分, 値)の並び"},
#   "戻り値": {"out": "(共通の分, 値の配列の並び)"}
# }
def align(*series):
    common = series[0][0]
    for m, _ in series[1:]:
        common = np.intersect1d(common, m, assume_unique=True)
    vals = [v[np.searchsorted(m, common)] for m, v in series]
    return common, vals


# {
#   "責務": {"yahoo_json": "Yahooのチャート応答(日足)を、日付・始値・終値の配列にする"},
#   "引数": {"path": "jsonのパス"},
#   "戻り値": {"rows": "(日付文字列, 始値, 終値)の一覧。読めなければ空"}
# }
def yahoo_json(path):
    import json

    try:
        r = json.load(open(path))["chart"]["result"][0]
    except Exception:
        return []
    off = r["meta"].get("gmtoffset", 0)
    q = r["indicators"]["quote"][0]
    out = []
    for i, t in enumerate(r["timestamp"]):
        if q["close"][i] is None or q["open"][i] is None:
            continue
        d = str(np.datetime64(int(t) + off, "s"))[:10]
        out.append((d, q["open"][i], q["close"][i]))
    return out
