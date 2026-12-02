# {
#   "責務": {
#     "yahoo_daily": "指数・変動指数・金利・商品・個別株・ETFの日足を、Yahoo Financeの公開チャートAPIから1銘柄ずつ取り、作業用のSQLiteへ保存する部品(指数の場面の研究用)"
#   },
#   "補足": [
#     "非公式APIで、本人の研究にだけ使います。UAは fx-trader-research で、個人情報を入れません",
#     "429が出たら待って再試行し、使い切ったら銘柄を『取れなかった』として記録します(止まらず次へ進む)",
#     "日足の時刻は、その市場の現地の日付の0時(UTC秒)で返るため、日付(YYYY-MM-DD)へ直して保存します。確定時刻は macro_context.timing で別に決めます"
#   ]
# }
import json
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from fx_trader.sources.yahoo import EVENTS, split_factors

USER_AGENT = "fx-trader-research"
BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
# 429の後に待つ秒数(使い切ったら諦める)
BACKOFF_S = (20.0, 60.0, 120.0, 240.0)
# 銘柄の間にあける秒数
GAP_S = 3.0
# 取れなかった扱いにする例外(整形ツールが括弧を外すため、定数にする)
_PARSE_ERRORS = (ValueError, KeyError, OSError)


# {
#   "責務": {"parse_chart": "チャートAPIのJSON文字列から、日付つきの日足(始値・高値・安値・終値・出来高)を取り出す"},
#   "処理": ["タイムスタンプを取引所の時差つきで現地日付へ直す", "分割の前の未調整の日は、分割の比で価格を割り出来高を掛ける(yahoo.split_factors)", "終値が欠けた日は捨てる", "同じ日付が重なったら後のものを使う"],
#   "引数": {"text": "APIの応答本文"},
#   "戻り値": {"rows": "(日付, 始値, 高値, 安値, 終値, 出来高)のリスト(古い順)"},
#   "エラー": {"ValueError": "結果が空、またはAPIがエラーを返した"}
# }
def parse_chart(text: str) -> list[tuple]:
    body = json.loads(text)["chart"]
    if body.get("error") or not body.get("result"):
        raise ValueError(f"チャートが空です: {body.get('error')}")
    res = body["result"][0]
    offset = int(res.get("meta", {}).get("gmtoffset", 0))
    ts = res.get("timestamp") or []
    q = res["indicators"]["quote"][0]
    # 分割の前の日を、分割の後の株数の単位へそろえる係数
    factors = split_factors(res, ts, q["close"])
    out: dict[str, tuple] = {}
    for i, t in enumerate(ts):
        c = q["close"][i]
        if c is None:
            continue
        d = datetime.fromtimestamp(int(t) + offset, tz=timezone.utc).strftime("%Y-%m-%d")
        f = factors[i]
        g = lambda k: (q[k][i] if q[k][i] is not None else c) / f  # noqa: E731
        out[d] = (d, g("open"), g("high"), g("low"), float(c) / f, (q["volume"][i] or 0) * f)
    return [out[k] for k in sorted(out)]


# {
#   "責務": {"fetch_daily": "1銘柄の日足を取る。429なら待って再試行する"},
#   "引数": {"symbol": "Yahooの記号(例 ^GSPC)", "range_": "取得範囲(既定 20y)"},
#   "戻り値": {"rows": "parse_chartの結果。取れなければ None"},
#   "副作用": ["HTTPS通信", "待機(sleep)"]
# }
def fetch_daily(symbol: str, range_: str = "20y"):
    url = f"{BASE_URL}{urllib.parse.quote(symbol)}?range={range_}&interval=1d&events={EVENTS}"
    for wait in (0.0, *BACKOFF_S):
        if wait:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=40) as r:
                return parse_chart(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None  # 記号が無い
            if e.code != 429:
                return None
        except _PARSE_ERRORS:
            return None
    return None


# {
#   "責務": {"save_daily": "日足をSQLiteへ保存する(同じ銘柄・日付は置き換え)"},
#   "引数": {"db": "SQLiteのパス", "symbol": "記号", "rows": "parse_chartの結果"},
#   "副作用": ["SQLiteへ書き込み"]
# }
def save_daily(db: Path, symbol: str, rows) -> None:
    con = sqlite3.connect(db)
    con.execute(
        "create table if not exists daily(symbol text, date text, open real, high real, low real, close real, volume real, primary key(symbol, date))"
    )
    con.executemany(
        "insert or replace into daily values(?,?,?,?,?,?,?)", [(symbol, *r) for r in rows]
    )
    con.commit()
    con.close()


# {
#   "責務": {"have_symbols": "作業用SQLiteに既にある記号と件数を返す(取り直しを避ける)"},
#   "引数": {"db": "SQLiteのパス"}, "戻り値": {"counts": "記号→件数"}
# }
def have_symbols(db: Path) -> dict[str, int]:
    if not Path(db).exists():
        return {}
    con = sqlite3.connect(db)
    try:
        return dict(con.execute("select symbol, count(*) from daily group by 1"))
    except sqlite3.OperationalError:
        return {}
    finally:
        con.close()
