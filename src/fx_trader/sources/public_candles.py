# ruff: noqa: E501
# {
#   "責務": {
#     "public_candles": "取引所の公開ローソク足(Binance公開API、Hyperliquid)を取得し、CSVへ保存・読込する。関係の洗い出しの測定(relationship_scan)の入力用"
#   },
#   "補足": [
#     "個人利用の調査用。再配布しない。UAは fx-trader-research、個人情報は入れない",
#     "Binanceは data-api.binance.vision(市場データ専用の公開口)を使う。api.binance.com は居住地域により451で拒否される",
#     "Hyperliquidの candleSnapshot は直近5000本までしか返らない(1時間足で約7か月)",
#     "CSVの列は t_ms,open,high,low,close,volume。時刻は足の開始(UTCミリ秒)"
#   ]
# }
import csv
import json
import time
import urllib.request
from pathlib import Path

USER_AGENT = "fx-trader-research"
BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"
HYPERLIQUID_URL = "https://api.hyperliquid.xyz/info"
_INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "1h": 3_600_000, "1d": 86_400_000}
# リクエストの間隔(秒)
_GAP_S = 0.25


# {
#   "責務": {"parse_binance_klines": "BinanceのklinesのJSON配列を(開始ms, 始値, 高値, 安値, 終値, 出来高)に直す"},
#   "引数": {"rows": "APIの応答(配列の配列)"},
#   "戻り値": {"candles": "タプルのリスト(古い順のまま)"}
# }
def parse_binance_klines(rows: list) -> list[tuple]:
    return [
        (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in rows
    ]


# {
#   "責務": {"parse_hyperliquid_candles": "Hyperliquidのcandle配列を(開始ms, 始値, 高値, 安値, 終値, 出来高)に直す"},
#   "引数": {"rows": "APIの応答(辞書の配列。t,o,h,l,c,v)"},
#   "戻り値": {"candles": "タプルのリスト"}
# }
def parse_hyperliquid_candles(rows: list) -> list[tuple]:
    return [
        (int(r["t"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["v"]))
        for r in rows
    ]


# {
#   "責務": {"_http": "URLを取得して本文を返す。失敗は3回まで待って再試行する"},
#   "引数": {"req": "urllib.request.Request"},
#   "戻り値": {"body": "本文の文字列"},
#   "副作用": ["HTTPS通信", "待機(sleep)"],
#   "エラー": {"OSError": "3回とも失敗した時"}
# }
def _http(req: urllib.request.Request) -> str:
    last: Exception | None = None
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode()
        except OSError as e:  # 429や接続断。少し待って再試行する
            last = e
            time.sleep(2.0 * (k + 1))
    raise OSError(f"取得に失敗: {last}")


# {
#   "責務": {"fetch_binance": "Binanceの現物ローソク足を、開始から終了まで1000本ずつ取る"},
#   "引数": {"symbol": "例 PAXGUSDT", "interval": "1m/5m/1h/1d", "start_ms": "開始(UTCミリ秒)", "end_ms": "終了(未満)"},
#   "戻り値": {"candles": "重複なし・古い順のタプル。取れない銘柄は空"},
#   "副作用": ["HTTPS通信", "待機"]
# }
def fetch_binance(symbol: str, interval: str, start_ms: int, end_ms: int) -> list[tuple]:
    out: list[tuple] = []
    t = start_ms
    step = _INTERVAL_MS[interval]
    while t < end_ms:
        url = f"{BINANCE_URL}?symbol={symbol}&interval={interval}&startTime={t}&limit=1000"
        body = _http(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}))
        rows = parse_binance_klines(json.loads(body))
        if not rows:
            break
        out.extend(r for r in rows if r[0] < end_ms)
        t = rows[-1][0] + step
        time.sleep(_GAP_S)
    return out


# {
#   "責務": {"fetch_hyperliquid": "Hyperliquidの無期限先物のローソク足を取る(直近5000本まで)"},
#   "引数": {"coin": "例 xyz:GOLD", "interval": "1h など", "start_ms": "開始", "end_ms": "終了"},
#   "戻り値": {"candles": "タプルのリスト"},
#   "副作用": ["HTTPS通信"]
# }
def fetch_hyperliquid(coin: str, interval: str, start_ms: int, end_ms: int) -> list[tuple]:
    payload = {
        "type": "candleSnapshot",
        "req": {"coin": coin, "interval": interval, "startTime": start_ms, "endTime": end_ms},
    }
    req = urllib.request.Request(
        HYPERLIQUID_URL,
        data=json.dumps(payload).encode(),
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
    )
    return parse_hyperliquid_candles(json.loads(_http(req)))


# {
#   "責務": {"save_candles": "ローソク足をCSVへ保存する"},
#   "引数": {"candles": "タプルのリスト", "path": "保存先"},
#   "副作用": ["ファイルを書く"]
# }
def save_candles(candles: list[tuple], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", "open", "high", "low", "close", "volume"])
        w.writerows(candles)


# {
#   "責務": {"load_candles": "CSVからローソク足を読む"},
#   "引数": {"path": "CSVのパス"},
#   "戻り値": {"candles": "タプルのリスト。ファイルが無ければ空"}
# }
def load_candles(path: Path) -> list[tuple]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        rd = csv.reader(f)
        next(rd, None)
        return [(int(r[0]), *[float(x) for x in r[1:6]]) for r in rd]
