# ruff: noqa: E501
# {
#   "責務": {"commodity_fetch": "金・銀・原油・株の連動トークンと金の現物の分足、GMOのDAI約定を、公開データから作業用の場所へ取る(再実行で既存はとばす)"},
#   "補足": ["UAは fx-trader-research", "取得元: data.binance.vision(月次・日次のzip)、HistData(XAUUSDの1分足、EST固定)、GMOコインの公開約定CSV", "使い方: python3 commodity_fetch.py 出力先ディレクトリ 種類(binance|histdata|gmo_dai)"]
# }
import re
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

UA = "fx-trader-research"
BV = "https://data.binance.vision/data"


# {
#   "責務": {"get": "URLを取得して保存する。既存ならとばす。404は欠けとして記録する"},
#   "引数": {"url": "取得元", "path": "保存先", "extra": "curlへの追加引数"},
#   "戻り値": {"code": "HTTPの状態(既存なら0)"}
# }
def get(url: str, path: Path, extra=()) -> int:
    if path.exists() and path.stat().st_size > 0:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    r = subprocess.run(
        [
            "curl",
            "-s",
            "-L",
            "-A",
            UA,
            "-m",
            "60",
            "-o",
            str(tmp),
            "-w",
            "%{http_code}",
            *extra,
            url,
        ],
        capture_output=True,
        text=True,
    )
    code = int(r.stdout or 0)
    if code == 200:
        tmp.rename(path)
    else:
        tmp.unlink(missing_ok=True)
    return code


# {
#   "責務": {"months": "開始月から終了月までの(年,月)の並びを返す"},
#   "引数": {"a": "開始(年,月)", "b": "終了(年,月)"},
#   "戻り値": {"list": "(年,月)の一覧"}
# }
def months(a, b):
    out, (y, m) = [], a
    while (y, m) <= b:
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


# {
#   "責務": {"binance": "Binanceの1分足を月次で取り、当月は日次で取る"},
#   "引数": {"out": "出力先", "kind": "spot か futures/um", "sym": "銘柄", "start": "開始(年,月)"},
#   "副作用": {"ファイル": "zipを保存する"}
# }
def binance(out: Path, kind: str, sym: str, start) -> None:
    today = date.today()
    for y, m in months(start, (today.year, today.month)):
        if (y, m) < (today.year, today.month):
            u = f"{BV}/{kind}/monthly/klines/{sym}/1m/{sym}-1m-{y}-{m:02d}.zip"
            c = get(u, out / "binance" / kind.replace("/", "_") / sym / f"{y}-{m:02d}.zip")
            if c not in (0, 200, 404):
                print("ERR", u, c, flush=True)
        else:
            d = date(y, m, 1)
            while d < today:
                u = f"{BV}/{kind}/daily/klines/{sym}/1m/{sym}-1m-{d}.zip"
                get(u, out / "binance" / kind.replace("/", "_") / sym / f"{d}.zip")
                d += timedelta(days=1)


# {
#   "責務": {"histdata": "HistDataのXAUUSDの1分足を月ごとに取る(ページのトークンをつけて送る)"},
#   "引数": {"out": "出力先", "pair": "例 xauusd", "start": "開始(年,月)"},
#   "副作用": {"ファイル": "zipを保存する"}
# }
def histdata(out: Path, pair: str, start) -> None:
    jobs = [(y, None) for y in range(start[0], date.today().year)] + [
        (date.today().year, m) for m in range(1, date.today().month + 1)
    ]
    for y, m in jobs:
        tag = f"{y}" if m is None else f"{y}{m:02d}"
        path = out / "histdata" / pair / f"{tag}.zip"
        if path.exists():
            continue
        page = (
            f"https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{y}"
            + ("" if m is None else f"/{m}")
        )
        html = subprocess.run(
            ["curl", "-s", "-L", "-A", UA, "-m", "60", page], capture_output=True, text=True
        ).stdout
        tk = re.search(r'name="tk" id="tk" value="([0-9a-f]+)"', html)
        if not tk:
            print("NOTK", tag, flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            [
                "curl",
                "-s",
                "-A",
                UA,
                "-m",
                "120",
                "-e",
                page,
                "-o",
                str(path) + ".part",
                "-w",
                "%{http_code}",
                "-d",
                f"tk={tk.group(1)}&date={y}&datemonth={tag}&platform=ASCII&timeframe=M1&fxpair={pair.upper()}",
                "https://www.histdata.com/get.php",
            ],
            capture_output=True,
            text=True,
        )
        p = Path(str(path) + ".part")
        if r.stdout == "200" and p.exists() and p.read_bytes()[:2] == b"PK":
            p.rename(path)
        else:
            print("FAIL", tag, r.stdout, flush=True)
            p.unlink(missing_ok=True)
        time.sleep(1.0)


# {
#   "責務": {"gmo_dai": "GMOコインの公開約定CSV(DAI)を日ごとに取る"},
#   "引数": {"out": "出力先", "sym": "銘柄", "start": "開始日"},
#   "副作用": {"ファイル": "gzを保存する"}
# }
def gmo_dai(out: Path, sym: str, start: date) -> None:
    d = start
    while d < date.today():
        u = f"https://api.coin.z.com/data/trades/{sym}/{d.year}/{d.month:02d}/{d.year}{d.month:02d}{d.day:02d}_{sym}.csv.gz"
        get(u, out / "gmo" / sym / f"{d}.csv.gz")
        d += timedelta(days=1)


if __name__ == "__main__":
    o, what = Path(sys.argv[1]), sys.argv[2]
    if what == "binance":
        for kind, sym, st in [
            ("spot", "PAXGUSDT", (2020, 8)),
            ("spot", "XAUTUSDT", (2026, 3)),
            ("futures/um", "XAUUSDT", (2025, 12)),
            ("futures/um", "XAGUSDT", (2026, 1)),
            ("futures/um", "CLUSDT", (2026, 4)),
            ("futures/um", "TSLAUSDT", (2026, 1)),
            ("spot", "BTCUSDT", (2020, 8)),
            ("spot", "ETHUSDT", (2020, 8)),
            ("spot", "USDCUSDT", (2020, 8)),
        ]:
            binance(o, kind, sym, st)
            print("done", sym, flush=True)
    elif what == "histdata":
        histdata(o, "xauusd", (2020, 1))
    elif what == "gmo_dai":
        gmo_dai(o, "DAI", date(2022, 2, 1))
    print("ALLDONE", what, flush=True)
