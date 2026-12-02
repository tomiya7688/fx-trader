# {
#   "責務": {"binance_metrics": "Binance先物の公開の日次指標(建玉・買い売りの偏り・テイカー比、5分ごと)と資金調達率を取って保存する"},
#   "補足": [
#     "取得元は data.binance.vision の公開データ。0.5秒以上の間隔で順に取る。1日約11KBで、全体で数十MB",
#     "保存済みの日は飛ばすので、何度でも続きから実行できる。個人情報は送らない"
#   ]
# }
import argparse
import datetime as dt
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

from fx_trader.http import FetchError, HttpStatusError, RateLimiter, get_bytes

BASE = "https://data.binance.vision/data/futures/um"
DAILY = BASE + "/daily/metrics/{s}/{s}-metrics-{d}.zip"
FUNDING = BASE + "/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"


# {
#   "責務": {"_csv": "zipの中のCSVを文字列で取り出す"},
#   "引数": {"body": "zipのバイト列"},
#   "戻り値": "CSVの本文(文字列)"
# }
def _csv(body: bytes) -> str:
    archive = zipfile.ZipFile(io.BytesIO(body))
    return archive.read(archive.namelist()[0]).decode("utf-8")


# {
#   "責務": {"main": "銘柄ごとに日次の指標と月次の資金調達率を取り、CSVで保存して台帳に残す"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["保存先にCSVと台帳を書く", "公開の取得元へ読み取りの通信をする"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="Binance先物の公開の指標を取ります")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--end", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--symbols", nargs="+", required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    limiter = RateLimiter(0.5)
    ledger = args.out / "ledger.jsonl"
    todo = []
    for symbol in args.symbols:
        for k in range((args.end - args.start).days + 1):
            day = args.start + dt.timedelta(days=k)
            todo.append(("metrics", symbol, str(day), DAILY.format(s=symbol, d=day)))
        month = args.start.replace(day=1)
        while month <= args.end:
            key = f"{month:%Y-%m}"
            todo.append(("funding", symbol, key, FUNDING.format(s=symbol, m=key)))
            month = (month + dt.timedelta(days=32)).replace(day=1)
    done, missing, failed = 0, [], []
    for kind, symbol, key, url in todo:
        target = args.out / kind / symbol / f"{key}.csv"
        if target.exists():
            continue
        try:
            body = get_bytes(url, limiter=limiter, user_agent="fx-trader-research", timeout_s=60)
            text = _csv(body)
        except HttpStatusError as error:
            missing.append(f"{kind} {symbol} {key} {error.status}")
            continue
        except (FetchError, OSError, ValueError, zipfile.BadZipFile) as error:
            failed.append(f"{kind} {symbol} {key} {type(error).__name__}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        part.write_text(text, encoding="utf-8")
        part.replace(target)
        done += 1
        row = {"kind": kind, "symbol": symbol, "key": key, "bytes": len(body)}
        row["sha256"] = hashlib.sha256(body).hexdigest()
        with ledger.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
    print(f"done={done} missing={len(missing)} failed={len(failed)}", flush=True)
    for line in (missing + failed)[:30]:
        print(" ", line, flush=True)


if __name__ == "__main__":
    main()
