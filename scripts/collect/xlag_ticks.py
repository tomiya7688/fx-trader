# {
#   "責務": {"xlag_ticks": "Binance現物の1秒足とGMOコインのレバレッジの約定を、日ごとに取って小さいnpzにする"},
#   "補足": [
#     "間隔を0.5秒以上あけて順に取ります。取得の合計が上限を超えたら止まります",
#     "保存済みの日は飛ばすので、何度でも続きから実行できます。取得の大きさとSHA256を台帳に残します"
#   ]
# }
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.http import FetchError, HttpStatusError, RateLimiter, get_bytes

BINANCE = "https://data.binance.vision/data/spot/daily/klines/{s}/1s/{s}-1s-{d}.zip"
GMO = "https://api.coin.z.com/data/trades/{s}/{y}/{m}/{ymd}_{s}.csv.gz"
INTERVAL_S = 0.5

_spec = importlib.util.spec_from_file_location("mm_ticks", Path(__file__).with_name("mm_ticks.py"))
_mm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mm)


# {
#   "責務": {"jobs": "取る日の一覧を作る"},
#   "処理": [
#     "Binanceは期間の各日",
#     "GMOの日のファイルは日本時間6時始まりなので、UTCの期間を覆うように翌日まで取る"
#   ],
#   "引数": {"first": "最初の日", "last": "最後の日", "pairs": "(先行側の銘柄, 追随側の銘柄)の列"},
#   "戻り値": {"found": "(取得元, 銘柄, 日, URL)の列"}
# }
def jobs(first: dt.date, last: dt.date, pairs: list[tuple[str, str]]) -> list[tuple]:
    count = (last - first).days + 1
    found = []
    for k in range(count + 1):
        day = first + dt.timedelta(days=k)
        for lead, follow in pairs:
            if k < count:
                found.append(("bn", lead, day, BINANCE.format(s=lead, d=day)))
            url = GMO.format(s=follow, y=f"{day:%Y}", m=f"{day:%m}", ymd=f"{day:%Y%m%d}")
            found.append(("gmo", follow, day, url))
    return found


# {
#   "責務": {"main": "期間の記録を順に取り、npzと台帳を書く"},
#   "処理": [
#     "保存済みの日は飛ばす",
#     "取得して解析し、npzに書いて、台帳に大きさとSHA256を足す",
#     "合計が上限を超えたら止まる。404の日は記録して続ける"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["保存先にnpzと台帳を書きます", "公開の取得元へ読み取りの通信をします"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="取引所間の追試の記録を取ります")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--end", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "XRP"])
    parser.add_argument("--cap-gb", type=float, default=2.5)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pairs = [(f"{s}USDT", f"{s}_JPY") for s in args.symbols]
    ledger = args.out / "ledger.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    spent = 0
    if ledger.exists():
        spent = sum(json.loads(line)["bytes"] for line in ledger.read_text().splitlines())
    limiter = RateLimiter(INTERVAL_S)
    missing, failed, done = [], [], 0
    todo = jobs(args.start, args.end, pairs)
    for number, (source, symbol, day, url) in enumerate(todo):
        target = args.out / source / symbol / f"{day}.npz"
        if target.exists():
            continue
        if spent > args.cap_gb * 1e9:
            print(f"上限 {args.cap_gb}GB を超えたので止めます", flush=True)
            break
        try:
            body = get_bytes(url, limiter=limiter, user_agent="fx-trader-research", timeout_s=120)
            if source == "bn":
                parsed = _mm.parse_bn(body, f"{symbol}-1s-{day}.csv")
            else:
                parsed = _mm.parse_gmo(body)
        except HttpStatusError as error:
            missing.append(f"{source} {symbol} {day} {error.status}")
            continue
        except (FetchError, OSError, ValueError, KeyError) as error:
            failed.append(f"{source} {symbol} {day} {type(error).__name__}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part.npz")
        np.savez_compressed(part, **parsed)
        part.replace(target)
        spent += len(body)
        done += 1
        row = {
            "source": source,
            "symbol": symbol,
            "day": str(day),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        with ledger.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        if number % 120 == 0:
            print(f"{number}/{len(todo)} {day} total {spent / 1e9:.2f}GB", flush=True)
    print(
        f"done={done} total={spent / 1e9:.2f}GB missing={len(missing)} failed={len(failed)}",
        flush=True,
    )
    for line in (missing + failed)[:30]:
        print(" ", line, flush=True)


if __name__ == "__main__":
    main()
