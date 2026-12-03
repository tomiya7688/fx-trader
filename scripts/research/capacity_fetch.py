# {
#   "責務": {"capacity_fetch": "容量の測定に使う、GMOのレバレッジの公開約定を、1日おきに控えへ取る"},
#   "引数": {"--cache": "控えのフォルダ", "--offset-days": "最初の日をずらす日数。1で奇数日(1日おきの残りの日)を取る"},
#   "補足": ["設定は config/capacity_curve.toml。控えがある日は取らない。間隔は1秒", "奇数日の取得は2026-12-03に利用者が許可"]
# }
import argparse
import datetime as dt
import tomllib
from pathlib import Path

from fx_trader.http import RateLimiter
from fx_trader.sources.gmo_trades import fetch_day

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"main": "銘柄と日を順に取る"},
#   "副作用": {"ファイル": "控えに日のcsv.gzを書く", "通信": "GMOの公開ファイル"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "gmo_trades_lev")
    parser.add_argument("--offset-days", type=int, default=0)
    args = parser.parse_args()
    cfg = tomllib.loads((ROOT / "config" / "capacity_curve.toml").read_text("utf-8"))
    limiter = RateLimiter(float(cfg["min_delay_s"]))
    first, last = dt.date.fromisoformat(cfg["first"]), dt.date.fromisoformat(cfg["last"])
    # 1日おきの残りの日を取る時は、最初の日をずらす
    first += dt.timedelta(days=args.offset_days)
    for symbol in cfg["symbols"]:
        day, count = first, 0
        while day <= last:
            if fetch_day(symbol, day, limiter, cache_dir=args.cache) is not None:
                count += 1
            day += dt.timedelta(days=int(cfg["step_days"]))
        print(symbol, count, flush=True)


if __name__ == "__main__":
    main()
