# {
#   "責務": {"check_recorders": "記録が止まっていないかを1回調べて表示する"},
#   "補足": [
#     "終了コードは、全部動いていれば0、止まった記録か保存がない銘柄があれば1です",
#     "記録の処理には触れません。再起動は docs/features/data-collection.md の手順です"
#   ]
# }
import argparse
import sys
import time
from pathlib import Path

from fx_trader import freshness


# {
#   "責務": {"main": "記録ごとの経過秒を表示し、止まりがあるかを返す"},
#   "処理": ["保存先を調べる", "記録ごとに1行と、配信元ごとの経過を出す"],
#   "引数": {},
#   "戻り値": {"code": "止まった記録か保存がない銘柄があれば1"}
# }
def main() -> int:
    parser = argparse.ArgumentParser(description="記録の止まりを調べます")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--max-age-s", type=int, default=300)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rows = freshness.check(args.data, time.time_ns() // 1_000_000, args.max_age_s)
    for row in rows:
        state = "停止" if row.stopped else "欠け" if row.missing else "稼働"
        parts = " ".join(f"{key[0]}={age}s" for key, age in sorted(row.groups.items()))
        age = "-" if row.age_s is None else f"{row.age_s}s"
        print(f"{state} {row.name} 最後の保存 {age} {parts} {row.error}".rstrip())
    return int(any(row.stopped or row.missing for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
