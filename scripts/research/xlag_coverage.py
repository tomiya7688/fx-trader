# {
#   "責務": {"xlag_coverage": "1秒足の取得の後に、欠けた日と台帳の合計(取得の上限の計算用)を確かめる"},
#   "補足": [
#     "欠損が1件でもあれば終了コード1で終わる。判定の手順は、終了コード0になるまで次へ進まない",
#     "台帳の合計は xlag_ticks.py の上限比較と同じ単位(10億バイト=1GB)で出す"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path


# {
#   "責務": {"ledger_bytes": "取得の台帳の bytes の合計を返す。既存分を取得の上限に含めるために使う"},
#   "処理": ["台帳が無ければ0を返す", "空でない行の bytes を足す"],
#   "引数": {"out": "1秒足の出力フォルダ"},
#   "戻り値": ["bytes の合計"]
# }
def ledger_bytes(out: Path) -> int:
    ledger = out / "ledger.jsonl"
    if not ledger.exists():
        return 0
    lines = [line for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(int(json.loads(line)["bytes"]) for line in lines)


# {
#   "責務": {"missing_files": "設定の銘柄と日付の範囲で、取得の無い1秒足のファイルを列挙する"},
#   "処理": [
#     "日付の範囲を1日ずつ作る(両端を含む)",
#     "銘柄ごとに bn の lead と gmo の follow の各日のファイルの有無を見る",
#     "無いものを '元/銘柄/日' の文字列で集める"
#   ],
#   "引数": {
#     "data": "1秒足の出力フォルダ",
#     "symbols": "銘柄の設定の列(name・lead・follow を含む)",
#     "first": "最初の日",
#     "last": "最後の日"
#   },
#   "戻り値": ["無いファイルの一覧(空なら欠損なし)"]
# }
def missing_files(data: Path, symbols: list[dict], first: dt.date, last: dt.date) -> list[str]:
    days = [(first + dt.timedelta(days=k)).isoformat() for k in range((last - first).days + 1)]
    missing = []
    for item in symbols:
        for source, symbol in (("bn", item["lead"]), ("gmo", item["follow"])):
            for day in days:
                if not (data / source / symbol / f"{day}.npz").exists():
                    missing.append(f"{source}/{symbol}/{day}")
    return missing


# {
#   "責務": {"main": "欠損を数えて表示し、欠損があれば終了コード1で終える。--ledger で台帳の合計(GB)だけを出す"},
#   "処理": [
#     "引数を読む",
#     "--ledger があれば台帳の合計をGBで出して終える",
#     "設定の銘柄と日付の範囲で欠損を数え、欠損があれば終了コード1にする"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="1秒足の欠損と、台帳の合計を調べます")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--end", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--ledger", action="store_true", help="欠損を調べず台帳の合計(GB)だけ出す")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.ledger:
        print(f"{ledger_bytes(args.data) / 1e9:.3f}")
        return
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    missing = missing_files(args.data, cfg["symbols"], args.start, args.end)
    for name in missing:
        print(f"欠損: {name}")
    print(f"欠損 {len(missing)} 件")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
