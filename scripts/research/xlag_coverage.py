# {
#   "責務": {"xlag_coverage": "1秒足の取得の後に、欠けた日と台帳の合計(取得の上限の計算用)を確かめる"},
#   "補足": [
#     "欠損が1件でもあれば終了コード1で終わる。判定の手順は、終了コード0になるまで次へ進まない",
#     "無い日だけでなく、空・壊れた・必要な配列が無いnpzも欠損として数える(中身は usable_npz で確かめる)",
#     "台帳の合計は xlag_ticks.py の上限比較と同じ単位(10億バイト=1GB)で出す"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
import tomllib
import zipfile
import zlib
from pathlib import Path

import numpy as np

# 元ごとに npz に必要な配列の名前(xlag_ticks.py の保存形と合わせる)
REQUIRED_KEYS = {"bn": ("t0", "close"), "gmo": ("t_ms", "price", "size", "side")}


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
#   "責務": {"usable_npz": "1秒足のnpzが、保存の形どおりに読めて中身があるかを確かめる"},
#   "処理": [
#     "ファイルが無い・開けない・壊れている時は False",
#     "元(bn/gmo)ごとに必要な配列が揃っているかを見る",
#     "配列が空、または gmo の配列の長さが揃わない時は False",
#     "秒の連続性は見ない(bn は保存時に前の値で埋め、gmo は約定の無い秒があるため)"
#   ],
#   "引数": {
#     "path": "確かめるnpzのパス",
#     "source": "元の名前(bn または gmo)"
#   },
#   "戻り値": ["読めて中身があれば True、欠損扱いなら False"]
# }
def usable_npz(path: Path, source: str) -> bool:
    if not path.exists():
        return False
    keys = REQUIRED_KEYS[source]
    try:
        with np.load(path, allow_pickle=False) as npz:
            if any(key not in npz.files for key in keys):
                return False
            arrays = {key: npz[key] for key in keys}
    except OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error:
        return False
    if source == "bn":
        return arrays["t0"].ndim == 0 and arrays["close"].ndim == 1 and arrays["close"].size > 0
    lengths = {arrays[key].size for key in keys}
    return len(lengths) == 1 and lengths.pop() > 0


# {
#   "責務": {"missing_files": "設定の銘柄と日付の範囲で、取得の無い・読めない1秒足のファイルを列挙する"},
#   "処理": [
#     "日付の範囲を1日ずつ作る(両端を含む)",
#     "銘柄ごとに bn の lead と gmo の follow の各日のファイルを usable_npz で確かめる",
#     "無い・空・壊れたものを '元/銘柄/日' の文字列で集める"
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
                if not usable_npz(data / source / symbol / f"{day}.npz", source):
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
