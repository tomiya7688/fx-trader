"""予想の物差しの結果を、費用の前の値、時刻、曜日、荒さ、年、銘柄などに分解する。

設計は docs/features/prediction-scoreboard.md。scoreboard_run.py が作業フォルダへ控えた予想を読む。
  python scripts/research/scoreboard_decompose.py --cache <作業フォルダ> --market fx --variant v0_current
"""

import argparse
import json
from pathlib import Path

from fx_trader.predict import scoreboard as sb

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"main": "指定の市場と版の予想を分解して、表示し、結果の置き場へ書く"},
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--market", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "scoreboard")
    args = parser.parse_args()
    found = sb.decompose(sb.load_predictions(args.cache / f"pred-{args.market}-{args.variant}.npz"))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"decompose-{args.market}-{args.variant}.json"
    path.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(found, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
