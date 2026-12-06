"""決済日の前向きの執行の費用(追加の滑り)を、固定した件数で1回だけ判定します。

固定値は config/settle_cost_interim.toml です。件数がそろうまでは日数だけを出します。
注文は出しません。投資の助言ではありません。
実行: python scripts/ops/settle_cost_judge.py --records results/flows/forward_daily.jsonl
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

from fx_trader.flows import settle_cost

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"main": "前向きの記録を読み、固定した判定を作るか保存した判定を表示する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["判定の保存先を書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="決済日の執行の費用の中間判定")
    parser.add_argument("--records", type=Path, default=Path("results/flows/forward_daily.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/settle_cost_judge.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "config/settle_cost_interim.toml").read_text(encoding="utf-8"))
    lines = args.records.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    found = settle_cost.keep(args.out, settle_cost.judge(rows, cfg["judge"]))
    print(json.dumps(found, ensure_ascii=False))


if __name__ == "__main__":
    main()
