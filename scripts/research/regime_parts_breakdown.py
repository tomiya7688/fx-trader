"""版10の結果を、日の局面ごとに分ける。控えた予想を読むだけで、学び直しはしない。

使い方: python scripts/research/regime_parts_breakdown.py --cache <作業フォルダ> --db <保存データ> --macro-db <yahoo_aux> --out <json>
"""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import scoreboard_run as runner

from fx_trader.predict import regime_parts
from fx_trader.predict import scoreboard as sb

_KEYS = ("size_err", "pinball", "brier", "money_per_day_bp", "trades")


# {
#   "責務": {"labels_for": "予想の行ごとに、行に付けた局面の列から日の局面の名前を引く"},
#   "処理": ["(時刻, 銘柄)で行と予想を突き合わせる", "局面が不明の行は「不明」にする"],
#   "引数": {"parts": "regime_partsを付けた銘柄ごとの行", "found": "予想"},
#   "戻り値": {"labels": "予想の行の順の名前の配列"}
# }
def labels_for(parts: list, found: sb.Predictions) -> np.ndarray:
    level = regime_parts.COLUMN_NAMES.index("day_level")
    trend = regime_parts.COLUMN_NAMES.index("day_trend")
    table = {}
    for number, part in enumerate(parts):
        for ts, row in zip(part.ts_ms, part.regime_parts, strict=True):
            if np.isfinite(row[level]):
                name = f"{('静か', '中', '荒い')[int(row[level])]}・{('往復', '流れ')[int(row[trend])]}"
                table[(int(ts), number)] = name
    return np.array(
        [
            table.get((int(t), int(s)), "不明")
            for t, s in zip(found.ts_ms, found.symbol, strict=True)
        ]
    )


# {
#   "責務": {"main": "市場ごと、局面ごとに、基準と版の指標を並べて書く"},
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("cache", "db", "macro-db", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    result: dict = {}
    for market, spec in config["markets"].items():
        parts = [
            runner.load_rows(config, market, i, args.db, args.cache)
            for i in range(len(spec["symbols"]))
        ]
        parts = runner.add_regime_parts(config, market, args.db, args.macro_db, parts)
        pair = {
            v: sb.load_predictions(args.cache / f"pred-ens-{market}-{v}.npz")
            for v in ("v3_pooled", "v13_regime_parts")
        }
        result[market] = {}
        labels = {v: labels_for(parts, p) for v, p in pair.items()}
        for label in sorted(set(labels["v3_pooled"])):
            entry = {}
            for v, found in pair.items():
                subset = sb._subset(found, labels[v] == label)
                summary = sb.summarize(subset)
                entry[v] = {k: summary[k] for k in _KEYS} | {"rows": int(len(subset.ts_ms))}
            result[market][label] = entry
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print("done")


if __name__ == "__main__":
    main()
