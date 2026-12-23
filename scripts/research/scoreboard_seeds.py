"""版の判定が学習の乱数の種でどれだけ揺れるかを測る。判定と今の版は変えない。

python scripts/research/scoreboard_seeds.py --db <保存データ> --cache <作業フォルダ> \
    --variant v3_pooled --market crypto --seeds 10 --out <結果のJSON>
python scripts/research/scoreboard_seeds.py --combine <市場ごとの結果> --out <採否のJSON>

基準の版と候補は同じ種で学び、種ごとに対にして比べます(版の表の実行もどちらも種0です)。
"""

import argparse
import itertools
import json
import tomllib
from collections.abc import Sequence
from pathlib import Path

from scoreboard_run import ROOT, _ms, add_context, load_rows

from fx_trader.predict import scoreboard as sb


# {
#   "責務": {"summary": "種ごとの差から、市場ごとに合格した種と悪化した種の数を数える"},
#   "処理": ["合格はdecideと同じく、区間の下限と直近の差がともに0より大きい種", "悪化は区間の上限が0より小さい種"],
#   "引数": {"by_seed": "種ごとの{市場: compareの結果}", "targets": "狙う指標"},
#   "戻り値": {"found": "市場ごとの種の数、狙う指標の合格数、主な指標の悪化数"}
# }
def summary(by_seed: Sequence[dict], targets: Sequence[str]) -> dict:
    found = {}
    for market in by_seed[0]:
        tables = [record[market] for record in by_seed]
        found[market] = {
            "seeds": len(tables),
            "passed": {
                name: sum(t[name]["low"] > 0 and t[name]["recent"] > 0 for t in tables)
                for name in targets
            },
            "worsened": {name: sum(t[name]["high"] < 0 for t in tables) for name in sb.PRIMARY},
        }
    return found


# {
#   "責務": {"adoption": "市場ごとの種の全部の組にdecideを当て、採用になる組の数を数える"},
#   "処理": [
#     "市場ごとに種を1つ選ぶ全部の組を作る",
#     "組の差を束ね、版の判定と同じdecideで決める"
#   ],
#   "引数": {"records": "市場ごとのこの道具の記録", "targets": "狙う指標"},
#   "戻り値": {"found": "市場の名前、組の数、採用の数、不採用の組の種の番号"},
#   "エラー": ["種が無い記録はValueError"]
# }
def adoption(records: Sequence[dict], targets: Sequence[str]) -> dict:
    empty = [record.get("market") for record in records if not record["by_seed"]]
    if empty:
        raise ValueError(f"種がありません: {empty}")
    markets = [next(iter(record["by_seed"][0])) for record in records]
    combos = list(itertools.product(*(range(len(record["by_seed"])) for record in records)))
    rejected = []
    for combo in combos:
        by_market = {
            market: record["by_seed"][seed][market]
            for market, record, seed in zip(markets, records, combo, strict=True)
        }
        if not sb.decide(by_market, targets)[0]:
            rejected.append(list(combo))
    return {
        "markets": markets,
        "combinations": len(combos),
        "adopted": len(combos) - len(rejected),
        "rejected": rejected,
    }


# {
#   "責務": {"positive": "1以上の整数の引数を読む"},
#   "引数": {"text": "引数の文字列"},
#   "戻り値": {"value": "整数"},
#   "エラー": ["1未満はArgumentTypeError"]
# }
def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"1以上にしてください: {text}")
    return value


# {
#   "責務": {"combine": "市場ごとの記録を束ね、種の組ごとの採否をJSONに書く"},
#   "処理": ["比べた版と相手の版と狙いが同じ記録だけを束ねる", "市場の重なりを拒む"],
#   "引数": {"paths": "市場ごとの記録のパス", "out": "結果のJSON"},
#   "戻り値": [],
#   "副作用": ["outのファイルを書く"],
#   "エラー": ["版か狙いが違う記録、同じ市場の記録はValueError"]
# }
def combine(paths: Sequence[Path], out: Path) -> None:
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    same = {(r["variant"], r["against"], tuple(r["targets"])) for r in records}
    if len(same) != 1:
        raise ValueError(f"版か狙いが違う記録は束ねられません: {sorted(same)}")
    variant, against, targets = same.pop()
    found = adoption(records, targets)
    if len(set(found["markets"])) != len(records):
        raise ValueError(f"同じ市場の記録があります: {found['markets']}")
    record = {
        "variant": variant, "against": against, "targets": list(targets),
        "sources": [path.name for path in paths], **found,
    }  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: record[k] for k in ("markets", "combinations", "adopted")}))


# {
#   "責務": {"main": "種を変えて基準の版と候補を学び直すか、記録を束ねて採否を数え、JSONに書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["--outのファイルを書く"]
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--combine", type=Path, nargs="+", help="市場ごとの記録。採否を数えて終わる"
    )
    parser.add_argument("--db", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "scoreboard.toml")
    parser.add_argument("--market")
    parser.add_argument("--variant")
    parser.add_argument("--against", help="比べる相手の版。省くと版の一覧の最初の版")
    parser.add_argument("--seeds", type=positive, default=10)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.combine:
        combine(args.combine, args.out)
        return
    missing = [n for n in ("db", "cache", "market", "variant") if getattr(args, n) is None]
    if missing:
        parser.error(f"必要な引数がありません: {', '.join('--' + n for n in missing)}")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    market = config["markets"][args.market]
    specs = {spec["name"]: spec for spec in config["variants"]}
    base_spec = specs[args.against] if args.against else config["variants"][0]
    spec = specs[args.variant]
    parts = [
        load_rows(config, args.market, i, args.db, args.cache)
        for i in range(len(market["symbols"]))
    ]
    if any(one.get("cross") or one.get("regime") for one in (base_spec, spec)):
        parts = add_context(config, args.market, args.db, parts)
    folds = sb.FoldConfig(market["train_days"], market["calibrate_days"], market["test_days"])
    cost = sb.CostConfig(
        market["fee_per_side"], market["slippage_spreads"], market["holding_per_day"]
    )
    by_seed = []
    for seed in range(args.seeds):
        learner = sb.Learner(device=args.device, seed=seed)
        daily = []
        for one in (base_spec, spec):
            variant = sb.variant_from_spec(one)
            found = sb.run_market(parts, variant, folds, _ms(config["end"]), cost, learner)
            daily.append(sb.daily_metrics(found))
        by_seed.append({args.market: sb.compare(*daily)})
        shown = {n: round(t["low"], 4) for n, t in by_seed[-1][args.market].items()}
        print(f"seed {seed} 下限 {shown}", flush=True)
    record = {
        "market": args.market, "variant": args.variant, "against": base_spec["name"],
        "device": learner.used, "targets": spec["targets"],
        "summary": summary(by_seed, spec["targets"]), "by_seed": by_seed,
    }  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(json.dumps(record["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
