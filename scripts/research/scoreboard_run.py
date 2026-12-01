"""予想の物差しを実行して、結果を results/scoreboard と設計書の表に積み上げる。

設計は docs/features/prediction-scoreboard.md。注文は送らない。保存データは読むだけ。
実行(共通キューの gpu-training に登録する):
  python scripts/research/scoreboard_run.py --db <保存データ> --cache <作業フォルダ>
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
import tomllib
from dataclasses import fields
from pathlib import Path

import numpy as np

from fx_trader.predict import scoreboard as sb
from fx_trader.predict.series import load_series, spread_from_table, spread_table
from fx_trader.storage import Store

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "features" / "prediction-scoreboard.md"
BEGIN, END = "<!-- scoreboard:begin -->", "<!-- scoreboard:end -->"
_ARRAYS = [f.name for f in fields(sb.Rows) if f.name not in ("horizon_min", "step_min")]


# {
#   "責務": {"_ms": "日付の文字列をUTCのミリ秒にする"},
#   "引数": {"day": "YYYY-MM-DD"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def _ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"load_rows": "1銘柄の行を、作業フォルダの控えから読むか、保存データから作る"},
#   "処理": ["条件のハッシュを名前にした控えがあれば読む", "なければ足を読んで行を作り、控える"],
#   "引数": {"config": "条件", "name": "市場の名前", "number": "銘柄の番号", "db": "保存データ", "cache": "作業フォルダ"},
#   "戻り値": {"rows": "行"}
# }
def load_rows(config: dict, name: str, number: int, db: Path, cache: Path) -> sb.Rows:
    market = config["markets"][name]
    symbol = market["symbols"][number]
    horizon, step = config["horizon_min"], config["step_min"]
    spec = [market["source"], symbol, market["start"], config["end"], horizon, step, config["groups"],
            market["spread_percentile"]]  # fmt: skip
    code = (ROOT / "src/fx_trader/predict/features.py").read_bytes()
    key = hashlib.sha256(json.dumps(spec).encode() + code).hexdigest()[:16]
    path = cache / f"rows-{name}-{symbol}-{key}.npz"
    if path.exists():
        with np.load(path) as saved:
            return sb.Rows(**{k: saved[k] for k in _ARRAYS}, horizon_min=horizon, step_min=step)
    store = Store.read_only(db, busy_timeout_s=60)
    start, end = _ms(market["start"]), _ms(config["end"])
    if market["spread_percentile"]:
        table = spread_table(store, market["source"], symbol, market["spread_percentile"])
        assumed = spread_from_table(table, f"{market['source']} {symbol}")
        series = load_series(store, market["source"], symbol, start, end, assumed)
    else:
        series = load_series(store, market["source"], symbol, start, end, prefer_quotes=True)
    rows = sb.make_rows(series, horizon, step, config["groups"], name, number)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: getattr(rows, k) for k in _ARRAYS})
    return rows


# {
#   "責務": {"table_text": "1回の実行の結果を、設計書に入れるMarkdownの表にする"},
#   "引数": {"run": "実行の記録"},
#   "戻り値": {"text": "表"}
# }
def table_text(run: dict) -> str:
    lines = [
        f"最後の実行: {run['logged_at']}（版{run['version']}、コミット `{run['commit']}`、{run['device']}）。",
        "",
    ]
    for name, market in run["markets"].items():
        lines += [
            f"### {name}（{market['from']}から{market['to']}の検証、{market['rows']}行）",
            "",
            "| 版 | 値幅の誤差bp（基準との比） | 範囲の損失bp（被覆） | ブライア（AUC） | 上位10%の正解率 | 日の損益bp（日の勝率、取引） | 直近365日の日の損益bp（勝率） |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for variant, s in market["variants"].items():
            year = s["recent"]["365"]
            lines.append(
                f"| `{variant}` | {s['size_err']:.2f}（{s['size_skill']:+.1%}） "
                f"| {s['pinball']:.2f}（{s['coverage']:.0%}） | {s['brier']:.4f}（{s['auc']:.3f}） "
                f"| {s['top10_accuracy']:.1%} | {s['money_per_day_bp']:+.2f}（{s['win_days']:.1%}、{s['trades']}） "
                f"| {year['money_per_day_bp']:+.2f}（{year['win_days']:.1%}） |"
            )
        lines.append("")
    lines += ["### 判定", "", "| 版 | 比べた相手 | 判定 | 理由 |", "| --- | --- | --- | --- |"]
    for item in run["decisions"]:
        word = "採用" if item["adopted"] else "不採用"
        lines.append(
            f"| `{item['variant']}` | `{item['against']}` | {word} | {'、'.join(item['reasons'])} |"
        )
    lines += ["", f"今の版: `{run['champion']}`"]
    return "\n".join(lines)


# {
#   "責務": {"main": "全部の版を実行して、記録と表を書く"},
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "scoreboard.toml")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--markets", default="")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "scoreboard")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    names = [m for m in args.markets.split(",") if m] or list(config["markets"])
    learner = sb.Learner(device=args.device)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    run = {
        "logged_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "version": config["version"],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "commit": commit,
        "device": learner.used,
        "markets": {},
        "decisions": [],
    }
    daily: dict[str, dict] = {}
    for name in names:
        market = config["markets"][name]
        started = time.time()
        parts = [
            load_rows(config, name, i, args.db, args.cache) for i in range(len(market["symbols"]))
        ]
        print(
            f"{name}: 行 {sum(len(p.ts_ms) for p in parts)} ({time.time() - started:.0f}秒)",
            flush=True,
        )
        folds = sb.FoldConfig(market["train_days"], market["calibrate_days"], market["test_days"])
        cost = sb.CostConfig(
            market["fee_per_side"], market["slippage_spreads"], market["holding_per_day"]
        )
        entry = {"variants": {}}
        for spec in config["variants"]:
            variant = sb.Variant(**{k: v for k, v in spec.items() if k != "targets"})
            started = time.time()
            found = sb.run_market(parts, variant, folds, _ms(config["end"]), cost, learner)
            entry["variants"][variant.name] = sb.summarize(found)
            daily.setdefault(variant.name, {})[name] = sb.daily_metrics(found)
            span = [
                str(np.datetime64(int(t), "ms").astype("datetime64[D]"))
                for t in found.ts_ms[[0, -1]]
            ]
            entry.update({"from": span[0], "to": span[1], "rows": int(len(found.ts_ms))})
            s = entry["variants"][variant.name]
            print(
                f"{name} {variant.name}: size_err={s['size_err']:.3f} pinball={s['pinball']:.3f} "
                f"brier={s['brier']:.4f} auc={s['auc']:.3f} money={s['money_per_day_bp']:+.3f} "
                f"win={s['win_days']:.3f} ({time.time() - started:.0f}秒)",
                flush=True,
            )
        run["markets"][name] = entry
    champion = config["variants"][0]["name"]
    for spec in config["variants"][1:]:
        by_market = {m: sb.compare(daily[champion][m], daily[spec["name"]][m]) for m in names}
        adopted, reasons = sb.decide(by_market, spec["targets"])
        run["decisions"].append(
            {"variant": spec["name"], "against": champion, "adopted": adopted,
             "reasons": reasons, "difference": by_market}
        )  # fmt: skip
        print(f"判定 {spec['name']} 対 {champion}: {adopted} {reasons}", flush=True)
        if adopted:
            champion = spec["name"]
    run["champion"] = champion
    # 記録は追記だけ。市場を絞った実行は、表と今の版を更新しない
    full = names == list(config["markets"])
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    (args.out / "runs" / f"{stamp}.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    brief = {k: run[k] for k in ("logged_at", "version", "commit", "device", "champion")}
    brief.update(run=f"runs/{stamp}.json", full=full,
                 decisions=[{k: d[k] for k in ("variant", "against", "adopted")} for d in run["decisions"]])  # fmt: skip
    with (args.out / "history.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(brief, ensure_ascii=False) + "\n")
    if full:
        (args.out / "champion.json").write_text(
            json.dumps(
                {"champion": champion, "run": f"runs/{stamp}.json",
                 "markets": {m: run["markets"][m]["variants"][champion] for m in names}},
                ensure_ascii=False, indent=1,
            ),
            encoding="utf-8", newline="\n",
        )  # fmt: skip
        text = DOC.read_text(encoding="utf-8")
        head, rest = text.split(BEGIN)
        tail = rest.split(END)[1]
        DOC.write_text(
            f"{head}{BEGIN}\n{table_text(run)}\n{END}{tail}", encoding="utf-8", newline="\n"
        )
    print(f"done champion={champion}")


if __name__ == "__main__":
    main()
