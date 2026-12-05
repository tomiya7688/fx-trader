"""配分器の前向き記録(Issue #49)が、判定の件数で何を判別できるかを過去の列から計算します。

入力はリポジトリ内の results/fx_em_carry/daily.csv と results/streams/flow_settlement.csv だけです。
使い方: python scripts/research/allocator_forward_power.py [--out results/allocation/forward_power.json]
設計: docs/features/allocator-forward.md
"""

import argparse
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import stationary_bootstrap_indices

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"_load": "同じリポジトリのスクリプトを読み込む"},
#   "処理": ["パスから読み込む"],
#   "引数": {"path": "リポジトリからの相対パス"},
#   "戻り値": ["モジュール"]
# }
def _load(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {
#   "責務": {"horizon_days": "決まった回数の決済日が入る暦日の長さを、過去の頻度から出す"},
#   "処理": ["回数÷(過去の回数÷過去の暦日)を丸める"],
#   "引数": {"events": "過去の回数", "calendar_days": "過去の暦日", "wanted": "判定に要る回数"},
#   "戻り値": ["暦日の数"]
# }
def horizon_days(events: int, calendar_days: int, wanted: int) -> int:
    return round(wanted * calendar_days / events)


# {
#   "責務": {"study": "日の円の列から、判定の期間の合計の分布を、優位あり と 優位なし で比べる"},
#   "処理": [
#     "平均ブロックの定常ブートストラップで、期間の長さの経路を作る",
#     "平均を引いた列の合計の95%点を、帰無の合格の線にする",
#     "元の列の経路が線を超える確率、優位なしで正になる確率、0以下の確率、下限より悪い日がある確率を数える"
#   ],
#   "引数": {
#     "daily": "暦日の円の列", "horizon": "期間の暦日", "paths": "経路の数", "block": "平均のブロックの長さ",
#     "seed": "乱数の種", "floor": "最悪日の下限の円"
#   },
#   "戻り値": ["分布の要約の辞書"]
# }
def study(daily, horizon: int, paths: int, block: float, seed: int, floor: float = -5000.0) -> dict:
    x = np.asarray(daily, dtype=float)
    rng = np.random.default_rng(seed)
    # 過去の列より長い期間は、独立に引いた経路をつないで作る
    pieces = [
        stationary_bootstrap_indices(len(x), block, paths, rng)
        for _ in range(-(-horizon // len(x)))
    ]
    idx = np.concatenate(pieces, axis=1)[:, :horizon]
    drawn = x[idx]
    totals = drawn.sum(axis=1)
    null = totals - horizon * x.mean()
    line = float(np.quantile(null, 0.95))
    return {
        "帰無の95%点": line,
        "合計の中央値": float(np.median(totals)),
        "合計の5%点": float(np.quantile(totals, 0.05)),
        "合格の確率": float((totals > line).mean()),
        "帰無で正の確率": float((null > 0).mean()),
        "0以下の確率": float((totals <= 0).mean()),
        "下限より悪い日がある確率": float((drawn.min(axis=1) < floor).mean()),
    }


# {
#   "責務": {"history": "過去の期間を、前向きと同じ会計の仮想の口座の暦日の円にする"},
#   "処理": [
#     "キャリーは、その日の割合を前の行の建玉が受ける形に並べ替える",
#     "決済日の値は、指定の割合だけ平均を残して全体をずらす(建てが遅れる場合の想定)"
#   ],
#   "引数": {"cfg": "前向きの固定値", "keep": "決済日の平均を残す割合"},
#   "戻り値": ["{合計・キャリー・決済日: 暦日の円の列}", "決済日の回数", "決済日の平均bp"]
# }
def history(cfg: dict, keep: float) -> tuple[dict[str, np.ndarray], int, float]:
    fw = _load("scripts/ops/allocator_forward.py")
    run = _load("scripts/research/risk_budget_run.py")
    base = tomllib.loads((ROOT / "config/risk_budget.toml").read_text(encoding="utf-8"))
    r27 = tomllib.loads((ROOT / cfg["carry"]["cost_config"]).read_text(encoding="utf-8"))
    first = run.day_number(cfg["power"]["history_start"])
    end = run.day_number(cfg["history_before"])
    day, daily, held, half = run.carry_inputs(base, r27, ROOT / "results/fx_em_carry/daily.csv")
    rows = [
        fw.CarryDay(int(day[t]), bool(held[t + 1]), float(daily[t]))
        for t in range(len(day) - 1)
        if first <= day[t] < end
    ]
    costs = {int(d): (float(a), float(b)) for d, a, b in zip(day, half["main"], half["stress"])}
    s = pd.read_csv(ROOT / "results/streams/flow_settlement.csv")
    s = s[(s["day"] >= first) & (s["day"] < end)]
    mean = float(s["pnl_bp"].mean())
    settle = {
        int(d): float(v) - (1 - keep) * mean for d, v in zip(s["day"], s["pnl_bp"], strict=True)
    }
    fixed = {
        "capital_jpy": float(cfg["capital_jpy"]),
        "budget_jpy": float(cfg["day_budget_jpy"]),
        "carry_adverse": cfg["carry"]["adverse"],
        "settlement_adverse_bp": cfg["settlement"]["adverse_bp"],
        "stress_extra_bp": cfg["settlement"]["stress_extra_bp"],
    }
    days = fw.simulate(rows, settle, costs.__getitem__, cfg["main"], fixed, set(settle))
    legs = {name: np.zeros(end - first) for name in ("キャリー", "決済日")}
    for d, v in days.items():
        legs["キャリー"][d - first] = v["main"]["carry"]
        legs["決済日"][d - first] = v["main"]["settlement"]
    legs["合計"] = legs["キャリー"] + legs["決済日"]
    return legs, len(settle), mean


# {
#   "責務": {"main": "建ての遅れの想定、判定の回数、脚ごとに、判定の期間の分布を表示して書き出す"},
#   "処理": [
#     "想定ごとに過去の列を作る",
#     "固定値の判定の回数と、探索の回数について、合計と脚ごとに study を呼ぶ"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["--out を指定した時だけファイルを書きます"]
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="前向きの記録で何が判別できるか")
    ap.add_argument("--config", type=Path, default=ROOT / "config/allocator_forward.toml")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    p = cfg["power"]
    out = []
    for label, keep in (("過去どおり", 1.0), ("建てが1分遅い想定", p["delayed_keep"])):
        legs, events, mean = history(cfg, keep)
        for wanted in (cfg["verdict"]["min_settlement_days"], *p["explore_events"]):
            horizon = horizon_days(events, len(legs["合計"]), wanted)
            for leg, series in legs.items():
                row = {
                    "想定": label,
                    "決済日の回数": wanted,
                    "脚": leg,
                    "期間の暦日": horizon,
                    "年の円": float(series.sum() / len(series) * 365.25),
                    "過去の決済日の平均bp": mean,
                    **study(series, horizon, p["paths"], p["mean_block"], p["seed"]),
                }
                out.append(row)
                print(
                    f"{label} 決済日{wanted}回({horizon}日) {leg}: 年{row['年の円']:+,.0f}円 "
                    f"合計の中央値{row['合計の中央値']:+,.0f}円 5%点{row['合計の5%点']:+,.0f}円 "
                    f"帰無の95%点{row['帰無の95%点']:,.0f}円 合格{row['合格の確率']:.3f} "
                    f"0以下{row['0以下の確率']:.3f}"
                )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + chr(10), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
