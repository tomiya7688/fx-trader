"""R30の固定の建て方と同じ倍率で、配分器の仮想の口座を並べます(探索)。docs/reports/r34-allocator-vs-fixed.md。

入力はリポジトリ内の results/fx_em_carry/daily.csv と results/streams/flow_settlement.csv だけです。
使い方: python scripts/research/risk_budget_like_r30.py [--out results/allocation/risk_budget_like_r30.json]
"""

import argparse
import copy
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDERS = ("共有の口座", "探索: 決済日を先にする共有")
CAPS = ((1.0, 10.0), (2.0, 20.0))
BUDGETS = (5000, 7500, 10000, 15000, 20000, None)
NO_BUDGET = 1e12


# {
#   "責務": {"variant": "倍率の上限と日の予算だけを差し替えた固定値を返す"},
#   "引数": {"cfg": "配分の固定値", "carry_cap": "キャリーの倍率", "settle_cap": "決済日の倍率", "budget": "日の予算の円"},
#   "戻り値": ["差し替えた複製"]
# }
def variant(cfg: dict, carry_cap: float, settle_cap: float, budget: float) -> dict:
    out = copy.deepcopy(cfg)
    out["virtual"]["carry_leverage_cap"] = carry_cap
    out["virtual"]["settlement_leverage_cap"] = settle_cap
    out["budget"]["day_budget_jpy"] = budget
    return out


# {
#   "責務": {"rows": "倍率×日の予算×配る順の組ごとに、仮想の口座の主と辛い版を並べる"},
#   "引数": {"account": "仮想の口座を作る関数", "cfg": "配分の固定値", "r27": "R27の固定値", "carry": "キャリーの日のCSV", "settle": "決済日の日のCSV", "caps": "倍率の組の一覧", "budgets": "日の予算の一覧(Noneは予算なし)"},
#   "戻り値": ["組ごとの辞書の一覧"]
# }
def rows(account, cfg: dict, r27: dict, carry, settle, caps, budgets) -> list[dict]:
    out = []
    for carry_cap, settle_cap in caps:
        for budget in budgets:
            changed = variant(cfg, carry_cap, settle_cap, NO_BUDGET if budget is None else budget)
            result = account(changed, r27, carry, settle)
            for order in ORDERS:
                out.append(
                    {
                        "キャリーの倍率": carry_cap,
                        "決済日の倍率": settle_cap,
                        "日の予算円": budget,
                        "順": order,
                        **result["版"][order],
                        "キャリーの平均の建玉": result["キャリーの平均の建玉"],
                        "決済日の平均の建玉(共有)": result["決済日の平均の建玉(共有)"],
                    }
                )
    return out


# {
#   "責務": {"main": "固定値を読み、組を並べて表示し、指定があれば集計だけをJSONに書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["--out を指定した時だけファイルを書きます"]
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="R30と同じ倍率で配分器を並べる(探索)")
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location(
        "risk_budget_run", Path(__file__).with_name("risk_budget_run.py")
    )
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    cfg = tomllib.loads((ROOT / "config/risk_budget.toml").read_text(encoding="utf-8"))
    r27 = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    table = rows(run.virtual_account, cfg, r27, args.carry, args.settlement, CAPS, BUDGETS)
    for row in table:
        main_v, hard = row["主の版"], row["辛い版"]
        budget = "なし" if row["日の予算円"] is None else f"{row['日の予算円']:,}"
        print(
            f"{row['キャリーの倍率']:g}倍+{row['決済日の倍率']:g}倍 予算{budget} {row['順']}: "
            f"年{main_v['年の円']:+,.0f} 最悪日{main_v['最悪日の円']:,.0f} "
            f"落ち込み{main_v['最大の落ち込みの円']:,.0f} t={main_v['日の円のHACのt値']:.2f} "
            f"半分{main_v['半分を割る確率']:.4f} | 辛い版 年{hard['年の円']:+,.0f}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
