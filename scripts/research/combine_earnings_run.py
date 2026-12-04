"""流れの束(combine_all の形 B と C)を、元手10万円の円と、日をずらした帰無で測る。

建玉は元手と同じ10万円に固定します(複利にしません)。注文は送りません。
帰無は、流れごとに日の並びを円環でずらします。流れの平均は残るので、
帰無でも同じだけ稼ぐなら、稼ぎは流れの一覧の平均から来ていて、日の合わせ方からは来ていません。
報告: docs/reports/r23-bundle-assumption-dependence.md
実行: python scripts/research/combine_earnings_run.py --draws 40
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis.capital_metrics import max_drawdown, ruin_probability
from fx_trader.integration.persistence import shift_within_span

sys.path.insert(0, str(Path(__file__).resolve().parent))
import combine_all as c  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CAPITAL = 100_000
FORMS = ("B", "C")


# {
#   "責務": {"yen_summary": "日の損益(bp)を、元手と同じ固定の建玉の円と、元手が半分になる確率にする"},
#   "処理": ["建てない日も0として数える", "半分になる確率は、日をブロックで再標本した1年の複利で数える"],
#   "引数": {"value": "全部の日の損益(bp)", "capital": "元手(円)"},
#   "戻り値": {"found": "年の円、最大の落ち込み、最悪の日、年率シャープ、半分になる確率"}
# }
def yen_summary(value, capital=CAPITAL):
    yen = np.asarray(value, dtype=float) * capital * 1e-4
    curve = np.concatenate([[0.0], np.cumsum(yen)])
    returns = yen / capital
    spread = returns.std(ddof=1)
    return {
        "yen_per_year": float(yen.mean() * 365),
        "max_drawdown_yen": float((np.maximum.accumulate(curve) - curve).max()),
        "worst_day_yen": float(yen.min()),
        "sharpe_annual": float(returns.mean() / spread * np.sqrt(365)) if spread > 0 else 0.0,
        "compound_max_drawdown": max_drawdown(returns)[0],
        "half_loss_probability": ruin_probability(returns),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=40, help="帰無の回数")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "results/analysis/audit/combine_earnings.json"
    )
    args = ap.parse_args()
    if args.draws < 1:
        ap.error("--draws は1以上にします")
    names, days, pnl, active = c.load()
    later = days >= c.EVAL_FIRST
    recent = days[later] >= int(np.datetime64("2024-01-01").astype(int))
    every = np.ones(len(names), bool)
    rules = {
        "B": dict(least=2.0, alike=None, keep=30, allowed=every),
        "C": dict(least=1.0, alike=0.3, keep=30, allowed=every),
    }
    # 流れの生きている期間(最初と最後の取引の日の間)だけをずらす
    seen = np.maximum.accumulate(active, axis=0)
    until = np.maximum.accumulate(active[::-1], axis=0)[::-1]
    alive = seen & until
    report = {"streams": len(names), "capital_yen": CAPITAL, "draws": args.draws, "forms": {}}
    report["cost_basis"] = (
        "流れごとの費用の仮定のまま。費用の正本は未適用(上限の側)で、判断には使わない"
    )
    for label in FORMS:
        value = c.run(days, pnl, active, **rules[label])[0][later]
        found = {"all": yen_summary(value), "since_2024": yen_summary(value[recent])}
        rng = np.random.default_rng(0)
        null = []
        for _ in range(args.draws):
            moved, moved_active = shift_within_span(pnl, active, alive, rng)
            other = c.run(days, moved, moved_active, **rules[label])[0][later]
            null.append(
                [other.mean() * CAPITAL * 1e-4 * 365, other[recent].mean() * CAPITAL * 1e-4 * 365]
            )
        null = np.array(null)
        for column, key in enumerate(("all", "since_2024")):
            observed = found[key]["yen_per_year"]
            found[key]["null_median_yen"] = float(np.median(null[:, column]))
            found[key]["null_95_yen"] = float(np.quantile(null[:, column], 0.95))
            found[key]["null_p"] = float(
                (1 + (null[:, column] >= observed).sum()) / (1 + args.draws)
            )
        report["forms"][label] = found
        print(label, json.dumps(found, ensure_ascii=False), flush=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
