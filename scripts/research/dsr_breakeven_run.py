"""保存済みの過学習の検定の結果から、DSRが0.95を保つ最大の試行数を出す。

取引の表を作り直せない結果でも、保存したPSRと必要日数からシャープの推定のばらつきを戻せます。
設計: docs/features/statistical-methods.md。実行: python scripts/research/dsr_breakeven_run.py
"""

import argparse
import json
import math
from pathlib import Path

from scipy import stats

from fx_trader.analysis import inference_overfit as io

ROOT = Path(__file__).resolve().parents[2]
# PSRが1に張り付くと逆算できないので、これより裾が小さい値は使わない
MIN_TAIL = 1e-14


# {
#   "責務": {"spread_from_psr": "保存したPSR(基準0)から、シャープの推定の分散の係数を戻す"},
#   "引数": {"sr": "シャープ", "prob": "PSR", "n": "標本数"},
#   "戻り値": {"spread": "1-歪度×SR+(尖度-1)/4×SR^2。PSRが0か1に張り付けばNone"}
# }
def spread_from_psr(sr, prob, n):
    if not MIN_TAIL < 1.0 - prob < 1.0 - MIN_TAIL:
        return None
    z = stats.norm.ppf(prob)
    return float((sr * math.sqrt(n - 1) / z) ** 2) if z else None


# {
#   "責務": {"spread_from_track": "保存した必要日数(MinTRL、片側5%)から、同じ係数を戻す"},
#   "引数": {"sr": "シャープ", "days": "必要日数"},
#   "戻り値": {"spread": "係数。シャープが0以下か日数が無限ならNone"}
# }
def spread_from_track(sr, days):
    if sr <= 0 or not math.isfinite(days):
        return None
    return float((days - 1.0) * (sr / stats.norm.ppf(0.95)) ** 2)


# {
#   "責務": {"var_sr_from_dsr": "保存したDSRと試行数から、試行間のシャープの分散を戻す"},
#   "引数": {"sr": "シャープ", "prob": "DSR", "n": "標本数", "spread": "分散の係数", "trials": "試行数"},
#   "戻り値": {"var_sr": "試行間のシャープの分散"}
# }
def var_sr_from_dsr(sr, prob, n, spread, trials):
    emax = sr - stats.norm.ppf(prob) * math.sqrt(spread / (n - 1))
    return float((emax / io.expected_max_sharpe(trials, 1.0)) ** 2)


# {
#   "責務": {"breakeven": "分散の係数を使って、DSRが0.95を保つ最大の試行数を出す"},
#   "処理": ["歪度0とし、同じ係数になる尖度へ置き換えて部品を呼ぶ"],
#   "引数": {"sr": "シャープ", "var_sr": "試行間のシャープの分散", "n": "標本数", "spread": "分散の係数"},
#   "戻り値": {"count": "試行数"}
# }
def breakeven(sr, var_sr, n, spread):
    return io.dsr_breakeven_trials(sr, var_sr, n, 0.0, 1.0 + 4.0 * (spread - 1.0) / sr**2)


# {
#   "責務": {"from_rule_grid": "規則の周辺の格子の結果から、最良と規則4の試行数の分岐点を出す"},
#   "処理": ["戻せる方の行で試行間の分散を求め、両方の行へ使う"],
#   "引数": {"data": "xlag_rule2_overfit.py の出力"},
#   "戻り値": {"rows": "行ごとの値。戻せない行は含めない"}
# }
def from_rule_grid(data):
    n, trials = data["日数"], data["設定数"]
    known, var_sr = {}, None
    for label in ("最良", "規則4"):
        sr = data[f"{label}の日シャープ"]
        spread = spread_from_psr(sr, data[f"PSR_{label}"], n)
        if spread is not None:
            known[label] = (sr, spread, data[f"DSR_{label}"])
            var_sr = var_sr_from_dsr(sr, data[f"DSR_{label}"], n, spread, trials)
    return {
        label: {
            "sharpe_daily": sr,
            "dsr_grid": prob,
            "grid_trials": trials,
            "var_sr": var_sr,
            "breakeven_trials": breakeven(sr, var_sr, n, spread),
        }
        for label, (sr, spread, prob) in known.items()
    }


# {
#   "責務": {"from_versions": "版ごとの結果(xlag_ev_overfit_run.py の出力)の上位の行の分岐点を出す"},
#   "引数": {"data": "出力のJSON", "top": "シャープの上位の行数"},
#   "戻り値": {"rows": "版ごとの値"}
# }
def from_versions(data, top=3):
    best = sorted(data["rows"].items(), key=lambda item: -item[1]["sharpe_daily"])[:top]
    rows = {}
    for name, row in best:
        sr = row["sharpe_daily"]
        spread = spread_from_track(sr, row["min_track_days"])
        if spread is not None:
            rows[name] = {
                "sharpe_daily": sr,
                "dsr_grid": row["dsr_versions"],
                "grid_trials": data["versions"],
                "dsr_listed": row["dsr_honest"],
                "listed_trials": data["honest_trials"],
                "var_sr": data["var_sr"],
                "breakeven_trials": breakeven(sr, data["var_sr"], data["days"], spread),
            }
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/audit/dsr_breakeven.json")
    args = ap.parse_args()
    found = {}
    for path in sorted((ROOT / "results/flows").glob("xlag*overfit*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "設定数" in data:
            found[path.name] = from_rule_grid(data)
        elif "rows" in data:
            found[path.name] = from_versions(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, rows in found.items():
        for label, row in rows.items():
            print(
                f"{name} | {label[:40]} | SR{row['sharpe_daily']:.3f} "
                f"DSR({row['grid_trials']}){row['dsr_grid']:.2f} "
                f"分岐点{row['breakeven_trials']:.0f}"
            )


if __name__ == "__main__":
    main()
