"""決済日の執行の費用の中間判定(40回)の区間の作り方を、仮定した分布の模擬で比べます。

実測の分布ではありません(遅れ3秒の追加の滑りの記録は1日分)。固定値は config/settle_cost_interim.toml です。
実行: python scripts/research/settle_cost_interval_sim.py --out results/analysis/settle_cost_interval.json
"""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("normal_sd3", "t3_sd3", "right_spike", "right_lognormal", "left_spike")
T_DRAWS = 200_000
BOOT_SAMPLES = 4_000  # 百分位のブートストラップは重いので、この標本数だけで数えます
BOOT_B = 2_000


# {
#   "責務": {"draw": "仮定した分布から、平均がmuの日の値を引く"},
#   "引数": {"rng": "乱数", "kind": "分布の名前", "mu": "真の平均bp", "size": "形"},
#   "戻り値": {"values": "日の値"}
# }
def draw(rng: np.random.Generator, kind: str, mu: float, size: tuple) -> np.ndarray:
    if kind == "normal_sd3":
        return rng.normal(mu, 3, size)
    if kind == "t3_sd3":
        return mu + rng.standard_t(3, size) * 3 / np.sqrt(3)
    if kind == "right_spike":  # 1割の日だけ大きい不利な滑り
        return mu * 10 * (rng.random(size) < 0.1)
    if kind == "right_lognormal":
        return rng.lognormal(0, 1.5, size) / np.exp(1.125) * mu
    return mu + 1 - 10 * (rng.random(size) < 0.1)  # 1割の日だけ大きい有利な滑り


# {
#   "責務": {"main": "分布と真の平均ごとに、下限がしきい値を超える割合を2つの区間で数える"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["--outを指定すれば結果を書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="中間判定の区間の作り方の模擬")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cfg = tomllib.loads((ROOT / "config/settle_cost_interim.toml").read_text("utf-8"))["judge"]
    n, t_crit, limit = cfg["days"], cfg["t_crit"], cfg["threshold_bp"]
    rng = np.random.default_rng(36)
    found: dict = {}
    for kind in KINDS:
        for mu in (limit, 1.5 * limit, 2 * limit):
            a = draw(rng, kind, mu, (T_DRAWS, n))
            lower = a.mean(1) - t_crit * a.std(1, ddof=1) / np.sqrt(n)
            index = rng.integers(0, n, (BOOT_B, n))
            boot = [np.quantile(r[index].mean(1), 0.025) > limit for r in a[:BOOT_SAMPLES]]
            row = {"t": float(np.mean(lower > limit)), "percentile_bootstrap": float(np.mean(boot))}
            found.setdefault(kind, {})[f"{mu:.2f}"] = row
            print(kind, f"{mu:.2f}", row)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
