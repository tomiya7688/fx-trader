"""R36の読み方の確認(結果を見た後の追加)。分解の偏りを乱数で、独立にずらす帰無の水準を過去の期間で調べます。"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from alloc_timing_run import load_matrix

from fx_trader.integration import alloc_timing as at
from fx_trader.integration.admissibility import apply_pool

# 日の番号(1970-01-01からの日数)の区切り。2019年まで、2020年から評価の前まで、評価の期間、全部
LAST = 20693
CUTS = ((None, 18261), (18262, 19599), (19600, LAST), (None, LAST))


# {
#   "責務": {"noise_bias": "持続のない乱数で、実際の配分と期間の平均の重みの差、平均の重みと等配分の差を測る"},
#   "引数": {"drift": "1本あたりの平均(揺れの単位)", "common": "流れの間の相関", "seeds": "繰り返し"},
#   "戻り値": {"result": "bp/日の平均と、差が負になった割合"}
# }
def noise_bias(drift: float, common: float, seeds: int = 30) -> dict:
    out = {}
    for name in ("B", "F"):
        diff, fixed_gain = [], []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            t, n = 1344, 100
            shared = rng.normal(size=(t, 1))
            own = rng.normal(size=(t, n))
            m = pd.DataFrame((np.sqrt(1 - common) * own + np.sqrt(common) * shared + drift) * 100.0)
            x = m.loc[at.WIN :]
            w = at.normalized_weights(m, at.allocator_scores(m)[name], at.WIN)
            fixed = at.fixed_portfolio(w, x)
            diff.append((at.portfolio(w, x) - fixed).mean())
            fixed_gain.append((fixed - at.equal_weight(x)).mean())
        out[name] = {
            "real_minus_fixed_bp": float(np.mean(diff)),
            "share_negative": float(np.mean(np.array(diff) < 0)),
            "fixed_minus_equal_bp": float(np.mean(fixed_gain)),
        }
    return out


# {
#   "責務": {"history": "同じ配分の日の損益の平均を、期間の区切りごとに出す"},
#   "引数": {"m": "版を当てた行列(最後の日まで)"},
#   "戻り値": {"table": "配分ごとの区切りの最初と最後の日、日数、bp/日、固定の建玉10万円の年の円"}
# }
def history(m: pd.DataFrame) -> dict:
    first = int(m.index.min()) + at.WIN
    scores = at.allocator_scores(m)
    x = m.loc[first:]
    out = {}
    for name in ("A", "B", "F", "G", "H"):
        if name == "A":
            pnl = at.equal_weight(x)
        else:
            pnl = at.portfolio(at.normalized_weights(m, scores[name], first), x)
        series = pd.Series(pnl, index=x.index)
        rows = []
        for a, b in CUTS:
            part = series.loc[a or first : b]
            rows.append(
                {
                    "first_day": int(part.index[0]),
                    "last_day": int(part.index[-1]),
                    "days": len(part),
                    "mean_bp": float(part.mean()),
                    # 前の期間は行がない暦の日があるので、暦の年数で割る
                    "yen_per_year": float(
                        part.sum() * 10.0 * 365 / (part.index[-1] - part.index[0] + 1)
                    ),
                }
            )
        out[name] = rows
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    base = load_matrix(Path("results/streams"))
    result = {
        "noise": {
            "independent_zero_mean": noise_bias(0.0, 0.0),
            "correlated_negative_mean": noise_bias(-0.05, 0.3),
        },
        "history": {p: history(apply_pool(base, p).loc[:LAST]) for p in ("clean", "strict")},
    }
    out = Path("results/analysis/alloc_timing_checks.json")
    text = json.dumps(result, ensure_ascii=False, indent=1)
    out.write_text(text + chr(10), encoding="utf-8")
    print(json.dumps(result["noise"]))
    for pool, table in result["history"].items():
        for name, rows in table.items():
            cells = [(r["days"], round(r["mean_bp"], 2), round(r["yen_per_year"])) for r in rows]
            print(pool, name, cells)


if __name__ == "__main__":
    main()
