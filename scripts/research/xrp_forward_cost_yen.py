# {
#   "責務": {"xrp_forward_cost_yen": "急落後の反発の過去の取引表を、費用の仮定ごとの円とリスクに直す"},
#   "補足": [
#     "同時に1本、元手10万円。固定の建玉10万円の円と、全額の複利を出します",
#     "過去の取引表(R38)の費用だけを差し替えた感度の計算で、前向きの値ではありません"
#   ]
# }
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import xrp_forward_power as power

# 実測の全体、実測の大きく動いた直後、R38の仮定、2026年の水準の稼ぎ、全期間の水準の稼ぎ
COSTS_BP = (4.8, 5.9, 6.8, 12.7, 28.1)  # rules: R44の感度の場合分けの値
YEN_PER_BP = 10.0
CAPITAL = 100_000


# {
#   "責務": {"measures": "日ごとの損益から、円、年率シャープ、落ち込み、複利、落ち込みの確率を出す"},
#   "処理": ["確率は20日の塊を引き直した1年の道4000本で、山から2割以上落ちる割合です"],
#   "引数": {"day_bp": "暦の日ごとの損益(bp)", "seed": "乱数の種"},
#   "戻り値": ["指標の対応"]
# }
def measures(day_bp: np.ndarray, seed: int = 0) -> dict:
    yen = day_bp * YEN_PER_BP
    equity = np.r_[CAPITAL, CAPITAL + np.cumsum(yen)]
    ratio = day_bp / 1e4
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ratio) - 19, (4000, 19))
    paths = np.cumprod(
        1 + ratio[(starts[:, :, None] + np.arange(20)).reshape(4000, -1)[:, :365]], 1
    )
    peaks = np.maximum.accumulate(np.maximum(paths, 1), axis=1)
    return {
        "yen_per_year": float(yen.mean() * 365),
        "sharpe": float(day_bp.mean() / day_bp.std(ddof=1) * np.sqrt(365)),
        "max_drawdown_yen": float((np.maximum.accumulate(equity) - equity).max()),
        "worst_day_yen": float(yen.min()),
        "compound_per_year": float(np.prod(1 + ratio) ** (365 / len(ratio)) - 1),
        "drop20_in_year": float(((1 - paths / peaks).max(axis=1) >= 0.2).mean()),
    }


# {
#   "責務": {"main": "費用ごとに測ってJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["results/analysis/r44_cost_sensitivity.json を書きます"]
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rule = tomllib.loads(Path("config/xrp_forward.toml").read_text(encoding="utf-8"))
    trades = Path("results/analysis/r38_trades_share0.05.csv")
    found = {}
    for cost in COSTS_BP:
        day_bp, count, ts, net = power.history(trades, rule, cost)
        year = ts.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
        found[str(cost)] = measures(day_bp) | {
            "trades": int(len(net)),
            "yen_2026": float(net[year == 2026].sum() * YEN_PER_BP),
        }
        print(cost, {k: round(v, 4) for k, v in found[str(cost)].items()})
    out = Path("results/analysis/r44_cost_sensitivity.json")
    out.write_text(json.dumps(found, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
