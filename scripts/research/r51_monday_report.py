"""週明けの行(R51)の判定の予想から、元手10万円の円と、足した行の分解を作る。
設計は docs/features/prediction-scoreboard.md の「週明けの行」。

  python scripts/research/r51_monday_report.py --cache <作業フォルダ>
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fx_trader.analysis.capital_metrics import max_drawdown, ruin_probability
from fx_trader.predict import scoreboard as sb
from fx_trader.predict.features import MINUTE_MS

ROOT = Path(__file__).resolve().parents[2]
_HOUR_MS = 60 * MINUTE_MS
# 日曜21:00 UTC(1970-01-04)
_REOPEN_MS = 93 * _HOUR_MS
_CAPITAL = 100_000.0


# {
#   "責務": {"calendar_money": "取引日の損益(bp)を、行のない日を0にした暦日の列にして、元手の円の成績にする"},
#   "処理": ["日の抜けを0で埋める", "倍率を掛けて複利にする", "平均10日のかたまりの再標本で、1年のうちに元手が半分になる確率を出す"],
#   "引数": {"daily": "dayとmoney(bp)", "capital": "元手(円)", "multiple": "建玉の倍率"},
#   "戻り値": {"found": "days、total_jpy、final_yen、cagr、worst_day_yen、max_drawdown、ruin_p、sharpe"}
# }
def calendar_money(daily: dict, capital: float, multiple: float) -> dict:
    day = np.asarray(daily["day"], dtype=np.int64)
    r = np.zeros(int(day[-1] - day[0]) + 1)
    r[day - day[0]] = np.asarray(daily["money"], dtype=float) / 1e4 * multiple
    # 元手を使い切った後は、元手0のままにする
    equity = capital * np.cumprod(np.maximum(1.0 + r, 0.0))
    before = np.concatenate(([capital], equity[:-1]))
    years = len(r) / 365.0
    sd = r.std(ddof=1)
    return {
        "days": len(r),
        "final_yen": float(equity[-1]),
        "total_jpy": float(equity[-1] - capital),
        "cagr": float((equity[-1] / capital) ** (1 / years) - 1) if equity[-1] > 0 else -1.0,
        "worst_day_yen": float(np.min(equity - before)),
        "max_drawdown": max_drawdown(r)[0],
        "ruin_p": ruin_probability(r),
        "sharpe": float(r.mean() / sd * np.sqrt(365.0)) if sd > 0 else 0.0,
    }


# {
#   "責務": {"hours_since_open": "時刻が、直近の日曜21時(UTC)から何時間後かを返す"},
#   "引数": {"ts_ms": "時刻(UTCのミリ秒)"},
#   "戻り値": {"hours": "時間(整数)"}
# }
def hours_since_open(ts_ms: np.ndarray) -> np.ndarray:
    return ((np.asarray(ts_ms, dtype=np.int64) - _REOPEN_MS) % (168 * _HOUR_MS)) // _HOUR_MS


# {
#   "責務": {"_buckets": "足した行を、週の開きからの時間で分けて、大きさと向きと金をまとめる"},
#   "引数": {"p": "足した行の予想"},
#   "戻り値": {"table": "時間の区分ごとのrows、size_skill、brier、trades、money_per_day_bp"}
# }
def _buckets(p: sb.Predictions) -> dict:
    hours = hours_since_open(p.ts_ms)
    table = {}
    for low, high in ((0, 6), (6, 12), (12, 24), (24, 36), (36, 168)):
        pick = (hours >= low) & (hours < high)
        if not pick.any():
            continue
        part = sb._subset(p, pick)
        found = sb.summarize(part)
        table[f"{low}-{high}h"] = {
            "rows": int(pick.sum()),
            **{k: found[k] for k in ("size_skill", "brier", "auc", "trades", "money_per_day_bp")},
        }
    return table


# {
#   "責務": {"main": "控えた予想を読み、円と分解を結果のファイルへ書く"},
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--name", default="v5_monday")
    parser.add_argument("--out", type=Path, default=ROOT / "results/analysis/r51_monday_rows.json")
    args = parser.parse_args()
    base, cand = (
        sb.load_predictions(args.cache / f"pred-fx-{args.name}-{label}.npz")
        for label in ("base", "candidate")
    )
    added = sb.split_added(base, cand)[2]
    parts = {"base": base, "candidate": cand, "added": added}
    daily = {key: sb.daily_metrics(value) for key, value in parts.items()}
    cutoff = int(daily["candidate"]["day"][-1]) - 365
    money = {}
    for key, value in daily.items():
        recent = value["day"] > cutoff
        year = {k: value[k][recent] for k in ("day", "money")}
        money[key] = {
            f"{multiple}x": {
                "all": calendar_money(value, _CAPITAL, multiple),
                "365": calendar_money(year, _CAPITAL, multiple),
            }
            for multiple in (1, 5, 20)
        }
    found = {
        "capital_jpy": _CAPITAL,
        "money": money,
        "added_by_hours_since_open": _buckets(added),
        "added_decompose": sb.decompose(added),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(f"done {args.out.name}")


if __name__ == "__main__":
    main()
