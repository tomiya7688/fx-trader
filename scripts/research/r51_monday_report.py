"""週明けの行(R51)の判定の予想から、元手10万円の円と、足した行の分解を作る。
設計は docs/features/prediction-scoreboard.md の「週明けの行」。

  python scripts/research/r51_monday_report.py --cache <作業フォルダ>
"""

import argparse
import json
from dataclasses import replace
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
#   "責務": {"_split": "行を組に分けて、大きさと向きと金を、日の再標本の95%区間つきでまとめる"},
#   "引数": {"p": "予想", "groups": "組の名前と、残す行がTrueの配列"},
#   "戻り値": {"table": "組ごとのrows、要約、size_vs_base(正なら基準より良い)、money(bp/日)の区間"}
# }
def _split(p: sb.Predictions, groups: dict) -> dict:
    keys = ("size_skill", "brier", "auc", "trades", "money_per_day_bp")
    table = {}
    for name, pick in groups.items():
        if not pick.any():
            continue
        part = sb._subset(p, pick)
        found, daily = sb.summarize(part), sb.daily_metrics(part)
        table[name] = {
            "rows": int(pick.sum()),
            **{k: found[k] for k in keys},
            "size_vs_base": sb._interval(daily["base_err"] - daily["size_err"]),
            "money": sb._interval(daily["money"]),
        }
    return table


# {
#   "責務": {"causal_median_factor": "過去の行だけから、大きさの誤差の絶対値を最小にする掛け目を日ごとに作る"},
#   "処理": [
#     "実際の大きさと予想の比の、予想を重みにした中央値を使う",
#     "その日よりgap日以上前で、window日の中の行だけを使う"
#   ],
#   "引数": {
#     "day": "行の日(昇順)", "actual": "実際の大きさ", "size": "予想の大きさ",
#     "window": "使う日数", "gap": "空ける日数(目的の値の漏れを防ぐ)", "min_rows": "必要な行"
#   },
#   "戻り値": {"factor": "行ごとの掛け目。行が足りない日はnan"},
#   "エラー": ["dayが昇順でなければValueError"]
# }
def causal_median_factor(
    day: np.ndarray, actual: np.ndarray, size: np.ndarray,
    window: int = 365, gap: int = 2, min_rows: int = 1000,
) -> np.ndarray:  # fmt: skip
    day = np.asarray(day, dtype=np.int64)
    if np.any(np.diff(day) < 0):
        raise ValueError("dayは昇順で渡します")
    usable = size > 0
    ratio = np.where(usable, actual / np.where(usable, size, 1.0), 0.0)
    order = np.argsort(ratio, kind="stable")
    factor = np.full(len(day), np.nan)
    for today in np.unique(day):
        first, last = np.searchsorted(day, (today - gap - window + 1, today - gap + 1))
        pick = order[(order >= first) & (order < last)]
        pick = pick[usable[pick]]
        if len(pick) < min_rows:
            continue
        total = np.cumsum(size[pick])
        factor[day == today] = ratio[pick[np.searchsorted(total, total[-1] / 2)]]
    return factor


# {
#   "責務": {"_recalibration": "大きさの予想を、過去だけの中央値の掛け目で直した場合を測る(探索)"},
#   "引数": {"base": "今の版の予想", "candidate": "行を足した予想"},
#   "戻り値": {"found": "掛け目の分布と、行の組ごとの直す前後の成績と差の区間"}
# }
def _recalibration(base: sb.Predictions, candidate: sb.Predictions) -> dict:
    added = sb.split_added(base, candidate)[2]
    # 時刻は分の区切りなので、銘柄の番号を足しても組が重ならない
    shared = ~np.isin(candidate.ts_ms + candidate.symbol, added.ts_ms + added.symbol)
    day = candidate.ts_ms // (24 * _HOUR_MS)
    actual = np.abs(candidate.change) / candidate.close
    factor = causal_median_factor(day, actual, candidate.size / candidate.close)
    known = np.isfinite(factor)
    fixed = replace(candidate, size=candidate.size * np.where(known, factor, 1.0))
    found = {"factor_quantiles": np.quantile(factor[known], (0.05, 0.5, 0.95)).tolist()}
    for name, pick in (("all", known), ("common", known & shared), ("added", known & ~shared)):
        before, after = sb._subset(candidate, pick), sb._subset(fixed, pick)
        old, new = sb.daily_metrics(before), sb.daily_metrics(after)
        keys_ = ("size_skill", "trades", "money_per_day_bp")
        found[name] = {
            "rows": int(pick.sum()),
            "before": {k: sb.summarize(before)[k] for k in keys_},
            "after": {k: sb.summarize(after)[k] for k in keys_},
            "size_vs_base_after": sb._interval(new["base_err"] - new["size_err"]),
            "size_gain": sb._interval(old["size_err"] - new["size_err"]),
            "money_gain": sb._interval(new["money"] - old["money"]),
            "money_after": sb._interval(new["money"]),
        }
    return found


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
    hours = hours_since_open(added.ts_ms)
    # 1970-01-01は木曜日
    weekday = (added.ts_ms // (24 * _HOUR_MS) + 3) % 7
    found = {
        "capital_jpy": _CAPITAL,
        "money": money,
        "added_by_hours_since_open": _split(
            added,
            {
                f"{low}-{high}h": (hours >= low) & (hours < high)
                for low, high in ((0, 6), (6, 12), (12, 24), (24, 36), (36, 168))
            },
        ),
        "added_by_weekday": _split(
            added, {name: weekday == i for i, name in ((6, "sun"), (0, "mon"), (1, "tue"))}
        ),
        "added_decompose": sb.decompose(added),
        "size_median_recalibration": _recalibration(base, cand),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(f"done {args.out.name}")


if __name__ == "__main__":
    main()
