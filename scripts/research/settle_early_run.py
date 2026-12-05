# ruff: noqa: E501
"""決済日の売りを早く建てる版の、過去の検出力と円を出し、前向きの記録を固定した件数で判定します(R47)。

固定値は config/settle_early.toml です。注文は出しません。投資の助言ではありません。
過去: python scripts/research/settle_early_run.py history --db data/fx_trader.sqlite3
前向き: python scripts/research/settle_early_run.py judge --records results/flows/forward_daily.jsonl
"""

import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from fx_trader.flows import calendar, settle_early
from fx_trader.flows import settlement_null as sn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r32_gotobi_execution as r32  # noqa: E402
import settlement_null_run as r43  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ZONE = ZoneInfo("Asia/Tokyo")
# (建ての分, 持つ分, 向き)。返しは基準+15分で固定し、建てだけを1分ずらします
VARIANTS = [(-1, 16, -1), (0, 15, -1), (1, 14, -1)]


# {
#   "責務": {"period_matrix": "1期間の決済日の、日×(早い, 元, 遅い)の費用後bpを作る"},
#   "処理": ["組ごとに3つの版を出し、全部の組と版がそろう日だけを残して組の平均にします"],
#   "引数": {"db": "足の保存先", "period": "期間の定義", "anchor": "基準の時刻", "fee": "往復の手数料bp"},
#   "戻り値": {"matrix": "日×3", "years": "期間の年数", "settle": "決済日の数", "days": "表の行の日"}
# }
def period_matrix(
    db: Path, period: dict, anchor: str, fee: float
) -> tuple[np.ndarray, float, int, list]:
    start, end = (dt.date.fromisoformat(period[k]) for k in ("after", "before"))
    _, settle = r43.days_of(start, end)
    anchors = calendar.local_ms(sorted(settle), anchor, "Asia/Tokyo")
    base = int(anchors[0]) % r43.DAY_MS
    window = (base - 60_000, base + 15 * 60_000)
    lo, hi = (int(dt.datetime.combine(d, dt.time(), ZONE).timestamp() * 1000) for d in (start, end))
    each = []
    for pair in period["pairs"]:
        books = tuple(
            r43.load_window(db, period["source"], pair, s, lo, hi, window) for s in ("bid", "ask")
        )
        if not all(books):
            raise SystemExit(f"価格がありません: {pair} {period['source']}")
        each.append(sn.variant_matrix({pair: books}, anchors, VARIANTS, fee))
    stacked = np.array(each)
    whole = np.isfinite(stacked).all(axis=(0, 2))
    days = [d for d, ok in zip(sorted(settle), whole, strict=True) if ok]
    return stacked[:, whole].mean(axis=0), (end - start).days / 365.25, len(settle), days


# {
#   "責務": {"breakdown": "年と日の種類(月末か、ほかの五十日か)ごとの3版の平均と、建玉を元手に合わせた複利を返す"},
#   "処理": ["結果を見る前の登録に含まない探索の集計です", "複利は毎回の元手に倍率をかけて建てる版です"],
#   "引数": {"matrix": "日×3", "days": "行の日", "years": "期間の年数", "leverage": "倍率", "slips": "足す往復の滑りbpの列"},
#   "戻り値": {"found": "年ごと、種類ごと、滑りごとの複利の年率と最大の落ち込み"}
# }
def breakdown(
    matrix: np.ndarray, days: list, years: float, leverage: float, slips=(0.0, 1.0, 2.0)
) -> dict:
    ends = calendar.month_end_days(days[0], days[-1], "JP")
    groups = {str(y): [d.year == y for d in days] for y in sorted({d.year for d in days})}
    groups["月末"] = [d in ends for d in days]
    groups["月末以外の五十日"] = [d not in ends for d in days]
    found: dict = {"groups": {}, "compound": {}}
    for name, mask in groups.items():
        part = matrix[np.array(mask)]
        if len(part):
            found["groups"][name] = {
                "days": int(len(part)),
                "mean_bp": [round(float(v), 3) for v in part.mean(axis=0)],
            }
    for slip in slips:
        row = {}
        for label, column in zip(("early", "base", "late"), matrix.T, strict=True):
            curve = np.concatenate([[1.0], np.cumprod(1 + leverage * (column - slip) / 1e4)])
            row[label] = {
                "annual_growth": round(float(curve[-1] ** (1 / years) - 1), 4),
                "max_drawdown": round(float((1 - curve / np.maximum.accumulate(curve)).max()), 4),
            }
        found["compound"][str(slip)] = row
    return found


# {
#   "責務": {"history": "過去の期間ごとの3版の円と差、判定の通る割合を書く"},
#   "引数": {"db": "足の保存先", "cfg": "config/settle_early.toml", "base": "config/settlement_null.toml"},
#   "戻り値": {"found": "期間ごとの結果"}
# }
def history(db: Path, cfg: dict, base: dict) -> dict:
    hist = cfg["history"]
    boot = base["bootstrap"]
    money = {
        **cfg["money"],
        "bootstrap_block": boot["mean_block"],
        "bootstrap_b": boot["draws"],
        "seed": boot["seed"],
    }
    found: dict = {}
    for name in hist["db_periods"]:
        matrix, years, settle, days = period_matrix(
            db, base["periods"][name], base["anchor"], base["fee_roundtrip_bp"]
        )
        early, on_time, late = matrix.T
        means = matrix.mean(axis=0).tolist()
        found[name] = {
            "settlement_days": settle,
            "used_days": int(len(matrix)),
            "early": r32.describe(early, years, money),
            "base": r32.describe(on_time, years, money),
            "late": r32.describe(late, years, money),
            "early_minus_late": r32.describe(early - late, years, money),
            "early_minus_base": r32.describe(early - on_time, years, money),
            "gap_sd_bp": round(float((early - late).std(ddof=1)), 3),
            "break_even_late_share": settle_early.break_even_late_share(*means),
            "posthoc": breakdown(matrix, days, years, cfg["money"]["leverage"]),
            "operating": settle_early.operating(
                matrix, cfg["judge"], hist["scales"], hist["draws"], hist["seed"]
            ),
        }
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="決済日の売りを早く建てる版を調べます")
    parser.add_argument("mode", choices=["history", "judge"])
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--records", type=Path, default=Path("results/flows/forward_daily.jsonl"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "config/settle_early.toml").read_text(encoding="utf-8"))
    if args.mode == "judge":
        rows = [
            json.loads(line)
            for line in args.records.read_text(encoding="utf-8").splitlines()
            if line
        ]
        # 確定した判定は最初の1回を保存して固定します
        kept = args.out or Path("results/flows/settle_early_judge.json")
        found = settle_early.keep_first(kept, settle_early.judge(rows, cfg["judge"]))
    else:
        base = tomllib.loads((ROOT / "config/settlement_null.toml").read_text(encoding="utf-8"))
        found = history(args.db, cfg, base)
    text = json.dumps(found, ensure_ascii=False, indent=1)
    if args.out and args.mode == "history":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(
        text
        if args.mode == "judge"
        else json.dumps(
            {
                k: {
                    x: v[x]
                    for x in ("used_days", "gap_sd_bp", "break_even_late_share", "operating")
                }
                for k, v in found.items()
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
