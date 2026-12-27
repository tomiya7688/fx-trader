"""決済日の売りを建てない条件を、2025年末までで選び、2026年で確かめます。

先に --stage select (2025年末までの足だけを読む)を回し、その結果を固定してから
--stage check を回します。固定値は config/settlement_skip.toml です。注文も通信もしません。
"""

import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows import calendar
from fx_trader.flows import settlement_skip as sk

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/flows"
PARTS = ("move", "spread", "slip", "fee", "net")
WEEKDAYS = "月火水木金土日"


# {
#   "責務": {"build_days": "1つの標本の決済日ごとの損益、費用の内訳、特徴、見送りを作る"},
#   "処理": [
#     "五十日と月末の営業日からFXの休日を除く",
#     "全部の組の9時55分と10時10分がそろう日だけを建てる",
#     "組ごとの内訳を足し、流れと揺れと9時からの上げを付ける"
#   ],
#   "引数": {
#     "db": "価格の保存先", "config": "固定値", "sample": "標本の固定値",
#     "until": "読む最後の日", "features": "日→流れと揺れ", "holidays": "FXの休日"
#   },
#   "戻り値": {"rows": "日ごとの行"}
# }
def build_days(
    db: Path,
    config: dict,
    sample: dict,
    until: dt.date,
    features: dict,
    holidays: list[str],
) -> list[dict]:
    start = dt.date.fromisoformat(sample["start"])
    until = min(until, dt.date.fromisoformat(sample["until"]))
    gotobi = calendar.gotobi_days(start, until)
    month_end = calendar.month_end_days(start, until, "JP")
    days = [d for d in sorted(gotobi | month_end) if d.strftime("%m-%d") not in holidays]
    rule, cost = config["candidates"], config["cost"]
    pairs = sample["pairs"]
    clocks = (rule["pre_run_from"], sk.ENTRY, sk.EXIT)
    opens = sk.load_opens(db, sample["source"], pairs, days, clocks)
    per_pair = cost["capital_jpy"] * cost["cap"] / len(pairs)
    rows = []
    for day in days:
        if not all((day, sk.ENTRY) in opens[p] and (day, sk.EXIT) in opens[p] for p in pairs):
            continue
        trades = {
            p: sk.trade_parts(
                opens[p][day, sk.ENTRY],
                opens[p][day, sk.EXIT],
                per_pair,
                cost["lot"],
                cost["fee_rate"],
                cost["slippage_spreads"],
            )
            for p in pairs
        }
        pre_run = sk.basket_change(opens, (day, rule["pre_run_from"]), (day, sk.ENTRY))
        feature = features[day]
        books = [opens[p][day, sk.ENTRY] for p in pairs]
        rows.append(
            {
                "day": day.isoformat(),
                **{k: sum(t[k] for t in trades.values()) for k in (*PARTS, "notional")},
                "pairs": {p: {k: t[k] for k in PARTS} for p, t in trades.items()},
                "kind": "五十日と月末"
                if day in gotobi and day in month_end
                else ("月末だけ" if day in month_end else "五十日だけ"),
                "weekday": WEEKDAYS[day.weekday()],
                "pre_run": pre_run,
                **feature,
                "spread_bp": float(np.mean([(a - b) / (a + b) * 2e4 for b, a in books])),
                "skip": sk.skip_flags(pre_run, feature, rule["pre_run_min"]),
            }
        )
    return rows


# {
#   "責務": {"load_features": "副の取得元の9時55分の値から、営業日ごとの流れと揺れを作る"},
#   "引数": {"db": "価格の保存先", "config": "固定値", "until": "最後の日"},
#   "処理": ["営業日の始値を読み、前の営業日までの値で特徴を作る"],
#   "戻り値": {"features": "日→流れと揺れ"}
# }
def load_features(db: Path, config: dict, until: dt.date) -> dict:
    source, rule = config["feature"], config["candidates"]
    days = calendar.business_days(dt.date.fromisoformat(source["start"]), until, "JP")
    opens = sk.load_opens(db, source["source"], source["pairs"], days, (sk.ENTRY,))
    return sk.regime_features(
        opens,
        days,
        rule["trend_days"],
        rule["vol_days"],
        rule["vol_history"],
        rule["vol_min_history"],
    )


# {
#   "責務": {"arrays": "行の列を、円の配列と(候補×日)の見送りにする"},
#   "処理": ["候補の順に並べる"],
#   "引数": {"rows": "日ごとの行"},
#   "戻り値": {"arrays": "(円, 見送り)"}
# }
def arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    values = np.array([r["net"] for r in rows])
    masks = np.array([[r["skip"][c] for r in rows] for c in sk.CANDIDATES], dtype=bool)
    return values, masks


# {
#   "責務": {"describe": "1つの標本の3候補の成績を出す"},
#   "処理": ["候補ごとに建てる側と見送る側を集計する"],
#   "引数": {"rows": "日ごとの行", "rule": "判定の固定値"},
#   "戻り値": {"rows_by_candidate": "候補→集計"}
# }
def describe(rows: list[dict], rule: dict) -> dict:
    values, masks = arrays(rows)
    return {
        name: sk.describe_skip(values, mask, rule["mean_block"], rule["draws"], rule["seed"])
        for name, mask in zip(sk.CANDIDATES, masks, strict=True)
    }


# {
#   "責務": {"breakdown": "分類ごとの日数と、費用の項目の合計を出す"},
#   "処理": ["分類の値ごとに行を集めて足す"],
#   "引数": {"rows": "日ごとの行", "key": "行から分類を返す関数"},
#   "戻り値": {"table": "分類→日数と合計"}
# }
def breakdown(rows: list[dict], key) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return {
        name: {"days": len(g), **{k: sum(r[k] for r in g) for k in PARTS}}
        for name, g in sorted(groups.items())
    }


# {
#   "責務": {"decompose": "1つの期間の損益を、項目、組、日の種類、曜日、局面、月に分ける"},
#   "処理": [
#     "組ごとの合計と、分類ごとの合計を出す",
#     "負けの集中を見るため、損の大きい3日と、それを除いた合計を出す"
#   ],
#   "引数": {"rows": "日ごとの行"},
#   "戻り値": {"result": "分解の辞書"}
# }
def decompose(rows: list[dict]) -> dict:
    worst = sorted(rows, key=lambda r: r["net"])[:3]
    total = sum(r["net"] for r in rows)
    notional = sum(r["notional"] for r in rows)
    return {
        "days": len(rows),
        "total": {k: sum(r[k] for r in rows) for k in PARTS},
        "per_day_bp": {k: sum(r[k] for r in rows) / notional * 1e4 for k in PARTS},
        "mean_spread_bp_at_entry": float(np.mean([r["spread_bp"] for r in rows])),
        "win_days": sum(r["net"] > 0 for r in rows),
        "pairs": {
            p: {k: sum(r["pairs"][p][k] for r in rows) for k in PARTS} for p in rows[0]["pairs"]
        },
        "kind": breakdown(rows, lambda r: r["kind"]),
        "weekday": breakdown(rows, lambda r: r["weekday"]),
        "month": breakdown(rows, lambda r: r["day"][:7]),
        "pre_run": breakdown(rows, lambda r: "上げなし" if r["skip"]["c1"] else "上げあり"),
        "trend": breakdown(rows, lambda r: "円安の流れ" if r["skip"]["c2"] else "それ以外"),
        "vol": breakdown(rows, lambda r: "揺れ小" if r["skip"]["c3"] else "それ以外"),
        "worst_days": [{"day": r["day"], "net": r["net"], "move": r["move"]} for r in worst],
        "total_without_worst3": total - sum(r["net"] for r in worst),
    }


# {
#   "責務": {"chance_range": "2026年の1日平均が、2025年までの主の標本から見て偶然の範囲かを出す"},
#   "処理": [
#     "両方の平均の区間と、差の区間を定常ブートストラップで出す",
#     "副と主をつないだ過去で、同じ日数の連続した窓の合計が2026年以下の割合を出す"
#   ],
#   "引数": {"before": "主の2025年までの行", "after": "2026年の行", "older": "副の行", "rule": "固定値"},
#   "戻り値": {"result": "区間と割合"}
# }
def chance_range(before: list[dict], after: list[dict], older: list[dict], rule: dict) -> dict:
    values = np.array([r["net"] for r in before + after])
    later = np.zeros(len(values), dtype=bool)
    later[len(before) :] = True
    new = values[later]
    args = (rule["mean_block"], rule["draws"], rule["seed"])
    history = np.array([r["net"] for r in older + before])
    sums = np.convolve(history, np.ones(len(new)), mode="valid")
    return {
        "mean_before": float(values[~later].mean()),
        "mean_after": float(new.mean()),
        "ci_before": sk.mean_ci(values[~later], *args),
        "ci_after": sk.mean_ci(new, *args),
        # 建てる側=2025年まで、見送る側=2026年として、平均の差(前−後)の区間を出す
        "ci_before_minus_after": sk.gap_ci(values, later, *args),
        "windows": len(sums),
        "windows_at_or_below_2026": int((sums <= new.sum()).sum()),
    }


# {
#   "責務": {"match_replay": "主の標本の日ごとの円を、再生の結果と突き合わせる"},
#   "処理": [
#     "期間の中の再生の建てた日と日付がそろうことと、差が1円以内であることを確かめる"
#   ],
#   "引数": {"rows": "主の行", "until": "比べる最後の日"},
#   "戻り値": {"result": "日数と最大の差"},
#   "エラー": {"ValueError": "日がそろわないか、差が1円を超える"}
# }
def match_replay(rows: list[dict], until: dt.date) -> dict:
    replay = json.loads((OUT / "settlement_replay.json").read_text(encoding="utf-8"))
    column = f"col{len(replay['columns']) - 1}"
    known = {
        d["day"]: d[column]
        for d in replay["days"]
        if d["day"] <= until.isoformat() and d["status"] == "entered"
    }
    mine = {r["day"]: r["net"] for r in rows}
    if set(known) != set(mine):
        raise ValueError(f"再生と日がそろいません: {sorted(set(known) ^ set(mine))[:5]}")
    gap = max(abs(known[d] - mine[d]) for d in known)
    if gap > 1:
        raise ValueError(f"再生との差が大きすぎます: {gap}")
    return {"days": len(known), "max_gap_jpy": gap, "total_jpy": sum(mine.values())}


# {
#   "責務": {"main": "選ぶ段か確かめる段を回して、結果をJSONに書く"},
#   "処理": [
#     "選ぶ段は2025年末までの足だけを読み、条件を判定する",
#     "確かめる段は固定した選定の結果を読み、2026年の見送りと分解を出す"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["results/flows に段ごとのJSONを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="決済日の売りを建てない条件の判定")
    parser.add_argument("--db", type=Path, required=True, help="価格の保存先(読むだけ)")
    parser.add_argument("--stage", choices=("select", "check"), required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    config = tomllib.loads((ROOT / "config/settlement_skip.toml").read_text(encoding="utf-8"))
    holidays = tomllib.loads((ROOT / "config/default.toml").read_text(encoding="utf-8"))[
        "fx_holidays"
    ]
    rule, periods = config["rule"], config["periods"]
    cut = dt.date.fromisoformat(periods["select_until"])
    until = cut if args.stage == "select" else dt.date.fromisoformat(periods["check_until"])
    features = load_features(args.db, config, until)
    fxcm = build_days(args.db, config, config["samples"]["fxcm"], cut, features, holidays)
    gmo = build_days(args.db, config, config["samples"]["gmo"], until, features, holidays)
    before = [r for r in gmo if r["day"] <= cut.isoformat()]
    if args.stage == "select":
        tables = {"gmo": describe(before, rule), "fxcm": describe(fxcm, rule)}
        parts = [arrays(before), arrays(fxcm)]
        test = sk.shift_maxt(
            [v for v, _ in parts], [m for _, m in parts], rule["draws"], rule["seed"]
        )
        p = dict(zip(sk.CANDIDATES, test["p"], strict=True))
        out = {
            "until": cut.isoformat(),
            "replay_match": match_replay(before, cut),
            **tables,
            "maxt_t": dict(zip(sk.CANDIDATES, test["t"], strict=True)),
            "adjusted_p": p,
            **sk.select_candidate(
                tables["gmo"], tables["fxcm"], p, rule["alpha"], rule["min_days"]
            ),
        }
        shown = out
    else:
        chosen = json.loads((OUT / "settlement_skip_select.json").read_text(encoding="utf-8"))
        after = [r for r in gmo if r["day"] >= periods["check_from"]]
        later = build_days(
            args.db,
            config,
            {**config["samples"]["fxcm"], "start": periods["check_from"], "until": str(until)},
            until,
            features,
            holidays,
        )
        tables = {"gmo": describe(after, rule), "fxcm": describe(later, rule)}
        name = chosen["selected"]
        verdict = "どの候補も選ぶ条件を通らない"
        if name is not None:
            row = tables["gmo"][name]
            if not (
                row["skipped_total_jpy"] < 0 and row["kept_mean_jpy"] > row["skipped_mean_jpy"]
            ):
                verdict = "2026年で再現しない"
            elif row["gap_ci_jpy"][0] > 0:
                verdict = "2026年で確かめた"
            else:
                verdict = "向きは合うが区間が0をまたぐ"
        out = {
            "period": [periods["check_from"], until.isoformat()],
            "selected": name,
            "verdict": verdict,
            "replay_match": match_replay(gmo, until),
            **tables,
            "chance_range": chance_range(before, after, fxcm, rule),
            "decompose": {
                "gmo_2026": decompose(after),
                "gmo_to_2025": decompose(before),
                "fxcm_to_2023": decompose(fxcm),
                "fxcm_2026": decompose(later),
            },
            "days": after,
        }
        shown = {k: out[k] for k in ("selected", "verdict", "replay_match", "chance_range")}
        shown["gmo"] = tables["gmo"]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"settlement_skip_{args.stage}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(shown, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
