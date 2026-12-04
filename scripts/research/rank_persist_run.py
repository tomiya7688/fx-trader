# {
#   "責務": {"main": "流れの順位が翌日に残るかを、基準・窓・本数ごとに測り、日をずらす帰無と比べる"},
#   "補足": [
#     "固定した条件は docs/verification/20261204-rank-persistence.md にあります",
#     "2026-08-29以降は読みません。発注はしません"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat
from fx_trader.integration.persistence import (
    drop_broken_streams,
    rank_persistence,
    shift_within_span,
)
from fx_trader.integration.streams import build_book

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p7_selection_run import _load_streams  # noqa: E402

START = dt.date(2021, 1, 1)
END = dt.date(2026, 8, 28)
SPLITS = {
    "2021-2023": (2021, 2023),
    "2024": (2024, 2024),
    "2025": (2025, 2025),
    "2026": (2026, 2026),
}
LOOKBACKS = {30: 10, 90: 20}
KS = (1, 10, 100, 400)


# {
#   "責務": {"_number": "日付を1970年1月1日からの日の番号にする"},
#   "引数": {"day": "日付"},
#   "戻り値": {"n": "日の番号"}
# }
def _number(day: dt.date) -> int:
    return (day - dt.date(1970, 1, 1)).days


# {
#   "責務": {"_means": "区分ごとと全期間の、欠測でない日の平均を出す"},
#   "引数": {"x": "日の列", "masks": "区分名から日の真偽値への辞書"},
#   "戻り値": {"found": "区分名から平均(日が無ければNone)"}
# }
def _means(x: np.ndarray, masks: dict) -> dict:
    found = {}
    for name, mask in masks.items():
        part = x[mask & ~np.isnan(x)]
        found[name] = round(float(part.mean()), 5) if part.size else None
    return found


# {
#   "責務": {"_null_mean": "帰無の回ごとの平均のうち、値がある回の平均を出す"},
#   "引数": {"runs": "帰無の回ごとの結果", "kind": "zかbp", "split": "区分名"},
#   "戻り値": {"m": "平均(どの回にも値が無ければNone)"}
# }
def _null_mean(runs: list, kind: str, split: str) -> float | None:
    values = [r[kind][split] for r in runs if r[kind][split] is not None]
    return round(float(np.mean(values)), 5) if values else None


# {
#   "責務": {"_top_report": "帰無なしで、上位の翌日の損益そのものの区分ごとの値と、出所ごとの隣の日の自己相関を出す"},
#   "処理": [
#     "区分ごとに平均・HAC t値・中央値・標準偏差・良い上位10日を除く平均を出す",
#     "出所(ファイル名)ごとに、取引日が100日以上ある流れの隣の日の自己相関の中央値を出す"
#   ],
#   "引数": {"book": "流れの表", "alive": "期間内かどうか", "masks": "区分名から日の真偽値", "lookback": "窓の日数", "ks": "本数の組"},
#   "戻り値": {"found": "上位の損益と自己相関の辞書"}
# }
def _top_report(book, alive: np.ndarray, masks: dict, lookback: int, ks: tuple) -> dict:
    cells = rank_persistence(
        book.pnl, book.active, alive, lookback=lookback, ks=ks, min_active=LOOKBACKS[lookback]
    )
    found = {"上位の翌日bp": {}, "出所ごとの隣の日の自己相関": {}}
    for k in ks:
        x = cells[("mean", k)]["bp_top"]
        for split, mask in masks.items():
            part = x[mask & ~np.isnan(x)]
            if part.size < 30:
                continue
            found["上位の翌日bp"][f"L{lookback}|K{k}|{split}"] = {
                "日数": int(part.size),
                "平均": round(float(part.mean()), 3),
                "t_hac": round(float(hac_tstat(part)["t"]), 3),
                "中央値": round(float(np.median(part)), 3),
                "標準偏差": round(float(part.std()), 1),
                "良い10日を除く平均": round(float(np.sort(part)[:-10].mean()), 3),
            }
    sources: dict = {}
    for j, name in enumerate(book.names):
        days = np.flatnonzero(book.active[:, j])
        if days.size < 100:
            continue
        x = book.pnl[days.min() : days.max() + 1, j]
        if x.std() > 0:
            sources.setdefault(name.split("|")[0], []).append(np.corrcoef(x[1:], x[:-1])[0, 1])
    found["出所ごとの隣の日の自己相関"] = {
        k: {"中央値": round(float(np.median(v)), 4), "本数": len(v)}
        for k, v in sorted(sources.items())
    }
    return found


# {
#   "責務": {"main": "実データと帰無を測り、判定を付けて結果のJSONを書く"},
#   "処理": [
#     "流れを表にし、流れの期間内の印を作る",
#     "窓ごとに実データと帰無を測る。HAC t値の片側の確率を24通りでBH調整する"
#   ],
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["results/integration/rank_persistence.json を書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="流れの順位の持続を測ります")
    parser.add_argument("--streams-dir", type=Path, default=Path("results/streams"))
    parser.add_argument("--nulls", type=int, default=20)
    parser.add_argument("--top-only", action="store_true", help="帰無なしで上位の損益だけを出す")
    parser.add_argument("--gap", type=int, default=0, help="窓と採点日の間に空ける日数")
    parser.add_argument("--lookbacks", type=int, nargs="+", default=sorted(LOOKBACKS))
    parser.add_argument("--ks", type=int, nargs="+", default=list(KS))
    parser.add_argument(
        "--out", type=Path, default=Path("results/integration/rank_persistence.json")
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    loaded = _load_streams(args.streams_dir, _number(START), _number(END))
    streams = drop_broken_streams(loaded)
    print(f"流れ {len(streams)} 本(価格の欠陥で除外 {len(loaded) - len(streams)} 本)", flush=True)
    book = build_book(streams)
    alive = np.zeros(book.pnl.shape, dtype=bool)
    for j, s in enumerate(streams):
        alive[(book.days >= s.days.min()) & (book.days <= s.days.max()), j] = True
    year = np.array([(dt.date(1970, 1, 1) + dt.timedelta(int(d))).year for d in book.days])
    masks = {"全期間": np.ones(year.size, dtype=bool)}
    masks.update({k: (year >= a) & (year <= b) for k, (a, b) in SPLITS.items()})

    if args.top_only:
        found = _top_report(book, alive, masks, 30, (1, 10))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
        for name, cell in found["上位の翌日bp"].items():
            print(name, cell)
        for name, cell in found["出所ごとの隣の日の自己相関"].items():
            if name.startswith(("impA", "literature", "discovery", "newC", "flow_pm", "flow_grp")):
                print(name, cell)
        return
    cells = {}
    ks = tuple(args.ks)
    for lookback in args.lookbacks:
        min_active = LOOKBACKS[lookback]
        real = rank_persistence(
            book.pnl,
            book.active,
            alive,
            lookback=lookback,
            ks=ks,
            min_active=min_active,
            gap=args.gap,
        )
        null_means = {key: [] for key in real}
        for seed in range(1, args.nulls + 1):
            pnl, active = shift_within_span(
                book.pnl, book.active, alive, np.random.default_rng(seed)
            )
            moved = rank_persistence(
                pnl, active, alive, lookback=lookback, ks=ks, min_active=min_active, gap=args.gap
            )
            for key, cell in moved.items():
                null_means[key].append(
                    {
                        "z": _means(cell["z_excess"], masks),
                        "bp": _means(cell["bp_excess"], masks),
                    }
                )
            print(f"L={lookback} 帰無 {seed}/{args.nulls}", flush=True)
        for (name, k), cell in real.items():
            z = cell["z_excess"]
            valid = ~np.isnan(z)
            if valid.sum() < 30:
                continue
            real_z = _means(z, masks)
            nz = null_means[(name, k)]
            null_z = {s: _null_mean(nz, "z", s) for s in masks}
            gap = {
                s: None
                if real_z[s] is None or null_z[s] is None
                else round(real_z[s] - null_z[s], 5)
                for s in masks
            }
            past = float(np.nanmean(cell["past_mean"]))
            cells[f"L{lookback}|{name}|K{k}"] = {
                "日数": int(valid.sum()),
                "z超過": real_z,
                "帰無のz超過の平均": null_z,
                "帰無の全期間の最大": round(max(n["z"]["全期間"] for n in nz), 5),
                "差(実-帰無)": gap,
                "bp超過": _means(cell["bp_excess"], masks),
                "帰無のbp超過の全期間の平均": _null_mean(nz, "bp", "全期間"),
                "上位Kの翌日bp": round(float(np.nanmean(cell["bp_top"])), 4),
                "選んだ時の直前の平均bp": round(past, 4),
                "残る割合": round(float(np.nanmean(cell["bp_top"])) / past, 4) if past else None,
                "t_hac": round(float(hac_tstat(z[valid])["t"]), 3),
                "p_one_sided": float(hac_tstat(z[valid])["p_one_sided"]),
            }
    names = list(cells)
    adj = benjamini_hochberg(np.array([cells[n]["p_one_sided"] for n in names]))["adj_p"]
    for name, q in zip(names, adj, strict=True):
        cell = cells[name]
        cell["q_bh"] = round(float(q), 5)
        positive = sum((cell["差(実-帰無)"][s] or 0.0) > 0 for s in SPLITS)
        cell["時間の予告あり"] = bool(
            cell["z超過"]["全期間"] > cell["帰無の全期間の最大"]
            and cell["t_hac"] > 0
            and q < 0.05
            and positive >= 3
        )
    out = {
        "期間": [START.isoformat(), END.isoformat()],
        "流れの数": len(streams),
        "帰無の回数": args.nulls,
        "空ける日数": args.gap,
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, c in cells.items():
        print(
            name,
            c["z超過"]["全期間"],
            c["帰無のz超過の平均"]["全期間"],
            c["帰無の全期間の最大"],
            c["t_hac"],
            c["q_bh"],
            c["bp超過"]["全期間"],
            c["帰無のbp超過の全期間の平均"],
            c["残る割合"],
            c["時間の予告あり"],
        )


if __name__ == "__main__":
    main()
