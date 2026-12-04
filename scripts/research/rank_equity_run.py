# {
#   "責務": {"main": "直近の順位の上位へ資金を寄せた場合の、元手に対する成績を倍率ごとに測る"},
#   "補足": [
#     "条件は結果を見る前に固定: 直近30日の平均、上位1・10・100本と候補全体、倍率0.1・0.25・0.5・1.0、破産は1年で元手の半分",
#     "損益は各流れの費用を引いた後の値で、費用の正本を通していないので上限として読みます",
#     "2026-08-29以降は読みません。発注はしません"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.integration.admissibility import POOLS, refusal
from fx_trader.integration.allocation_growth import growth_at
from fx_trader.integration.persistence import drop_broken_streams, rank_persistence
from fx_trader.integration.streams import build_book

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p7_selection_run import _load_streams  # noqa: E402
from rank_persist_run import END, LOOKBACKS, SPLITS, START, _number  # noqa: E402

LOOKBACK = 30
KS = (1, 10, 100)
LEVERS = (0.1, 0.25, 0.5, 1.0)


# {
#   "責務": {"main": "上位と候補全体の日の列を作り、区分と倍率ごとの成績をJSONに書く"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["results/integration/rank_equity.json を書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="順位で資金を寄せた場合の成績を測ります")
    parser.add_argument("--streams-dir", type=Path, default=Path("results/streams"))
    parser.add_argument("--out", type=Path, default=Path("results/integration/rank_equity.json"))
    parser.add_argument(
        "--drop", nargs="*", default=[], help="追加で外す流れの名前の一部(補足の版)"
    )
    parser.add_argument("--pool", choices=POOLS, default="clean", help="流れの版(流れの台帳)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    loaded = _load_streams(args.streams_dir, _number(START), _number(END))
    streams = drop_broken_streams([s for s in loaded if refusal(s.name, args.pool) is None])
    if args.drop:
        streams = drop_broken_streams(streams, tuple(args.drop))
    print(f"流れ {len(streams)} 本(除外 {len(loaded) - len(streams)} 本)", flush=True)
    book = build_book(streams)
    alive = np.zeros(book.pnl.shape, dtype=bool)
    for j, s in enumerate(streams):
        alive[(book.days >= s.days.min()) & (book.days <= s.days.max()), j] = True
    cells = rank_persistence(
        book.pnl,
        book.active,
        alive,
        lookback=LOOKBACK,
        ks=KS,
        min_active=LOOKBACKS[LOOKBACK],
    )
    series = {f"上位{k}本": cells[("mean", k)]["bp_top"] for k in KS}
    one = cells[("mean", 1)]
    series["候補全体の等配分"] = one["bp_top"] - one["bp_excess"]
    year = np.array([(dt.date(1970, 1, 1) + dt.timedelta(int(d))).year for d in book.days])
    scored = np.arange(year.size) >= LOOKBACK
    masks = {"全期間": scored}
    masks.update({n: scored & (year >= a) & (year <= b) for n, (a, b) in SPLITS.items()})
    found = {}
    for name, x in series.items():
        for split, mask in masks.items():
            part = x[mask]
            flat = np.nan_to_num(part, nan=0.0)
            var = float(flat.var(ddof=1)) / 1e8
            found[f"{name}|{split}"] = {
                "持った日数": int((~np.isnan(part)).sum()),
                "平均bp": round(float(flat.mean()), 3),
                "標準偏差bp": round(float(flat.std(ddof=1)), 1),
                "全期間を知った場合の対数成長が最大の倍率の近似": round(
                    float(flat.mean()) / 1e4 / var, 3
                )
                if var > 0
                else None,
                "倍率": {str(lev): growth_at(part, lev) for lev in LEVERS},
            }
            row = found[f"{name}|{split}"]
            print(
                name,
                split,
                row["平均bp"],
                row["標準偏差bp"],
                row["全期間を知った場合の対数成長が最大の倍率の近似"],
                " ".join(
                    f"x{lev}:{c['final_multiple']:.3f}/年{c['cagr']:+.3f}/SR{c['sharpe']:.2f}"
                    f"/DD{c['max_dd']:.2f}/破{c['ruin_p']:.3f}"
                    for lev, c in row["倍率"].items()
                ),
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "期間": [START.isoformat(), END.isoformat()],
                "流れの数": len(streams),
                "cells": found,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
