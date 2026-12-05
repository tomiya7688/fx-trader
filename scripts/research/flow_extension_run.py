"""打ち切られた流れの延ばした版を元の期間と照合し、再現した流れを後の期間で測ります。

合否は docs/verification/20261205-flow-extension.md に、値を見る前に固定しています。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.integration import regime_alloc as ra
from fx_trader.integration.admissibility import refusal, size_factor
from fx_trader.integration.regime_attrib import bundle_pnl
from fx_trader.integration.stream_extension import reproduced

GROUPS = ("tech", "season", "rel", "grp", "pred", "gap", "macro")
CHECK_UPTO = 20416  # 2025-11-24
OOS_FROM = 20424  # 2025-12-02
CUT = 20693  # 2026-08-28
YEN_PER_BP = 10.0  # 固定の建玉10万円
PASS_T = 2.0


# {
#   "責務": {"money": "日の損益(bp)の列から、固定の建玉10万円の円、HACの検定統計量、最大の下げを返す"},
#   "引数": {"bp": "日の損益"},
#   "戻り値": {"row": "要約の辞書"}
# }
def money(bp) -> dict:
    if len(bp) == 0:
        return {"days": 0, "yen": 0, "hac_t": 0.0, "max_drawdown_yen": 0, "worst_day_yen": 0}
    total = np.cumsum(bp) * YEN_PER_BP
    return {
        "days": int(len(bp)),
        "yen": round(float(total[-1])),
        "hac_t": round(float(hac_tstat(bp)["t"]), 2),
        "max_drawdown_yen": round(
            float((np.maximum.accumulate(np.r_[0, total]) - np.r_[0, total]).max())
        ),
        "worst_day_yen": round(float(bp.min() * YEN_PER_BP)),
    }


# {
#   "責務": {"main": "群ごとに照合し、再現した流れをFuと等配分で配って、元の期間と後の期間の円を保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONを書きます", "標準出力へ要約を書きます"],
#   "エラー": {"SystemExit": "延ばした版が1つもない場合"}
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="流れの延長の照合と後の期間の測定")
    ap.add_argument("--old", type=Path, default=Path("results/streams"))
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/analysis/flow_extension.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    groups, series = {}, {}
    for g in GROUPS:
        file = f"flow_{g}.csv.gz"
        if not (args.new / file).exists():
            groups[g] = {"error": "延ばした版がありません"}
            continue
        old, new = pd.read_csv(args.old / file), pd.read_csv(args.new / file)
        same = reproduced(old, new, CHECK_UPTO)
        allowed = [s for s in same if refusal(f"flow_{g}|{s}", "strict") is None]
        used = [s for s in allowed if same[s]]
        groups[g] = {"streams": len(same), "strict": len(allowed), "reproduced": len(used)}
        for s, t in new[new.stream.isin(used) & (new.day <= CUT)].groupby("stream"):
            name = f"flow_{g}|{s}"
            series[name] = t.set_index("day").pnl_bp * size_factor(name)
        print(g, groups[g], flush=True)
    if not series:
        raise SystemExit("再現した流れがありません")
    table = pd.DataFrame(series).sort_index()
    m = table.to_numpy()
    days = table.index.to_numpy()
    w, denom = ra.weights("Fu", m, np.zeros(len(m), dtype=int))
    bundles = table.columns.str.split("|").str[0].to_numpy()
    names, part = bundle_pnl(m, w, denom, bundles)
    count = np.isfinite(m).sum(axis=1)
    equal = np.nansum(m, axis=1) / np.maximum(count, 1)
    before, after = days <= CHECK_UPTO, days >= OOS_FROM
    report = {"groups": groups, "streams_used": int(table.shape[1])}
    for label, sel in (("before", before), ("after", after)):
        report[label] = {
            "fu": money(part[sel].sum(axis=1)),
            "equal": money(equal[sel]),
            "fu_yen_by_group": {
                str(n): round(float(part[sel, j].sum() * YEN_PER_BP)) for j, n in enumerate(names)
            },
        }
    past, future = table[before].mean(), table[after].mean()
    both = past.notna() & future.notna()
    report["persistence"] = {
        "past_positive": int((both & (past > 0)).sum()),
        "past_positive_then_positive": float((future[both & (past > 0)] > 0).mean()),
        "past_negative": int((both & (past <= 0)).sum()),
        "past_negative_then_positive": float((future[both & (past <= 0)] > 0).mean()),
    }
    fu = report["after"]["fu"]
    report["passed"] = bool(fu["yen"] > 0 and fu["hac_t"] >= PASS_T)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
