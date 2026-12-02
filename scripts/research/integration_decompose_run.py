"""統合(ep)が歩進の単体上位に負ける原因の分解(docs/features/integration-selection.md)。

同じ日・同じ費用後の実現で、epと単体上位の日ごとの円の損益を並べ、(a)大きさ(変動)の差、(b)選ぶ力の差、
(c)集中度、(d)切り替わりを分けて出す。結果を見て基準を変えない。
使い方: python scripts/research/integration_decompose_run.py --stream ll25_lev_sp0.csv.gz
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.expected_profit import CostModel, attach_costs
from fx_trader.integration.expected_profit_eval import (
    DEFAULT_YEN,
    evaluate_weights,
    forecast_all,
    walk_forward_top_single,
)
from fx_trader.integration.streams import build_book, load_streams

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"stats": "日ごとの円の損益の系列から、比べる指標を出す"},
#   "引数": {"y": "日ごとの円の損益", "mask": "評価した日"},
#   "戻り値": "指標の辞書"
# }
def stats(y: np.ndarray, mask: np.ndarray) -> dict:
    v = y[mask]
    cum = np.cumsum(v)
    return {
        "total_yen": float(v.sum()),
        "mean": float(v.mean()),
        "sd": float(v.std()),
        "sharpe": float(v.mean() / v.std()) if v.std() > 0 else 0.0,
        "win_rate": float((v > 0).mean()),
        "nonzero_days": int((v != 0).sum()),
        "max_dd_yen": float((cum - np.maximum.accumulate(cum)).min()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default="ll25_lev_sp0.csv.gz")
    ap.add_argument("--out", type=Path, default=ROOT / "results/expected_profit/decompose.json")
    a = ap.parse_args()
    policy = Policy(method="ep")
    gross = build_book(load_streams(ROOT / "results/streams" / a.stream))
    net = attach_costs(gross, CostModel())
    cfg = DEFAULT_YEN
    n_total = cfg["frac"] * cfg["lev"] * cfg["budget"]
    warm = np.arange(len(net.days)) >= policy.warmup_days
    mask = net.active.any(1) & warm
    ep_w = run_combiner(net, replace(policy, method="ep", ep_notional_jpy=n_total)).weights
    f = forecast_all(net, policy.halflife_days, policy.shrink_k, policy.min_active)
    top_w = walk_forward_top_single(f, policy.warmup_days)
    ep = evaluate_weights(net, ep_w, mask, cfg)["yen"]
    top = evaluate_weights(net, top_w, mask, cfg)["yen"]
    out: dict = {"stream": a.stream, "days": int(mask.sum())}
    out["ep"], out["top"] = stats(ep, mask), stats(top, mask)
    # (a) 大きさ: epを単体上位と同じ日の変動にそろえる(重みを定数倍。最小注文の影響は無視)
    k = out["top"]["sd"] / out["ep"]["sd"] if out["ep"]["sd"] > 0 else 0.0
    out["ep_scaled_to_top_sd"] = {"scale": float(k), **stats(ep * k, mask)}
    out["corr"] = float(np.corrcoef(ep[mask], top[mask])[0, 1])
    # (c) 集中度: 実効の本数 1/Σw^2(重みを正規化して)
    for name, w in (("ep", ep_w), ("top", top_w)):
        s = w.sum(1)
        ok = s > 0
        eff = 1.0 / ((w[ok] / s[ok, None]) ** 2).sum(1)
        out[f"effective_streams_{name}"] = float(eff.mean())
    # (d) 単体上位の選び先の切り替え
    pick = np.where(top_w.sum(1) > 0, top_w.argmax(1), -1)
    valid = pick[pick >= 0]
    out["top_switches"] = int((np.diff(valid) != 0).sum())
    out["top_distinct_streams"] = int(np.unique(valid).size)
    # 選ぶ力: 日ごとに、選んだ流れの当日の実現(費用後bp)の順位(全流れの中での百分位)
    real = net.pnl
    pct = []
    for t in np.where(pick >= 0)[0]:
        if net.active[t].sum() >= 5:
            r = real[t][net.active[t]]
            pct.append(float((r < real[t, pick[t]]).mean()))
    out["top_pick_percentile_mean"] = float(np.mean(pct)) if pct else None
    # 日ごとの全流れの平均(何も選ばない基準)との比較
    allmean = np.array(
        [
            real[t][net.active[t]].mean() if net.active[t].any() else 0.0
            for t in range(len(net.days))
        ]
    )
    out["all_streams_mean_bp_per_day"] = float(allmean[mask].mean())
    out["top_pick_bp_per_day"] = float(
        np.mean([real[t, pick[t]] for t in np.where((pick >= 0) & mask)[0]])
    )
    # 上限をゆるめた版(結果を見る前に3通りだけ固定。試した数は3)
    out["variants"] = {}
    for label, over in (
        ("上限なし(max_weight=1,group_cap=1)", {"max_weight": 1.0, "group_cap": 1.0}),
        ("上限なし+集中2", {"max_weight": 1.0, "group_cap": 1.0, "ep_power": 2.0}),
        ("上限なし+集中4", {"max_weight": 1.0, "group_cap": 1.0, "ep_power": 4.0}),
    ):
        w = run_combiner(net, replace(policy, method="ep", ep_notional_jpy=n_total, **over)).weights
        y = evaluate_weights(net, w, mask, cfg)["yen"]
        s = w.sum(1)
        eff = 1.0 / ((w[s > 0] / s[s > 0, None]) ** 2).sum(1)
        out["variants"][label] = {
            **stats(y, mask),
            "mean_total_weight": float(s[mask].mean()),
            "effective_streams": float(eff.mean()),
        }
    # epが見送った日の、単体上位の成績(見送りの良し悪し)
    skipped = mask & (ep_w.sum(1) == 0)
    out["ep_skipped_days"] = {
        "count": int(skipped.sum()),
        "top_total_yen": float(top[skipped].sum()),
        "top_win_rate": float((top[skipped] > 0).mean()) if skipped.any() else None,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
