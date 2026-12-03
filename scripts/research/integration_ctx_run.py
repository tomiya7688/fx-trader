# {
#   "責務": {"integration_ctx_run": "条件つきの重み(ctx)を、事前に選ぶ単体の上位・逐次の上位・等配分・既存の統合と、同じ日で比べる"},
#   "補足": [
#     "流れは integration_scale_run.py と同じ(実際には取れない仮定を外す)。採点は --score-start 以降の全日",
#     "有効日=建てた日、全日=採点した全日(建てない日は損益0で、勝ちに数えない)",
#     "元手10万円、建玉は元手まで(重みの合計1以下)。1bpの損益=10円",
#     "発注はしません"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from integration_scale_run import _EXCLUDE, _MAKER, _load  # noqa: E402

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.context_weights import (
    ALL_FEATURES,
    AXIS_FEATURES,
    CtxPolicy,
    context_weights,
    eligible_mask,
    equal_weights,
    fixed_topk_weights,
    seq_topk_weights,
)
from fx_trader.integration.metrics import wilson
from fx_trader.integration.risk_scale import scale_book
from fx_trader.integration.streams import build_book

YEN_PER_BP = 10.0  # 元手10万円x建玉1倍


# {
#   "責務": {"stats": "日損益から、有効日・全日の勝率、日シャープ、円の合計・最悪日・最大の落ち込みを返す"},
#   "引数": {"pnl": "採点日の日損益(bp)", "active": "建てた日"},
#   "戻り値": ["指標の辞書"]
# }
def stats(pnl: np.ndarray, active: np.ndarray) -> dict:
    n = len(pnl)
    if n == 0:
        return {}
    x = np.where(active, pnl, 0.0)
    sd = x.std(ddof=1) if n > 1 else 0.0
    ya = x[active]
    wa = int((ya > 0).sum())
    wl = int((x > 0).sum())
    eq = np.cumsum(x) * YEN_PER_BP
    dd = float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max())
    return {
        "days": n, "active_days": int(active.sum()),
        "win_active": wa / max(len(ya), 1), "win_active_low": wilson(wa, len(ya))[0],
        "win_all": wl / n, "win_all_low": wilson(wl, n)[0],
        "sharpe_all": float(x.mean() / sd) if sd > 0 else 0.0,
        "sharpe_active": float(ya.mean() / ya.std(ddof=1)) if len(ya) > 2 and ya.std() > 0 else 0.0,
        "mean_bp": float(x.mean()), "total_jpy": float(x.sum() * YEN_PER_BP),
        "worst_jpy": float(x.min() * YEN_PER_BP), "maxdd_jpy": dd,
    }  # fmt: skip


# {
#   "責務": {"report": "全期間と直近90/180/365日の指標を返す"},
#   "引数": {"pnl": "採点日の日損益", "active": "建てた日"},
#   "戻り値": ["{窓: 指標}"]
# }
def report(pnl, active) -> dict:
    out = {"all": stats(pnl, active)}
    for w in (90, 180, 365):
        out[f"last{w}"] = stats(pnl[-w:], active[-w:])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams-dir", type=Path, default=Path("results/streams"))
    ap.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2023, 1, 1))
    ap.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2026, 12, 2))
    ap.add_argument("--score-start", type=dt.date.fromisoformat, default=dt.date(2024, 1, 1))
    ap.add_argument("--test-start", type=dt.date.fromisoformat, default=dt.date(2025, 1, 1))
    ap.add_argument(
        "--min-active", type=int, default=10, help="候補の条件: 直近60日の稼働日(全方式で共通)"
    )
    ap.add_argument("--no-maker", action="store_true")
    ap.add_argument(
        "--scale", action="store_true", help="流れの変動を過去の日でそろえる(目標50bp、上限2倍)"
    )
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/analysis/integration_ctx.json"))
    a = ap.parse_args()
    ep = dt.date(1970, 1, 1)
    first, last = (a.start - ep).days, (a.end - ep).days
    files = _load(a.streams_dir, first, last)
    streams = [
        s
        for tag, v in files.items()
        if tag not in _EXCLUDE and not (a.no_maker and tag in _MAKER)
        for s in v
    ]
    book = build_book(streams)
    if a.scale:
        book = scale_book(book, 50.0, lookback=60, min_active=10, cap=2.0)
    P, A = book.pnl, book.active
    split = int((a.score_start - ep).days - book.days[0])
    print(f"streams={len(streams)} days={len(book.days)} score_from_row={split}", flush=True)
    elig = eligible_mask(A, a.min_active)
    W: dict[str, np.ndarray] = {"equal": equal_weights(elig)}
    W["equal_pos"] = seq_topk_weights(
        P, A, elig, 10**6
    )  # 直前の成績が正の流れ全部の等配分(強い基準)
    for k in (1, 5, 20):
        W[f"fixed_top{k}"] = fixed_topk_weights(P, A, split, k, min_active=a.min_active)
        W[f"seq_top{k}"] = seq_topk_weights(P, A, elig, k)
    diag = {}
    # 事前に決めた格子: 特徴の組(5)x上位の本数(4)=20通り。選びは採点の最初の1年(選び窓)だけで行い、残りで確かめる
    fsets = {
        "zL": ("zL",),
        "axes": AXIS_FEATURES,
        "axes+ctx": AXIS_FEATURES + ("vol_ratio", "streak", "lastz", "corr", "mkt_vol"),
        "zL+ctx": ("zL", "vol_ratio", "streak", "lastz", "corr", "mkt_vol"),
        "all": ALL_FEATURES,
    }
    # 続きの直し: (1)予測の較正+建玉の割引、(2)稼働確率を掛ける、(3)両方。選び窓で選ぶ(格子は特徴5組x本数4x直し4=80通り)
    fixes = {"": {}, "+cal": {"calib": True, "gate": True, "gate_ref": 0.05},
             "+act": {"act_prob": True}, "+cal+act": {"calib": True, "gate": True, "gate_ref": 0.05, "act_prob": True}}  # fmt: skip
    grid = [(f + fx, m) for f in fsets for fx in fixes for m in (3, 5, 10, 20)]
    for f, m in grid:
        base_f, fx = f, ""
        for cand in fixes:
            if cand and f.endswith(cand):
                base_f, fx = f[: -len(cand)], cand
        name = f"ctx[{f}|{m}]"
        pol = CtxPolicy(
            **fixes[fx],
            features=fsets[base_f],
            top_m=m,
            cap=0.34 if m == 3 else 0.2,
            min_active=a.min_active,
        )
        W[name], _, diag[name] = context_weights(P, A, pol)
    print("grid done", flush=True)
    pnl_d, act_d = {}, {}
    for name, w in W.items():
        pnl_d[name] = (w * P).sum(axis=1)
        act_d[name] = ((w > 0) & A).any(axis=1)  # 重みを持つ流れのどれかが実際に取引した日
    if not a.skip_existing:
        base = Policy(warmup_days=20, min_active=10, lookback_days=60, halflife_days=20.0)
        for m in ("ewma", "ebtopk"):
            r = run_combiner(book, Policy(**{**base.__dict__, "method": m}))
            pnl_d[f"old_{m}"], act_d[f"old_{m}"] = r.pnl, r.active
            print("done old", m, flush=True)
    cut = int(
        (a.test_start - ep).days - book.days[0]
    )  # 選び窓は[split, cut)、確かめ窓は[cut, 終わり)
    wins = {"select": slice(split, cut), "test": slice(cut, None), "all": slice(split, None)}
    res = {"min_active": a.min_active, "scaled": a.scale, "no_maker": a.no_maker, "streams": len(streams),
           "score_start": a.score_start.isoformat(), "test_start": a.test_start.isoformat(),
           "trials": len(grid), "methods": {}}  # fmt: skip
    for name in pnl_d:
        res["methods"][name] = {
            w: report(pnl_d[name][sl], act_d[name][sl]) for w, sl in wins.items()
        }
    # 選び窓の順位の集約(日シャープ・全日の勝率・円)で、格子から1つ選ぶ(確かめ窓は見ない)
    names = [f"ctx[{f}|{m}]" for f, m in grid]
    keys = ("sharpe_all", "win_all", "total_jpy")
    rank = np.zeros(len(names))
    for k in keys:
        v = np.array([res["methods"][n]["select"]["all"][k] for n in names])
        rank += (-v).argsort().argsort()
    chosen = names[int(rank.argmin())]
    res["chosen"] = chosen
    # 基準の最上位(単体の上位・逐次の上位)も、同じ規則で選び窓から選ぶ
    for fam, cands in (("fixed", ["fixed_top1", "fixed_top5", "fixed_top20"]),
                       ("seq", ["seq_top1", "seq_top5", "seq_top20"])):  # fmt: skip
        r2 = np.zeros(len(cands))
        for k in keys:
            v = np.array([res["methods"][n]["select"]["all"][k] for n in cands])
            r2 += (-v).argsort().argsort()
        res[f"chosen_{fam}"] = cands[int(r2.argmin())]
    for ref in ("equal", "equal_pos", res["chosen_fixed"], res["chosen_seq"]):
        for wname, sl in wins.items():
            d = pnl_d[chosen][sl] - pnl_d[ref][sl]
            res[f"{chosen}_minus_{ref}_{wname}"] = {
                "mean_bp": float(d.mean()),
                "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))),
            }
    cal = {}
    for name in (chosen,):
        p, y = diag[name]["pred"], diag[name]["real"]
        edges = np.quantile(p, np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
        cal[name] = [
            {"decile": i + 1, "pred": float(p[idx == i].mean()), "real": float(y[idx == i].mean())}
            for i in range(10)
            if (idx == i).any()
        ]
        cal[name + "_corr"] = float(np.corrcoef(p, y)[0, 1])
    res["calibration"] = cal
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    show = ["equal", "equal_pos", "fixed_top1", "fixed_top5", "fixed_top20", "seq_top1", "seq_top5", "seq_top20",
            res["chosen"], "old_ewma", "old_ebtopk"]  # fmt: skip
    for wname in ("select", "test", "all"):
        print("==", wname)
        for name in show:
            if name not in res["methods"]:
                continue
            s = res["methods"][name][wname]["all"]
            print(
                f"{name:22s} 有効{s['win_active']:.3f} 全日{s['win_all']:.3f} sh{s['sharpe_all']:+.2f} "
                f"円{s['total_jpy']:+8.0f} 最悪{s['worst_jpy']:+6.0f} DD{s['maxdd_jpy']:.0f} 建{s['active_days']}/{s['days']}"
            )
    print("chosen", res["chosen"], res["chosen_fixed"], res["chosen_seq"])


if __name__ == "__main__":
    main()
