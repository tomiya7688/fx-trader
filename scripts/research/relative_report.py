# ruff: noqa: E501
# {
#   "責務": {"relative_report": "relative_run_pred.py の歩進の予測(基準B、基準+相対値BR)を、同じ行で比べる。正解率・自信別・較正・費用後の期待値・日の指標・前半後半・直近の窓・補正後の有意性。半減期は直前の四半期の成績だけで選ぶ版も出す"},
#   "補足": ["使い方: relative_report.py fx|cr 予測のフォルダ 出力のJSON [費用の倍率]", "試した数は、対象数×先読み3×モデル2×半減期4×自信の割合3 を既定にする"]
# }
import json
import sys
from pathlib import Path

import numpy as np
from relative_lib import GMO_CRYPTO, JPY_PAIRS, cost_of

from fx_trader.relative.evaluate import (
    merge_daily,
    prediction_report,
    select_sequential,
    stream_report,
)

HOURS = {"1h": 1.0, "4h": 4.0, "1d": 24.0}
COVS = (1.0, 0.2, 0.05)
CR_COST_BP = 4.0


# {
#   "責務": {"load_variants": "1対象・1先読みの、モデル×半減期の歩進の予測を読み、半減期を選んだ版(sel)も作る"},
#   "引数": {"d": "フォルダ", "tag": "対象名", "hn": "先読み", "y": "(N,)0/1(nan可)", "ts": "決定時刻"},
#   "戻り値": {"v": "名前→(N,)確率"}
# }
def load_variants(d: Path, tag, hn, y, ts):
    v = {}
    for m in ("B", "BR", "BRs", "BC", "BX"):
        if not (d / f"p_{tag}_{hn}_{m}_eq.npy").exists():
            continue
        ps = {
            hl: np.load(d / f"p_{tag}_{hn}_{m}_{hl}.npy").astype(float)
            for hl in ("eq", "hl365", "hl120")
        }
        for hl, p in ps.items():
            v[f"{m}_{hl}"] = p
        v[f"{m}_sel"], _ = select_sequential(ps, y, ts, "hl365")
    both = np.ones(len(y), dtype=bool)
    for k in v:
        both &= ~np.isnan(v[k])
    return {k: np.where(both, p, np.nan) for k, p in v.items()}


if __name__ == "__main__":
    kind, d, outp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    mult = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    tags = JPY_PAIRS if kind == "fx" else GMO_CRYPTO
    n_trials = len(tags) * 3 * 2 * 4 * 3
    res = {}
    for hn in ("1h", "4h", "1d"):
        per = {}
        for tag in tags:
            meta = np.load(d / f"meta_{tag}.npz")
            ts, fwd = meta["ts"], meta[f"fwd_{hn}"]
            y = np.where(np.isnan(fwd) | (fwd == 0), np.nan, (fwd > 0).astype(float))
            cost = (cost_of(tag) if kind == "fx" else CR_COST_BP) * mult
            for name, p in load_variants(d, tag, hn, y, ts).items():
                per.setdefault(name, {})[tag] = prediction_report(
                    p, fwd, ts, cost, HOURS[hn], COVS, n_trials
                )
        agg = {}
        for name, byt in per.items():
            a = {
                "acc": float(np.mean([r["acc"] for r in byt.values() if "acc" in r])),
                "n": int(sum(r["n"] for r in byt.values())),
            }
            cals = [r["cal"] for r in byt.values() if "cal" in r]
            a["brier_skill"] = float(np.mean([1 - c["brier"] / c["base_brier"] for c in cals]))
            a["ece"] = float(np.mean([c["ece"] for c in cals]))
            a["slope"] = float(np.mean([c["slope"] for c in cals]))
            a["cov"] = {}
            for cv in COVS:
                rs = [r["cov"][cv] for r in byt.values() if cv in r.get("cov", {})]
                if not rs:
                    continue
                nn = np.array([r["n"] for r in rs], dtype=float)
                days, daily, act = merge_daily([(r["days"], r["daily"], r["active"]) for r in rs])
                a["cov"][cv] = {
                    "n": int(nn.sum()),
                    "acc": float(np.average([r["acc"] for r in rs], weights=nn)),
                    "gross_bp": float(np.average([r["gross_bp"] for r in rs], weights=nn)),
                    "net_bp": float(np.average([r["net_bp"] for r in rs], weights=nn)),
                    "stream": stream_report(days, daily, act, n_trials),
                }
            agg[name] = a
        res[hn] = {
            "agg": agg,
            "per_target": {
                nm: {
                    t: {
                        "acc": r.get("acc"),
                        "net": {str(c): r["cov"][c]["net_bp"] for c in r.get("cov", {})},
                    }
                    for t, r in byt.items()
                }
                for nm, byt in per.items()
                if nm in ("B_sel", "BR_sel")
            },
        }
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    for hn, r in res.items():
        for name in [k for k in r["agg"] if k.endswith(("_hl365", "_sel"))]:
            a = r["agg"][name]
            c = a["cov"].get(0.2, {})
            s = c.get("stream", {})
            al = s.get("all") or {}
            print(
                f"{hn} {name:9s} acc {a['acc']:.4f} bss {a['brier_skill']:+.4f} ece {a['ece']:.4f} slope {a['slope']:.2f} | cov20 acc {c.get('acc', float('nan')):.4f} net {c.get('net_bp', float('nan')):+.2f}bp win {al.get('win_rate') or 0:.3f} sh {al.get('sharpe') or 0:+.3f}"
            )
