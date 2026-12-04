"""規則2・規則4の周辺216設定の過学習の補正(DSR・PBO・Reality Check・SPA)を測る(探索)。

- 日次の流れ: xlag_rule2_sweep.py と同じ設定の全部(全期間2026-02〜11、倍率1のbp)。
- DSR: 試した設定の数(216)と、設定間のシャープの分散で、最良の見かけを割り引く。
- PBO: 日次を16分割して、標本内の最良が標本外で中央値以下になる確率。
- Reality Check・SPA: 全設定が0以下(または規則2の基準以下)という帰無を、ブロックの再標本で検定する。
"""

import argparse
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.analysis import inference_overfit as io


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="使う銘柄(例: BTC ETH)。無ければ全部")
    ap.add_argument("--hold", type=int, default=60, help="規則4として見る保有秒")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sw = _load("sw", Path(__file__).with_name("xlag_rule2_sweep.py"))
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    fees = {s["name"]: s["fee_bp_side"] for s in cfg["symbols"]}
    cols = ("signal_s", "entry_s", "way", "look", "hold", "thr", "pnl_bp", "vol1h", "lead_move60")
    parts = []
    for f in sorted(args.trades.glob("*.npz")):
        if f.stem in fees and (not args.only or f.stem in args.only):
            z = np.load(f)
            parts.append(
                {k: z[k] for k in cols} | {"net": z["pnl_bp"] - 2 * fees[f.stem] - sw.SLIP_BP}
            )
    t = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    move, close = t["lead_move60"] * t["way"], t["entry_s"] + t["hold"]
    start = int(dt.datetime(2026, 2, 1, tzinfo=dt.UTC).timestamp())
    end = int(dt.datetime(2026, 12, 1, tzinfo=dt.UTC).timestamp())
    n_days = (end - start) // 86400
    series, names = [], []
    for look in (600, 3600):
        for thr in (8.0, 12.0, 16.0, 24.0, 32.0):
            for hold in (30, 60, 120, 180, 300):
                cell = (t["look"] == look) & (t["thr"] == thr) & (t["hold"] == hold)
                pre = cell & (t["signal_s"] < start)
                if pre.sum() < 300:
                    continue
                for qv, qm in sw.QUANTILES:
                    m = cell & (t["signal_s"] >= start) & (t["signal_s"] < end)
                    m &= (t["vol1h"] <= np.quantile(t["vol1h"][pre], qv)) & (
                        move >= np.quantile(move[pre], qm)
                    )
                    idx = np.nonzero(m)[0]
                    keep = idx[sw.take_first(t["signal_s"][idx], close[idx])]
                    daily, _ = sw.evaluate(t["net"][keep], close[keep], start // 86400, n_days)
                    series.append(daily)
                    names.append((look, thr, hold, round(qv, 2), round(qm, 2)))
    m = np.stack(series, 1)  # 日 x 設定
    k = m.shape[1]
    sr = m.mean(0) / np.where(m.std(0) > 0, m.std(0), np.inf)
    best = int(sr.argmax())
    cand = names.index((3600, 24.0, args.hold, 1.0, 0.5))
    base = names.index((3600, 24.0, args.hold, 0.33, 0.67))
    out = {
        "設定数": k,
        "日数": n_days,
        "最良": names[best],
        "最良の日シャープ": float(sr[best]),
        "規則4": names[cand],
        "規則4の日シャープ": float(sr[cand]),
    }
    var_sr = float(np.var(sr, ddof=1))
    for label, i in (("最良", best), ("規則4", cand)):
        x = m[:, i]
        sk, ku = io.moments(x)
        out[f"DSR_{label}"] = io.dsr(float(sr[i]), k, var_sr, n_days, sk, ku)
        out[f"PSR_{label}"] = io.psr(float(sr[i]), 0.0, n_days, sk, ku)
        out[f"歪度_{label}"], out[f"尖度_{label}"] = sk, ku
        out[f"DSR0.95を保つ試行数_{label}"] = io.dsr_breakeven_trials(
            float(sr[i]), var_sr, n_days, sk, ku
        )
    out["設定間のシャープの分散"] = var_sr
    out["PBO"] = io.cscv_pbo(m, 16)["pbo"]
    out["RealityCheck_p"] = io.whites_reality_check(m)["p"]
    diff = m - m[:, [base]]
    out["SPA_vs規則2"] = io.hansen_spa(np.delete(diff, base, axis=1))
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    for key, value in out.items():
        print(key, value)


if __name__ == "__main__":
    main()
