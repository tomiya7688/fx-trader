# 板貼り(マーケットメイク)の測定の共通部品: GMO現物の約定とBinanceの秒足を読み、期間を切って mm_sim を回し、複数の指標で評価する
# 前提: scripts/collect/mm_ticks.py で data/mm/ にnpzを取ってある。仕様は docs/features/market-making.md
import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.metrics import daily_metrics, extended_metrics, wilson
from fx_trader.strategies.mm_sim import MMParams, bn_toxicity, daily_result, markouts, run_mm

ROOT = Path(os.environ.get("MM_ROOT", "data/mm"))

# GMOコイン取引所(現物)の銘柄の仕様。公式 GET /public/v1/symbols(2026-12-01に取得)の値
SYMS = {
    "BTC": dict(tick=1.0, step=1e-5, minq=1e-5, maker=-0.0001, taker=0.0005),
    "ETH": dict(tick=1.0, step=1e-4, minq=1e-3, maker=-0.0001, taker=0.0005),
    "XRP": dict(tick=0.001, step=1.0, minq=1.0, maker=-0.0001, taker=0.0005),
    "DOGE": dict(tick=0.001, step=1.0, minq=10.0, maker=-0.0003, taker=0.0009),
    "SOL": dict(tick=1.0, step=0.01, minq=0.01, maker=-0.0003, taker=0.0009),
}
_CACHE: dict = {}


# {
#   "責務": {"_days": "開始日から終了日まで(含む)の日付の一覧"},
#   "引数": {"d0": "開始日(文字列)", "d1": "終了日(文字列)"},
#   "戻り値": "date の一覧"
# }
def _days(d0, d1):
    a, b = dt.date.fromisoformat(d0), dt.date.fromisoformat(d1)
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


# {
#   "責務": {"load_gmo": "GMO現物の約定を期間分つなげて読む(同じ銘柄・期間は1回だけ読む)"},
#   "引数": {"sym": "銘柄", "d0/d1": "ファイルの日付の範囲"},
#   "戻り値": "dict(ts_ms, px, sz, sd)。時刻順"
# }
def load_gmo(sym, d0="2025-01-01", d1="2025-11-30"):
    key = ("gmo", sym, d0, d1)
    if key in _CACHE:
        return _CACHE[key]
    parts = []
    for d in _days(d0, d1):
        f = ROOT / "gmo" / sym / f"{d}.npz"
        if f.exists():
            z = np.load(f)
            parts.append((z["t_ms"], z["price"], z["size"], z["side"]))
    out = {
        k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(["ts_ms", "px", "sz", "sd"])
    }
    _CACHE[key] = out
    return out


# {
#   "責務": {"load_bn": "Binanceの秒の終値を期間分つなげる(欠けた秒は直前の値)と、毒性の得点zを作る"},
#   "引数": {"sym": "銘柄", "d0/d1": "日付の範囲(UTC日)"},
#   "戻り値": "(最初の秒のUTC秒, 終値の配列, 毒性z)"
# }
def load_bn(sym, d0="2024-12-31", d1="2025-12-01"):
    key = ("bn", sym, d0, d1)
    if key in _CACHE:
        return _CACHE[key]
    a = dt.date.fromisoformat(d0)
    t_origin = int(dt.datetime(a.year, a.month, a.day, tzinfo=dt.timezone.utc).timestamp())
    n = len(_days(d0, d1)) * 86400
    out = np.full(n, np.nan, dtype=np.float32)
    for d in _days(d0, d1):
        f = ROOT / "bn" / f"{sym}USDT" / f"{d}.npz"
        if f.exists():
            z = np.load(f)
            i = int(z["t0"]) - t_origin
            c = z["close"]
            lo = max(i, 0)
            out[lo : i + len(c)] = c[lo - i :][: n - lo]
    close = pd.Series(out).ffill().bfill().values
    res = (t_origin, close, bn_toxicity(close))
    _CACHE[key] = res
    return res


# {
#   "責務": {"period_slice": "取引日(日本時間7:00境)の範囲に対応する約定の行の範囲を返す"},
#   "引数": {"ts_ms": "行ごとの時刻(ms)", "d0/d1": "取引日の開始・終了(含む。日付の文字列)"},
#   "戻り値": "(開始行, 終了行)"
# }
def period_slice(ts_ms, d0, d1):
    def edge(d):  # 取引日dの開始 = 前日のUTC22:00
        x = dt.date.fromisoformat(d) - dt.timedelta(days=1)
        return int(
            dt.datetime(x.year, x.month, x.day, 22, tzinfo=dt.timezone.utc).timestamp() * 1000
        )

    lo = int(np.searchsorted(ts_ms, edge(d0)))
    hi = int(np.searchsorted(ts_ms, edge(d1) + 86_400_000))
    return lo, hi


# {
#   "責務": {"lot_per_row": "行ごとの1個の数量。取引日ごとの価格の中央値で lot_jpy を割り、刻みに丸める(最低は最小数量)"},
#   "引数": {"ts_ms": "時刻", "px": "価格", "lot_jpy": "1個の金額(円)", "step": "数量の刻み", "minq": "最小数量"},
#   "戻り値": "行ごとの数量"
# }
def lot_per_row(ts_ms, px, lot_jpy, step, minq):
    day = (ts_ms + 2 * 3_600_000) // 86_400_000
    ud, inv = np.unique(day, return_inverse=True)
    med = np.array([np.median(px[inv == i]) for i in range(len(ud))])
    q = np.maximum(np.round(lot_jpy / med / step) * step, minq)
    return q[inv]


# {
#   "責務": {"evaluate": "1つの銘柄・期間・設定で板貼りを再現し、日の損益・約定・逆選択の指標を返す"},
#   "引数": {"sym": "銘柄", "d0/d1": "取引日の範囲", "params": "MMParams(手数料は銘柄の値で上書きしない。呼ぶ側が決める)", "lot_jpy": "1個の金額(円)", "use_bn": "毒性にBinanceを使うか"},
#   "戻り値": "dict(daily: 日ごとのDataFrame, markout: {秒: 平均bp}, counts, fills_per_day)"
# }
def evaluate(sym, d0, d1, params: MMParams, lot_jpy=30000.0, use_bn=True):
    g = load_gmo(sym)
    lo, hi = period_slice(g["ts_ms"], d0, d1)
    ts, px, sz, sd = (g[k][lo:hi] for k in ("ts_ms", "px", "sz", "sd"))
    spec = SYMS[sym]
    lot = lot_per_row(ts, px, lot_jpy, spec["step"], spec["minq"])
    if use_bn:
        t0, _, z = load_bn(sym)
    else:
        t0, z = 0, None
    t = ts / 1000.0
    res = run_mm(t, px, sz, sd, lot, z, t0, spec["tick"], params)
    cap = params.inv_max * lot_jpy
    d = daily_result(res, ts, cap)
    mo = markouts(res, t, (1, 10, 60))
    daily = pd.DataFrame(
        {
            "day": d["days"],
            "pnl_bp": d["pnl_bp"],
            "pnl_jpy": d["pnl_jpy"],
            "fills": d["fills"],
            "inv_end": d["inv_end"],
        }
    )
    daily["active"] = daily["fills"] > 0
    return {
        "daily": daily,
        "markout": {h: (float(v.mean()) if len(v) else float("nan")) for h, v in mo.items()},
        "counts": res.counts,
        "inv_abs_mean": float(np.mean(np.abs(res.inv)) / max(lot[0], 1e-12)),
        "n_fills": int(len(res.fills)),
    }


# {
#   "責務": {"summarize": "日の損益の表から、複数の指標(日勝率とWilson下限・日シャープ・最悪の日・最大DD・平均・約定数・前半後半・直近)を1行にする"},
#   "引数": {"daily": "evaluateのdaily", "recent": "直近の窓の日数の一覧"},
#   "戻り値": "dict"
# }
def summarize(daily: pd.DataFrame, recent=(30, 90)) -> dict:
    act = daily["active"].values
    m = daily_metrics(daily["pnl_bp"].values, act)
    x = daily["pnl_bp"].values[act]
    out = {
        "days": m["days"], "win": m["win_rate"], "win_low": m["win_low"], "mean_bp": m["mean_bp"], "sharpe": m["sharpe"],
        "worst_bp": m["worst_bp"], "max_dd_bp": m["max_dd_bp"], "pf": m["profit_factor"],
        "fills_day": float(daily["fills"][act].mean()) if act.any() else 0.0,
        "active_rate": float(act.mean()),
    }  # fmt: skip
    h = len(x) // 2
    for nm, seg in (("first", x[:h]), ("second", x[h:])):
        out[f"win_{nm}"] = float((seg > 0).mean()) if len(seg) else None
        out[f"mean_{nm}"] = float(seg.mean()) if len(seg) else None
    for w in recent:
        seg = x[-w:]
        out[f"win_last{w}"] = float((seg > 0).mean()) if len(seg) else None
        out[f"mean_last{w}"] = float(seg.mean()) if len(seg) else None
    e = extended_metrics(x)
    out["sortino"] = e.get("sortino")
    out["cvar5"] = e.get("cvar5_bp")
    return out


# {
#   "責務": {"rank_score": "複数の指標の順位を足して、設定の良さを1つの順位にする(1つの指標で選ばない)"},
#   "引数": {"rows": "summarizeの一覧(DataFrame)"},
#   "戻り値": "順位の合計(小さいほど良い)"
# }
def rank_score(rows: pd.DataFrame) -> pd.Series:
    cols = ["win_low", "sharpe", "worst_bp", "mean_bp", "win_last90"]
    r = sum(rows[c].fillna(-1e9).rank(ascending=False) for c in cols)
    return r
