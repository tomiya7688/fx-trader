# ruff: noqa: E501
"""新しい他の手法の測定部品（先行遅行と独立な流れを探すための、費用込み・前向きの測り方）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fx_trader.analysis.core import day_index, wilson


# {
#   "責務": {"hold_trades": "合図の時刻から、遅れdelay本あとの終値で入り、hold本あとの終値で出る取引を、重ならないように作る"},
#   "処理": ["合図の時刻を昇順に走査し、建玉中の合図は捨てる", "入りと出の終値の比から向きつきの収益(bp)を出す"],
#   "引数": {"close": "終値の配列(欠けは前の値で埋め済み)", "idx": "合図の位置", "direction": "合図の向き(+1買い/-1売り)", "hold": "保有の本数", "delay": "合図から入りまでの本数(既定1)"},
#   "戻り値": {"entry": "入りの位置の配列", "ret_bp": "費用を引く前の収益(bp)の配列"},
#   "補足": "未来を使わない。合図の位置までの情報だけで向きを決めること"
# }
def hold_trades(close, idx, direction, hold: int, delay: int = 1):
    close = np.asarray(close, dtype=float)
    idx = np.asarray(idx, dtype=np.int64)
    direction = np.asarray(direction, dtype=float)
    ent, ret = [], []
    free = -1
    for k in range(len(idx)):
        i = int(idx[k])
        if i < free:
            continue
        a, b = i + delay, i + delay + hold
        if b >= len(close):
            break
        p0, p1 = close[a], close[b]
        if not (p0 > 0 and p1 > 0):
            continue
        ent.append(a)
        ret.append(direction[k] * (p1 / p0 - 1.0) * 1e4)
        free = b
    return np.asarray(ent, dtype=np.int64), np.asarray(ret, dtype=float)


# {
#   "責務": {"daily_stream": "取引の収益(bp)から費用を引き、日本時間7時区切りの日ごとに合計して流れの表にする"},
#   "引数": {"ts_ms": "各取引の入りの時刻(ミリ秒)", "ret_bp": "費用前の収益(bp)", "cost_bp": "1往復の費用(bp)", "name": "流れの名前", "group": "仲間の名前"},
#   "戻り値": {"df": "day, stream, group, pnl_bp, trades の表(取引の無い日は含めない)"}
# }
def daily_stream(ts_ms, ret_bp, cost_bp: float, name: str, group: str) -> pd.DataFrame:
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    if ts_ms.size == 0:
        return pd.DataFrame(columns=["day", "stream", "group", "pnl_bp", "trades"])
    d = day_index(ts_ms)
    s = pd.DataFrame({"day": d, "p": np.asarray(ret_bp, dtype=float) - cost_bp})
    g = s.groupby("day")["p"].agg(["sum", "count"]).reset_index()
    return pd.DataFrame(
        {
            "day": g["day"],
            "stream": name,
            "group": group,
            "pnl_bp": g["sum"].round(6),
            "trades": g["count"],
        }
    )


# {
#   "責務": {"stream_metrics": "日の損益列から、平均・日シャープ・日勝率とWilson下限・直近90/180/365日の日シャープ・t値を出す"},
#   "引数": {"days": "日番号の配列", "pnl": "日の損益(bp)", "span": "日数の分母(省略時は稼働日数)"},
#   "戻り値": {"m": "指標の辞書。稼働日が5未満なら空"}
# }
def stream_metrics(days, pnl, span: int | None = None) -> dict:
    days = np.asarray(days)
    pnl = np.asarray(pnl, dtype=float)
    n = len(pnl)
    if n < 5:
        return {}
    sd = pnl.std(ddof=1)
    sh = pnl.mean() / sd if sd > 0 else 0.0
    wins = int((pnl > 0).sum())
    lo, _ = wilson(wins, n)
    out = {
        "n": n,
        "mean_bp": float(pnl.mean()),
        "sharpe": float(sh),
        "win": wins / n,
        "wilson_lo": float(lo),
        "t": float(sh * np.sqrt(n)),
    }
    last = days.max()
    for w in (90, 180, 365):
        m = days > last - w
        x = pnl[m]
        out[f"sh{w}"] = (
            float(x.mean() / x.std(ddof=1)) if len(x) >= 5 and x.std(ddof=1) > 0 else float("nan")
        )
    return out


# {
#   "責務": {"bh_fdr": "Benjamini-Hochbergの偽発見率補正をかけたq値を返す"},
#   "引数": {"p": "p値の配列"},
#   "戻り値": {"q": "補正後のq値(元の並び)"}
# }
def bh_fdr(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


# {
#   "責務": {"walkforward_sign": "グループ(時刻・曜日など)ごとの平均収益の符号を、直前の窓だけで決め、一定日数ごとに再学習して各観測へ割り当てる(未来を使わない)"},
#   "処理": ["再学習日ごとに、直前lookback日の観測でグループ別のt値を出す", "t値の絶対値がt_min以上なら符号、未満なら0(見送り)を、次の再学習までの観測に割り当てる"],
#   "引数": {"group": "グループ番号の配列", "ret": "各観測の収益", "day": "各観測の日番号", "lookback": "学習に使う日数", "t_min": "採用するt値の下限", "retrain": "再学習の間隔(日、既定91)"},
#   "戻り値": {"sign": "各観測に割り当てた符号(+1/-1/0)"},
#   "補足": "最初のlookback日は学習が足りず0"
# }
def walkforward_sign(group, ret, day, lookback: int, t_min: float, retrain: int = 91) -> np.ndarray:
    group = np.asarray(group)
    ret = np.asarray(ret, dtype=float)
    day = np.asarray(day)
    sign = np.zeros(len(ret))
    d0 = int(day.min()) + lookback
    for start in range(d0, int(day.max()) + 1, retrain):
        tr = (day >= start - lookback) & (day < start)
        te = (day >= start) & (day < start + retrain)
        if not te.any():
            continue
        df = pd.DataFrame({"g": group[tr], "r": ret[tr]})
        a = df.groupby("g")["r"].agg(["mean", "std", "count"])
        t = a["mean"] / (a["std"] / np.sqrt(a["count"])).replace(0, np.nan)
        s = np.where(t.abs() >= t_min, np.sign(a["mean"]), 0.0)
        m = dict(zip(a.index, s, strict=True))
        sign[te] = [m.get(g, 0.0) for g in group[te]]
    return sign


# {
#   "責務": {"compare_with": "新しい流れ(日の損益)と基準の流れの、相関・基準が負ける日の勝率・基準が勝つ日の勝率を、同じ日で測る"},
#   "引数": {"new": "日番号→損益のSeries", "base": "同じ形の基準の流れ"},
#   "戻り値": {"m": "共通日数・相関・基準が負ける日の新流れの勝率とその日数・基準が勝つ日の勝率・動きの小さい日(基準の絶対損益が下位1/3)の勝率"}
# }
def compare_with(new: pd.Series, base: pd.Series) -> dict:
    j = pd.concat([new.rename("n"), base.rename("b")], axis=1, join="inner").dropna()
    if len(j) < 20:
        return {}
    lose = j[j["b"] <= 0]
    win = j[j["b"] > 0]
    small = j[j["b"].abs() <= j["b"].abs().quantile(1 / 3)]
    return {
        "common": len(j),
        "corr": float(j["n"].corr(j["b"])),
        "win_when_base_loses": float((lose["n"] > 0).mean()) if len(lose) else float("nan"),
        "n_lose": len(lose),
        "win_when_base_wins": float((win["n"] > 0).mean()) if len(win) else float("nan"),
        "win_small_days": float((small["n"] > 0).mean()) if len(small) else float("nan"),
    }
