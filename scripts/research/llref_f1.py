# 先行遅行の追試1: 凍結した仕様(docs/features/leadlag-refinement.md 8.1)を、期間ごとに測る。遅れ・不利な約定・銘柄・崩れる条件の感度つき
# 使い方: python llref_f1.py 名前=フォルダ [名前=フォルダ ...]
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from llref_lib import load_signals, simulate, metrics, show, day_index

SOL_FEE = 6.0  # SOLは片道3bpの往復(仮定)


# {
#   "責務": {"frozen": "凍結した仕様で取引を再現し、大きさ・手数料を付けて返す"},
#   "引数": {"data": "load_signalsの出力", "lag": "入りの遅れ(秒)", "frozen": "Falseなら基準(保有30・等倍・全合図)", "extra": "全取引に引く不利な約定(bp)", "sol_fee": "SOLの往復手数料(bp)"},
#   "戻り値": "取引のDataFrame(pnl=費用後、size=大きさ)"
# }
def run(data, lag=1, frozen=True, extra=0.0, sol_fee=SOL_FEE):
    df, bn, gb, gs = data
    if frozen:
        catch = df["dir"].values * (df.pw_bp.values - df.g_move.values)
        t = simulate(df, bn, gb, gs, lag=lag, hold=30, mask=(catch >= 2), target=4, revert=2)
        t["size"] = np.clip(df.z.values[t.i] / 4.0, 0, 3)
    else:
        t = simulate(df, bn, gb, gs, lag=lag, hold=30)
        t["size"] = 1.0
    t["pnl"] = t.pnl - np.where(t.sym == "SOL", sol_fee, 0.0) - extra
    t["z"] = df.z.values[t.i]
    for c in ("sd_bp", "g_px"):
        t[c] = df[c].values[t.i]
    return t


def m(t, label):
    r = metrics(t, size=t["size"].values, label=label)
    if r["n"]:
        r["trades_day"] = r["n"] / r["days"]
        r["mean_day"] = r["mean_day"]
    return r


def show2(rows):
    d = pd.DataFrame(rows)
    cols = [
        "label",
        "n",
        "trades_day",
        "per_trade",
        "per_trade_w",
        "trade_win",
        "days",
        "day_win",
        "day_win_lo",
        "day_sharpe",
        "worst_day",
    ]
    for c in cols:
        if c not in d:
            d[c] = np.nan
    pd.set_option("display.width", 260, "display.max_columns", 30)
    print(d[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    periods = dict(a.split("=", 1) for a in sys.argv[1:])
    D = {k: load_signals(v) for k, v in periods.items()}
    rows = []
    for k, d in D.items():
        rows.append(m(run(d, frozen=False), f"{k} 基準(全銘柄、手数料0、SOL片道3bp込み)"))
        rows.append(m(run(d), f"{k} 凍結(全銘柄、SOL片道3bp)"))
        t = run(d)
        rows.append(m(t[t.sym != "SOL"], f"{k} 凍結 BTC・ETHのみ"))
        for s in ("BTC", "ETH", "SOL"):
            rows.append(m(t[t.sym == s], f"{k}   {s}"))
    print("== 期間ごと")
    show2(rows)
    rows = []
    for k, d in D.items():
        for lag in (1, 2, 3):
            t = run(d, lag=lag)
            rows.append(
                m(t[t.sym != "SOL"], f"{k} 凍結BTC・ETH 遅れ{lag}秒(追加の遅延{lag - 1}秒)")
            )
        for lab, ex in (("入りに1bpの不利", 1.0), ("入りと出に各1bpの不利", 2.0)):
            t = run(d, extra=ex)
            rows.append(m(t[t.sym != "SOL"], f"{k} 凍結BTC・ETH {lab}"))
    print("\n== 遅れと不利な約定")
    show2(rows)
    # 崩れる条件: 全期間をまとめて(BTC・ETH)
    allt = []
    for k, d in D.items():
        t = run(d)
        t = t[t.sym != "SOL"].copy()
        t["period"] = k
        allt.append(t)
    A = pd.concat(allt)
    A["date"] = pd.to_datetime(A.ts + 9 * 3600 - 7 * 3600, unit="s")  # 日本時間7時区切りの日
    A["month"] = A.date.dt.strftime("%Y-%m")
    A["hour"] = ((A.ts + 9 * 3600) % 86400 // 3600 // 6 * 6).astype(int)
    A["wd"] = A.date.dt.dayofweek
    dv = A.groupby("day").sd_bp.transform("mean")
    A["volq"] = pd.qcut(dv.rank(method="first"), 4, labels=["静", "やや静", "やや荒", "荒"])
    A["pxq"] = A.groupby(["period", "sym"]).g_px.transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["安", "中", "高"])
    )
    for col in ("month", "hour", "wd", "volq", "pxq", "sym", "period"):
        rows = [m(g, f"{col}={v}") for v, g in A.groupby(col, observed=True)]
        print(f"\n== 崩れる条件: {col}")
        show2(rows)
    A.to_pickle("/tmp/llref_f1_all.pkl")
