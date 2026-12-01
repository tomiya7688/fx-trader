# 先行遅行の分析の共通部品: ll9.py の出力(npz)を読み、経路から取引を再現し、複数の指標で評価する
import glob
import os

import numpy as np
import pandas as pd

K = 76


# {
#   "責務": {"load_signals": "フォルダ内のnpz(合図ごとの特徴と経路)を全て読んで1つにまとめる"},
#   "引数": {"folder": "ll9.pyの出力フォルダ"},
#   "戻り値": "(特徴のDataFrame, Binanceの経路, GMO買い側の経路, GMO売り側の経路)。時刻順"
# }
def load_signals(folder):
    dfs, bn, gb, gs = [], [], [], []
    for fn in sorted(glob.glob(f"{folder}/*.npz")):
        z = np.load(fn, allow_pickle=True)
        df = pd.DataFrame(z["vals"], columns=list(z["cols"]))
        base = os.path.basename(fn)[:-4]
        df["sym"] = base.split("_")[0]
        df["date"] = base.split("_", 1)[1]
        dfs.append(df)
        bn.append(z["bn"])
        gb.append(z["gb"])
        gs.append(z["gs"])
    df = pd.concat(dfs, ignore_index=True)
    o = np.argsort(df.ts.values, kind="stable")
    df = df.iloc[o].reset_index(drop=True)
    return df, np.vstack(bn)[o], np.vstack(gb)[o], np.vstack(gs)[o]


# {
#   "責務": {"day_index": "時刻(秒)から日本時間7:00区切りの日番号を作る"},
#   "戻り値": "整数の日番号"
# }
def day_index(ts):
    return np.floor((np.asarray(ts) - 22 * 3600) / 86400).astype(int)


# {
#   "責務": {"simulate": "合図の一覧から、遅れ・保有・出口規則を指定して、取引を再現する(銘柄ごとに重なりを避ける)"},
#   "引数": {"df": "特徴", "bn/gb/gs": "経路", "lag": "入りの遅れ(秒)", "hold": "保有(秒)",
#            "mask": "建てる合図の真偽(既定は全部)", "target": "利益確定(bp、None=無し)",
#            "revert": "Binanceの戻り幅(bp)で出る(None=無し)", "stop": "損切り(bp、None=無し)",
#            "step": "経路の刻み(秒)。0.5なら遅れ・保有は秒を刻みに直して使う", "bn_causal": "True=経路のBinanceが、その時刻に分かっている値(0.5秒刻み版)",
#            "strict": "True=ll6と同じ(出の約定が5秒以内に無い取引は捨てる)。False=最初の逆向きの約定まで待つ(必ず出る)"},
#   "戻り値": "取引のDataFrame(df の行番号 i, sym, ts, day, dir, pnl, exit_k)",
#   "補足": "入りは同じ向きの最初の約定(k=lag)、出は逆向きの最初の約定。値は経路の秒の格子で判断する"
# }
def simulate(
    df,
    bn,
    gb,
    gs,
    lag=1,
    hold=30,
    mask=None,
    target=None,
    revert=None,
    stop=None,
    cooldown=5,
    strict=False,
    step=1.0,
    bn_causal=False,
):
    n = len(df)
    Kw = gb.shape[1]  # 経路の長さ(刻みの数)
    lag_s, lag, hold = lag, int(round(lag / step)), int(round(hold / step))
    mask = np.ones(n, bool) if mask is None else np.asarray(mask)
    d = df["dir"].values.astype(int)
    ts = df.ts.values
    out = []
    last = {}
    syms = df.sym.values
    for i in range(n):
        if not mask[i]:
            continue
        s = syms[i]
        if ts[i] - last.get(s, -1e9) < (hold + lag) * step + cooldown:
            continue
        ent = gb[i, lag] if d[i] > 0 else gs[i, lag]
        if np.isnan(ent):
            continue
        opp = gs[i] if d[i] > 0 else gb[i]
        same = gb[i] if d[i] > 0 else gs[i]
        kf = lag  # 入りの約定の実際の秒(同じ約定が続く間は同じ値)。保有は約定の時刻から数える
        while kf + 1 < Kw and same[kf + 1] == ent:
            kf += 1
        if kf + hold >= Kw:
            continue
        ks = np.arange(kf + 1, kf + hold + 1)
        px = opp[ks]
        pnl_path = (px - ent) * d[i]
        stop_k = None
        m = d[i] * bn[i, ks]
        cond = np.zeros(len(ks), bool)
        if target is not None:
            cond |= pnl_path >= target
        if revert is not None:
            # k秒の区間のBinanceは(k+1)秒に確定する。秒kの出の判断には、秒k-1までの値だけを使う(未来を使わない)
            if bn_causal:  # 経路が、その時刻に分かっている値(0.5秒刻み版)
                rel = d[i] * (bn[i, kf : ks[-1] + 1] - bn[i, kf])
            else:
                rel = d[i] * (
                    bn[i, kf - 1 : ks[-1]] - bn[i, kf - 1]
                )  # 入った時に分かっていた値からの有利な動き(bp)
            pk = np.maximum.accumulate(np.maximum(rel, 0))
            cond |= (pk - rel)[1:] >= revert
        if stop is not None:
            cond |= pnl_path <= -stop
        cond &= ~np.isnan(pnl_path)
        j = np.where(cond)[0]
        k_exit = ks[j[0]] if len(j) else ks[-1]
        pe = opp[k_exit]
        if np.isnan(pe):
            if strict:
                continue  # ll6と同じ: 規定の時刻から5秒以内に逆向きの約定が無ければ見送る(最初の合図から再挑戦)
            # 規定の秒で逆向きの約定が無い時は、保有満了後の最初の有効な値を探す
            later = opp[k_exit:]
            v = later[~np.isnan(later)]
            if len(v) == 0:
                continue
            pe = v[0]
        out.append((i, s, ts[i], d[i], (pe - ent) * d[i], k_exit))
        last[s] = ts[i]
    t = pd.DataFrame(out, columns=["i", "sym", "ts", "dir", "pnl", "exit_k"])
    t["day"] = day_index(t.ts.values)
    return t


# {
#   "責務": {"wilson_lower": "割合の95%区間の下限(Wilson)"},
#   "引数": {"w": "勝ち数", "n": "標本数"}, "戻り値": "下限(0〜1)"
# }
def wilson_lower(w, n):
    if n == 0:
        return float("nan")
    p, z = w / n, 1.96
    c = (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return float(c)


# {
#   "責務": {"metrics": "取引の一覧を、複数の指標で要約する(利用者の決定: 指標は1つにしない)"},
#   "引数": {"t": "取引", "fee_bp": "往復の手数料", "size": "取引ごとの大きさ(None=等倍)", "weights": "重み列名は使わない"},
#   "戻り値": "辞書: 回数・1回の損益・取引の勝率・日勝率・日勝率の下限・日シャープ・ソルティノ・最悪の日・日数"
# }
def metrics(t, fee_bp=0.0, size=None, label=""):
    if len(t) == 0:
        return {"label": label, "n": 0}
    sz = np.ones(len(t)) if size is None else np.asarray(size, float)
    pnl = (t.pnl.values - fee_bp) * sz
    day = t.day.values
    dp = pd.Series(pnl).groupby(day).sum()
    nd = len(dp)
    wd = int((dp > 0).sum())
    dn = dp[dp < 0]
    sortino = dp.mean() / (np.sqrt((np.minimum(dp, 0) ** 2).mean()) + 1e-12)
    return {
        "label": label,
        "n": len(t),
        "per_trade": float((t.pnl.values - fee_bp).mean()),
        "per_trade_w": float(pnl.sum() / sz.sum()),
        "trade_win": float(((t.pnl.values - fee_bp) > 0).mean()),
        "days": nd,
        "day_win": wd / nd,
        "day_win_lo": wilson_lower(wd, nd),
        "day_sharpe": float(dp.mean() / dp.std(ddof=1))
        if nd > 1 and dp.std() > 0
        else float("nan"),
        "sortino": float(sortino),
        "worst_day": float(dp.min()),
        "mean_day": float(dp.mean()),
    }


# {
#   "責務": {"windows": "全期間・前半・後半・直近30日の指標を並べる(利用者の指示: 窓を必ず並べる)"},
#   "戻り値": "指標の辞書のリスト"
# }
def windows(t, fee_bp=0.0, size=None, label="", recent=30):
    out = []
    days = np.sort(t.day.unique())
    mid = days[len(days) // 2]
    sz = None if size is None else pd.Series(np.asarray(size, float), index=t.index)
    for name, sel in (
        ("全期間", t.day >= -(10**9)),
        ("前半", t.day < mid),
        ("後半", t.day >= mid),
        (f"直近{recent}日", t.day > days[-1] - recent),
    ):
        tt = t[sel]
        out.append(metrics(tt, fee_bp, None if sz is None else sz[sel].values, f"{label} {name}"))
    return out


# {
#   "責務": {"show": "指標の一覧を表で表示する"}, "引数": {"rows": "metricsの辞書のリスト"}
# }
def show(rows):
    cols = [
        "label",
        "n",
        "per_trade",
        "trade_win",
        "days",
        "day_win",
        "day_win_lo",
        "day_sharpe",
        "sortino",
        "worst_day",
    ]
    d = pd.DataFrame(rows)
    for c in cols:
        if c not in d:
            d[c] = np.nan
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(d[cols].round(3).to_string(index=False))


# {
#   "責務": {"limit_concurrency": "同じ向きの同時建玉(銘柄をまたぐ)の上限を超える取引を見送る(提案P22)"},
#   "引数": {"t": "simulateの出力(ts=合図の秒, exit_k=出の秒)", "limit": "同じ向きの同時建玉の上限"},
#   "戻り値": "上限を満たす取引だけのDataFrame"
# }
def limit_concurrency(t, limit):
    t = t.sort_values("ts")
    open_ = []  # (出の時刻, 向き)
    keep = []
    for r in t.itertuples():
        open_ = [(e, d) for e, d in open_ if e > r.ts + 1]
        if sum(1 for e, d in open_ if d == r.dir) >= limit:
            keep.append(False)
            continue
        open_.append((r.ts + r.exit_k, r.dir))
        keep.append(True)
    return t[np.array(keep)]
