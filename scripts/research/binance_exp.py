# Binance(現物1分足)の特徴を足した効果。BTC・ETH、期間がそろった範囲(〜2024-11-04)だけで、同じ行・同じ歩進で比べる
# 先読みなし: 5分の格子の i 番目(開始 ts_i)の特徴は、Binanceの1分足のうち open_time が [ts_i, ts_i+5分) のものだけから作る
# (GMOの格子の終値と同じく、ts_i+5分の時点で確定している値)
import sqlite3
import numpy as np, pandas as pd

DB = "/home/user/fx-trader/data/binance.sqlite3"
MAP = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
END_MS = int(pd.Timestamp("2024-11-04 00:00:00", tz="UTC").timestamp() * 1000)
START_MS = {
    "BTC": int(pd.Timestamp("2021-05-01", tz="UTC").timestamp() * 1000),
    "ETH": int(pd.Timestamp("2022-06-03", tz="UTC").timestamp() * 1000),
}
BAR = 300000


# {
#   "責務": {"binance_5m": "Binance現物の1分足を5分の足(開始時刻をキーに)にまとめる"},
#   "引数": {"sym": "BTCUSDT など"},
#   "戻り値": {"df": "index=5分の開始ms、列 close, volume, taker_buy, trades"},
#   "補足": ["5分に1分足が5本そろわない足は除く(確定していない足を使わない)"]
# }
def binance_5m(sym):
    c = sqlite3.connect(DB)
    r = pd.read_sql_query(
        "select ts_ms,close,volume,taker_buy_base,trades from spot_klines_1m where symbol=? order by ts_ms",
        c,
        params=(sym,),
    )
    r["b"] = (r.ts_ms // BAR) * BAR
    g = r.groupby("b").agg(
        close=("close", "last"),
        volume=("volume", "sum"),
        taker_buy=("taker_buy_base", "sum"),
        trades=("trades", "sum"),
        n=("ts_ms", "count"),
    )
    return g[g.n == 5].drop(columns="n")


# {
#   "責務": {"bin_feats": "Binanceの5分の足から、動き・GMOとの差(先行遅行)・基準差・買い比率・出来高の相対量を作る"},
#   "引数": {"bg": "binance_5m の出力", "ts": "GMOの格子の時刻", "gmo_c": "GMOの対数終値", "F": "GMO側の基本特徴(z1,z3,z12)"},
#   "戻り値": {"E": "b_ で始まる列の表"}
# }
def bin_feats(bg, ts, gmo_c, F):
    b = bg.reindex(ts)
    lc = pd.Series(np.log(b["close"].values)).ffill(limit=2)
    sig = lc.diff().rolling(288, min_periods=200).std().shift(1)
    E = {}
    for k in (1, 3, 12):
        E[f"b_z{k}"] = (lc - lc.shift(k)) / (sig * np.sqrt(k))
        E[f"b_gap{k}"] = E[f"b_z{k}"] - F[f"z{k}"]
    basis = lc - pd.Series(gmo_c)
    E["b_basis"] = (basis - basis.rolling(288, min_periods=200).mean().shift(1)) / (
        basis.rolling(288, min_periods=200).std().shift(1) + 1e-9
    )
    v = b["volume"].reset_index(drop=True)
    tk = b["taker_buy"].reset_index(drop=True)
    tr = b["trades"].reset_index(drop=True)
    for w in (12, 72):
        E[f"b_tk{w}"] = tk.rolling(w).sum() / (v.rolling(w).sum() + 1e-12) - 0.5
    E["b_relvol"] = np.log(
        (v.rolling(12).sum() + 1)
        / (v.rolling(12).sum().rolling(288, min_periods=100).median().shift(1) + 1)
    )
    E["b_trades"] = np.log(
        (tr.rolling(12).sum() + 1)
        / (tr.rolling(12).sum().rolling(288, min_periods=100).median().shift(1) + 1)
    )
    return pd.DataFrame(E)


# {
#   "責務": {"run": "BTC・ETHの期間そろい範囲で、基本特徴とBinance特徴を足した場合を、同じ行・同じ歩進で比べる"},
#   "処理": ["GMOの基本特徴を作り、Binance特徴を時刻で結合", "期間(銘柄ごとの開始〜2024-11-04)に絞る", "logit・gbm0・gbm_tuned を、基本のみ/Binance追加で歩進評価", "表を出力"],
#   "引数": {"a": "引数(kind,h,cap,fold_q)", "B": "baseline モジュール", "prepare": "未使用(互換のため)", "report": "表を出力する関数"},
#   "戻り値": [],
#   "副作用": {"標準出力": "比較表"}
# }
def run(a, B, prepare, report):
    import re

    h = a.h
    cost = B.COST_BP["cr"]
    data = [r for r in B.build("cr", hs=(h,)) if r[0] in MAP and r[1] == h]
    rows_base = []
    rows_bin = []
    for s, hh, Fs, ts, fw, sig in data:
        gmo_c = np.log(B.load_grid(s)["close"])
        E = bin_feats(binance_5m(MAP[s]), ts, gmo_c, Fs)
        m = (ts >= START_MS[s]) & (ts <= END_MS)
        # 期間外と、Binance特徴が欠ける行は先のリターンをnanにして除く(基本のみの場合も同じ行にそろえる)
        fw2 = np.where(m & np.isfinite(E["b_z12"].values), fw, np.nan)
        rows_base.append((s, hh, Fs, ts, fw2, sig))
        rows_bin.append((s, hh, pd.concat([Fs, E], axis=1), ts, fw2, sig))
    base_cols = list(
        rows_base[0][2].columns
    )  # 行の条件は基本特徴だけ(b_ の欠けは0埋めだが、上で欠け行は除外済み)
    out = {}
    for nm, rows in (("base", rows_base), ("base+binance", rows_bin)):
        X, Y, T, S, Z, names = B.stack(rows, h, base_cols)
        P, Yu, stats = B.walk_forward(
            X, Y, T, S, Z, h, cost, ["logit", "gbm0", "gbm_tuned"], q_skip=6, log=lambda s: None
        )
        out[nm] = (P, Yu, T, len(names), S)
        print(
            f"{nm}: 行{len(Yu)} 特徴{len(names)} 検証{int(np.isfinite(P['logit']).sum())}件 期間 {pd.to_datetime(T[np.isfinite(P['logit'])].min(), unit='ms').date()}〜{pd.to_datetime(T[np.isfinite(P['logit'])].max(), unit='ms').date()}",
            flush=True,
        )
    n_tried = 2 * 3 * 2
    print(f"##### Binance特徴(h={h}) 試した数 {n_tried}")
    for nm, (P, Yu, T, nf, S) in out.items():
        print(f"[{nm}] 特徴{nf}")
        report(P, Yu, T, cost, n_tried)
    # 同じ行で銘柄別(上位10%の費用後)
    for nm, (P, Yu, T, nf, S) in out.items():
        for m in ("logit", "gbm_tuned"):
            p = P[m]
            ok = np.isfinite(p)
            conf = np.abs(p)
            thr = np.quantile(conf[ok], 0.9)
            msk = ok & (conf >= thr)
            net = Yu * np.sign(p) * 1e4 - cost
            print(
                f"  銘柄別 {nm} {m}: "
                + " ".join(
                    f"{s}:{net[msk & (S == s)].mean():+.1f}(n{(msk & (S == s)).sum()})"
                    for s in sorted(set(S))
                )
            )
