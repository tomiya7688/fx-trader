# 先行遅行の改善(P25): 現物の板にメイカー(板に置く指値)で入る型を、約定の列から模擬する
# 買いの合図: 直前の売り約定価格(=買い気配の代理)に指値の買いを置き、その価格以下の売り約定が窓内に出たら約定とみなす
# 逆選択も含める: 約定した取引だけの損益を出す。出は成行(テイカー)で、約定の時刻から保有秒後の最初の逆向きの約定
# 手数料: GMO取引所(現物)の公開の料率。BTC/ETH/XRP/DAIは メイカー-0.01%(受取り)・テイカー0.05%、その他の銘柄は メイカー-0.03%・テイカー0.09%
# 使い方: python llref_maker.py 現物のnpzフォルダ [遅れ] [保有]
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from llref_lib import load_signals, simulate, metrics, show, day_index, K

FEES = {
    "BTC": (-1.0, 5.0),
    "ETH": (-1.0, 5.0),
    "SOL": (-3.0, 9.0),
}  # (メイカー片道bp, テイカー片道bp)


# {
#   "責務": {"maker_sim": "合図ごとに、指値の入りが約定したかを模擬し、約定した取引の損益を返す"},
#   "引数": {"win": "指値を置いておく秒数", "strict": "True=価格が指値を越えて約定した時だけ(待ち行列の最後尾を想定、保守的)、False=指値と同値でも約定(楽観的)",
#            "hold": "保有秒数", "lag": "置くまでの遅れ(秒)", "fees": "銘柄ごとの(メイカー,テイカー)片道bp",
#            "exit_maker": "True=出も指値(約定した時の最初の買い手の約定の価格、無ければ成行)の近似は使わず、出の手数料だけメイカーにした上限の見積り"},
#   "戻り値": "(約定した取引のDataFrame[sym,ts,day,dir,pnl(費用後),gross,taker_pnl(同じ合図を成行で入った場合)], 合図数, 約定数)"
# }
def maker_sim(
    df, bn, gb, gs, win=10, strict=True, hold=30, lag=1, fees=FEES, exit_maker=False, cooldown=5
):
    rows, last, nsig, nfill = [], {}, 0, 0
    d, ts, syms = df["dir"].values.astype(int), df.ts.values, df.sym.values
    for i in range(len(df)):
        s = syms[i]
        if ts[i] - last.get(s, -1e9) < hold + lag + win + cooldown:
            continue
        mf, tf = fees[s]
        if d[i] > 0:
            B, hit, opp, same = df.g_ls.values[i], gs[i], gs[i], gb[i]
        else:
            B, hit, opp, same = df.g_lb.values[i], gb[i], gb[i], gs[i]
        if np.isnan(B):
            continue
        nsig += 1
        ks = np.arange(lag, lag + win + 1)
        v = hit[ks]
        # 買い: 売り約定が指値以下(strictなら未満)。売り: 買い約定が指値以上(strictなら超)
        cond = (
            (v < B)
            if (d[i] > 0 and strict)
            else (v <= B)
            if d[i] > 0
            else (v > B)
            if strict
            else (v >= B)
        )
        cond &= ~np.isnan(v)
        j = np.where(cond)[0]
        if len(j) == 0:
            continue
        k0 = ks[j[0]]
        kf = k0
        while kf + 1 < K and hit[kf + 1] == hit[k0]:
            kf += 1
        if kf > lag + win or kf + hold >= K:
            continue
        # 出: 約定から保有秒後の最初の逆向きの約定(成行)
        later = opp[kf + hold :]
        vv = later[~np.isnan(later)]
        if len(vv) == 0:
            continue
        pe = vv[0]
        gross = (pe - B) * d[i]
        # 比較用: 同じ合図を成行(合図からlag秒後の最初の同じ向きの約定)で入った場合(往復テイカー)
        ent = same[lag]
        tk = np.nan
        if not np.isnan(ent):
            kk = lag
            while kk + 1 < K and same[kk + 1] == ent:
                kk += 1
            lt = opp[kk + hold :] if kk + hold < K else np.array([np.nan])
            lv = lt[~np.isnan(lt)]
            if len(lv):
                tk = (lv[0] - ent) * d[i] - 2 * tf
        net = gross - (tf if not exit_maker else mf) - mf
        rows.append((s, ts[i], d[i], net, gross, tk))
        nfill += 1
        last[s] = ts[i]
    t = pd.DataFrame(rows, columns=["sym", "ts", "dir", "pnl", "gross", "taker_pnl"])
    t["day"] = day_index(t.ts.values)
    return t, nsig, nfill


if __name__ == "__main__":
    F = sys.argv[1]
    lag = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    hold = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    df, bn, gb, gs = load_signals(F)
    print("合図", len(df), "日数", df.date.nunique())
    rows = []
    tk = simulate(df, bn, gb, gs, lag=lag, hold=hold)
    for fee in (10.0, 4.0, 0.0):
        rows.append(metrics(tk, fee_bp=fee, label=f"成行(往復テイカー) 手数料{fee}bp"))
    for sym in ("BTC", "ETH", "SOL"):
        rows.append(
            metrics(
                tk[tk.sym == sym],
                fee_bp=10.0 if sym != "SOL" else 18.0,
                label=f"  成行 {sym} 往復手数料",
            )
        )
    for win in (5, 10, 30):
        for strict in (True, False):
            t, ns, nf = maker_sim(df, bn, gb, gs, win=win, strict=strict, hold=hold, lag=lag)
            print(
                f"窓{win}秒 {'保守' if strict else '楽観'}: 合図{ns} 約定{nf} 約定率{nf / max(ns, 1):.1%} 約定した取引の粗利{t.gross.mean():.2f}bp"
                f" 費用後{t.pnl.mean():.2f}bp 同じ合図を成行で入った場合の粗利との比較(成行の費用後){t.taker_pnl.mean():.2f}bp"
            )
            rows.append(metrics(t, label=f"メイカー入り 窓{win} {'保守' if strict else '楽観'}"))
            if win == 10:
                for sym in ("BTC", "ETH", "SOL"):
                    rows.append(metrics(t[t.sym == sym], label=f"    {sym}"))
    t, ns, nf = maker_sim(df, bn, gb, gs, win=10, strict=True, hold=hold, lag=lag, exit_maker=True)
    rows.append(metrics(t, label="メイカー入り+出もメイカー手数料(上限の見積り) 窓10 保守"))
    show(rows)
