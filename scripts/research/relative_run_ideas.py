# ruff: noqa: E501
# {
#   "責務": {"relative_run_ideas": "相対値の分析で見つけた改善案(PR1〜PR5)を、流れにして測る。PR1:強弱の差が費用の何倍かで間引く、PR2:強弱の散らばりが大きい時だけ建てる、PR3:順張りと逆張りを直前の成績で切り替える、PR4:三角の収れんを全三角にプールし、遅れと費用を上げて確かめる、PR5:暗号資産の固有の反転を、横断面の散らばりが大きい時だけにする"},
#   "補足": ["使い方: relative_run_ideas.py データのフォルダ 暗号のdb 出力のプレフィックス", "格子(閾値・窓・保有)は結果を見る前に決めた。流れの数が試した数"]
# }
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from relative_lib import (
    BAR,
    CRYPTO,
    GMO_CRYPTO,
    PAIRS,
    T0_CR,
    cost_of,
    crypto_relative_block,
    fx_relative_block,
    hour_rows,
    load_crypto,
    load_fx,
)

from fx_trader.integration.streams import Stream, save_streams
from fx_trader.relative import strength, triangle
from fx_trader.relative.evaluate import to_daily

CR_COST_BP = 4.0


# {
#   "責務": {"mk": "決定ごとの損益から流れを作る(取引した決定だけ)"},
#   "引数": {"name": "名前", "group": "仲間", "ts": "時刻", "pnl": "決定ごとの損益(bp)", "m": "取引した行", "hours": "保有時間"},
#   "戻り値": {"s": "Stream"}
# }
def mk(name, group, ts, pnl, m, hours):
    days, d, act = to_daily(ts[m], pnl[m], np.ones(int(m.sum())), hours)
    return Stream(name, group, days[act], d[act], np.ones(int(act.sum()), dtype=np.int64))


# {
#   "責務": {"pair_tables": "通貨の組(強い,弱い)から、ペアの列番号・向きの符号・費用を引く8×8の表を作る"},
#   "戻り値": {"idx": "(8,8)", "sg": "(8,8)", "cost": "(8,8)"}
# }
def pair_tables():
    base, quote = strength.pair_index(PAIRS)
    tab = triangle.pair_lookup(base, quote)
    idx = np.zeros((8, 8), dtype=int)
    sg = np.zeros((8, 8))
    cs = np.zeros((8, 8))
    for (a, b), (j, s) in tab.items():
        idx[a, b], sg[a, b], cs[a, b] = j, s, cost_of(PAIRS[j])
    return idx, sg, cs


# {
#   "責務": {"rank_decisions": "強弱の窓Lの最強と最弱の通貨を、強い方を買う向きで1ペアにし、先H本の収益(bp、順張りの向き)・強弱の差(bp)・費用を決定ごとに返す"},
#   "引数": {"logp": "(T,28)", "rows": "行", "blk": "ブロック", "lw": "窓(本)", "hw": "保有(本)"},
#   "戻り値": {"gross": "順張りの総収益(nanあり)", "gap": "強弱の差(bp)", "cost": "費用(bp)", "disp": "強弱の散らばり(bp)"}
# }
def rank_decisions(logp, rows, blk, lw, hw):
    idx, sg, cs = pair_tables()
    s = blk["change"][lw]
    valid = ~np.isnan(s).any(axis=1)
    sf = np.where(np.isnan(s), 0.0, s)
    hi, lo = sf.argmax(1), sf.argmin(1)
    j = idx[hi, lo]
    fwd = 1e4 * (logp[rows + hw, j] - logp[rows, j]) * sg[hi, lo]
    gap = 1e4 * (sf[np.arange(len(rows)), hi] - sf[np.arange(len(rows)), lo])
    ok = valid & np.isfinite(fwd)
    return (
        np.where(ok, fwd, np.nan),
        np.where(valid, gap, np.nan),
        cs[hi, lo],
        1e4 * blk["disp"][lw],
    )


# {
#   "責務": {"trailing_median": "決定の列の直前n本の中央値(その時刻の値は含めない)"},
#   "引数": {"x": "(R,)", "n": "本数"}, "戻り値": {"m": "(R,)"}
# }
def trailing_median(x, n):
    return pd.Series(x).rolling(n, min_periods=n // 3).median().shift(1).to_numpy()


# {
#   "責務": {"fx_ideas": "PR1(差の閾値)、PR2(散らばりの条件)、PR3(順張り逆張りの切替)の流れを作る"},
#   "引数": {"logp": "(T,28)", "rows": "行", "blk": "ブロック", "ts": "時刻"}, "戻り値": {"streams": "一覧"}
# }
def fx_ideas(logp, rows, blk, ts):
    out = []
    thr = {"1h": (15, 30), "4h": (25, 50), "1d": (50, 100)}
    for ln, lw in (("1h", 12), ("4h", 48), ("1d", 288)):
        for hn, hw in (("4h", 48), ("1d", 288)):
            g, gap, c, disp = rank_decisions(logp, rows, blk, lw, hw)
            ok = np.isfinite(g)
            hours = hw / 12
            for t in thr[ln]:  # PR1
                m = ok & (gap > t)
                out.append(mk(f"rvx:PR1gapM_L{ln}_H{hn}_g{t}", "rvx_gap", ts, g - c, m, hours))
                out.append(mk(f"rvx:PR1gapR_L{ln}_H{hn}_g{t}", "rvx_gap", ts, -g - c, m, hours))
            med = trailing_median(disp, 24 * 60)  # PR2
            m = ok & (disp > med)
            out.append(mk(f"rvx:PR2dispM_L{ln}_H{hn}", "rvx_disp", ts, g - c, m, hours))
            out.append(mk(f"rvx:PR2dispR_L{ln}_H{hn}", "rvx_disp", ts, -g - c, m, hours))
            # PR3: 直前90日の、結果の出た決定の順張り・逆張りの平均損益で向きを選ぶ(結果が出るのは保有hw本=hw/12時間後)
            lag = int(hw / 12) + 1
            gm = (
                pd.Series(np.where(ok, g - c, np.nan))
                .rolling(24 * 90, min_periods=24 * 20)
                .mean()
                .shift(lag)
                .to_numpy()
            )
            gr = (
                pd.Series(np.where(ok, -g - c, np.nan))
                .rolling(24 * 90, min_periods=24 * 20)
                .mean()
                .shift(lag)
                .to_numpy()
            )
            pick_m = gm >= gr
            sw = np.where(pick_m, g - c, -g - c)
            m = ok & np.isfinite(gm) & np.isfinite(gr)
            out.append(mk(f"rvx:PR3switch_L{ln}_H{hn}", "rvx_switch", ts, sw, m, hours))
            # 切替に、差の閾値を重ねたもの
            t = thr[ln][0]
            out.append(
                mk(f"rvx:PR3switchgap_L{ln}_H{hn}_g{t}", "rvx_switch", ts, sw, m & (gap > t), hours)
            )
    return out


# {
#   "責務": {"tri_ideas": "PR4: 全56三角にプールした収れん。乖離のz>閾値の三角を全部、等しい大きさで建てる。遅れ(次の5分足)と費用の1.5倍での頑健性も流れにする"},
#   "引数": {"logp": "(T,28)", "rows": "行", "blk": "ブロック", "ts": "時刻"}, "戻り値": {"streams": "一覧"}
# }
def tri_ideas(logp, rows, blk, ts):
    out = []
    base, quote = strength.pair_index(PAIRS)
    tab = triangle.pair_lookup(base, quote)
    tris = blk["tris"]
    z, d = blk["tri_z"], blk["tri_dev"]
    cost = np.array(
        [sum(cost_of(PAIRS[tab[p][0]]) for p in ((a, b), (b, c), (a, c))) for a, b, c in tris]
    )
    d1 = np.vstack([d[1:], np.full((1, d.shape[1]), np.nan)])
    # 遅れ: 5分後に入り、その1時間後に出る。dを5分格子で作る
    dd, _ = triangle.triangle_deviation(
        logp[np.r_[rows + 1, rows + 13]].astype(np.float64), base, quote, tris
    )
    r = len(rows)
    d_in, d_out = dd[:r], dd[r:]
    jpy = np.array([2 in t or 3 in t for t in tris])  # 円を含む
    jpy = np.array([3 in t for t in tris])
    for thr in (3.0,):
        sel = np.isfinite(z) & np.isfinite(d1) & (np.abs(z) > thr)
        for tag, mask in (("all56", np.ones(len(tris), bool)), ("jpy21", jpy), ("nonjpy35", ~jpy)):
            for dly, (da, db) in (("d0", (d, d1)), ("d5m", (d_in, d_out))):
                for cm in (1.0, 1.5):
                    pnl_m = np.where(
                        sel & mask[None, :], -np.sign(z) * (db - da) - cm * cost[None, :], np.nan
                    )
                    n = np.sum(np.isfinite(pnl_m), axis=1)
                    tot = np.nansum(pnl_m, axis=1) / np.maximum(n, 1)  # 建てた三角の平均(1単位)
                    out.append(
                        mk(
                            f"rvx:PR4tri_{tag}_z{int(thr)}_{dly}_c{cm}",
                            "rvx_tri",
                            ts,
                            tot,
                            n > 0,
                            1.0,
                        )
                    )
    return out


# {
#   "責務": {"cr_ideas": "PR5: 暗号資産の固有の反転/順張りを、横断面の散らばり(24時間)が直前60日の中央値より大きい時だけにする。結果の出た決定の成績で反転/順張りを切り替える版も作る"},
#   "引数": {"logp": "(T,14)", "rows": "行", "blk": "ブロック", "ts": "時刻"}, "戻り値": {"streams": "一覧"}
# }
def cr_ideas(logp, rows, blk, ts):
    out = []
    disp = blk["disp"][24]
    med = trailing_median(disp, 24 * 60)
    for uname, cols, k in (
        ("all14", list(range(len(CRYPTO))), 2),
        ("gmo6", [CRYPTO.index(c) for c in GMO_CRYPTO], 1),
    ):
        for lh in (24, 72):
            sc = blk["idio"][lh][:, cols]
            order = np.argsort(np.where(np.isnan(sc), np.inf, sc), axis=1)
            valid = (~np.isnan(sc)).sum(1) >= 2 * k + 1
            for hh in (4, 24):
                fwd = 1e4 * (logp[rows + 12 * hh][:, cols] - logp[rows][:, cols])
                lo = np.take_along_axis(fwd, order[:, :k], axis=1)
                hi = np.take_along_axis(fwd, order[:, -k:], axis=1)
                gross_rev = np.concatenate([lo, -hi], axis=1).mean(
                    1
                )  # 反転(負けを買い勝ちを売る)の総収益
                ok = valid & np.isfinite(gross_rev)
                rev, mom = gross_rev - CR_COST_BP, -gross_rev - CR_COST_BP
                m = ok & (disp > med)
                out.append(
                    mk(f"rvx:PR5crrevdisp_{uname}_L{lh}h_H{hh}h", "rvx_cr", ts, rev, m, float(hh))
                )
                out.append(
                    mk(f"rvx:PR5crmomdisp_{uname}_L{lh}h_H{hh}h", "rvx_cr", ts, mom, m, float(hh))
                )
                lag = hh + 1
                a = (
                    pd.Series(np.where(ok, rev, np.nan))
                    .rolling(24 * 90, min_periods=24 * 20)
                    .mean()
                    .shift(lag)
                    .to_numpy()
                )
                b = (
                    pd.Series(np.where(ok, mom, np.nan))
                    .rolling(24 * 90, min_periods=24 * 20)
                    .mean()
                    .shift(lag)
                    .to_numpy()
                )
                sw = np.where(a >= b, rev, mom)
                mm = ok & np.isfinite(a) & np.isfinite(b)
                out.append(
                    mk(f"rvx:PR5crswitch_{uname}_L{lh}h_H{hh}h", "rvx_cr", ts, sw, mm, float(hh))
                )
                out.append(
                    mk(
                        f"rvx:PR5crswitchdisp_{uname}_L{lh}h_H{hh}h",
                        "rvx_cr",
                        ts,
                        sw,
                        mm & (disp > med),
                        float(hh),
                    )
                )
    return out


if __name__ == "__main__":
    data, db, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    t0, lfx, n = load_fx(data)
    rows = hour_rows(t0, n)
    rows = rows[(rows >= 1000) & (rows + 288 < n)]
    ts = t0 + (rows + 1) * BAR
    blk = fx_relative_block(lfx, rows)
    s1 = fx_ideas(lfx, rows, blk, ts)
    save_streams(s1, outp.with_name(outp.name + "_fx.csv"))
    s2 = tri_ideas(lfx, rows, blk, ts)
    save_streams(s2, outp.with_name(outp.name + "_tri.csv"))
    lcr, ncr = load_crypto(data, db)
    rows = hour_rows(T0_CR, ncr)
    rows = rows[(rows >= 1000) & (rows + 288 < ncr)]
    ts = T0_CR + (rows + 1) * BAR
    cblk = crypto_relative_block(lcr, rows)
    s3 = cr_ideas(lcr, rows, cblk, ts)
    save_streams(s3, outp.with_name(outp.name + "_cr.csv"))
    print("ideas", len(s1), len(s2), len(s3), flush=True)
