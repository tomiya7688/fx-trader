# ruff: noqa: E501
# {
#   "責務": {"relative_run_streams": "相対値の規則をそのまま日損益の流れにして CSV に保存する。(1)通貨強弱の順位の上位買い・下位売り (2)三角乖離の収れん (3)暗号資産の固有の動きの反転"},
#   "補足": [
#     "使い方: relative_run_streams.py データのフォルダ 暗号のdb 出力のCSV(プレフィックス)",
#     "毎時の決定、保有H時間。保有が重なるので、損益を保有時間で割って1単位のポジションにそろえる(evaluate.to_daily)",
#     "規則は結果を見る前に決めた格子(L,H,k,閾値)の全部を流れにする。試した数は、流れの数",
#     "費用は relative_lib.cost_of(円クロス0.8〜2.0bp、他2〜2.5bpの仮置き)。暗号資産は1脚の往復費用 CR_COST_BP"
#   ]
# }
import sys
from pathlib import Path

import numpy as np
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
#   "責務": {"mk_stream": "決定ごとの損益(bp)を日の流れにする"},
#   "引数": {"name": "流れの名前", "group": "仲間", "ts": "決定時刻", "pnl": "決定ごとの損益(保有時間で割る前)", "side": "取引の有無(0なら無し)", "hours": "保有時間"},
#   "戻り値": {"stream": "Stream"}
# }
def mk_stream(name, group, ts, pnl, side, hours):
    days, d, act = to_daily(ts, pnl, side, hours)
    keep = act
    return Stream(name, group, days[keep], d[keep], np.ones(int(keep.sum()), dtype=np.int64))


# {
#   "責務": {"fx_rank_streams": "通貨強弱の順位の上位買い・下位売り。強弱の窓L、保有H、上下k通貨。momentum=Trueが上位買い(指示どおり)、Falseは逆(反転。探索の対照)"},
#   "引数": {"logp": "(T,28)", "rows": "正時の行", "blk": "fx_relative_block", "ts": "時刻"},
#   "戻り値": {"streams": "Streamの一覧"}
# }
def fx_rank_streams(logp, rows, blk, ts):
    base, quote = strength.pair_index(PAIRS)
    tab = triangle.pair_lookup(base, quote)
    out = []
    for lname, lw in (("1h", 12), ("4h", 48), ("1d", 288)):
        s = blk["change"][lw]
        order = np.argsort(np.where(np.isnan(s), np.nan, s), axis=1)  # 昇順(nanは末尾)
        valid = ~np.isnan(s).any(axis=1)
        for hname, hw in (("4h", 48), ("1d", 288)):
            fwd = logp[rows + hw] - logp[rows]
            for k in (1, 2):
                for mom in (True, False):
                    pnl = np.zeros(len(rows))
                    nleg = np.zeros(len(rows))
                    for a in range(k):
                        for b in range(k):
                            strong = order[:, -1 - a]
                            weak = order[:, b]
                            for t in np.where(valid)[0]:
                                j, sg = tab[(int(strong[t]), int(weak[t]))]
                                f = 1e4 * fwd[t, j] * sg  # 強い通貨を買い弱い通貨を売る向きの収益
                                if not np.isfinite(f):
                                    continue
                                v = (f if mom else -f) - cost_of(PAIRS[j])
                                pnl[t] += v
                                nleg[t] += 1
                    ok = nleg > 0
                    pnl[ok] /= nleg[ok]
                    name = f"rv:rank{'M' if mom else 'R'}_L{lname}_H{hname}_k{k}"
                    out.append(
                        mk_stream(
                            name,
                            "rv_rank" + ("M" if mom else "R"),
                            ts[ok],
                            pnl[ok],
                            np.ones(int(ok.sum())),
                            hw / 12,
                        )
                    )
    return out


# {
#   "責務": {"fx_tri_streams": "三角乖離の収れん。円を含む(USD,X,JPY)の6つの三角で、直近の乖離のzが閾値を超えたら、乖離が縮む向きに3脚を建て、1時間(12本)保有"},
#   "引数": {"blk": "fx_relative_block", "ts": "時刻"}, "戻り値": {"streams": "Streamの一覧"}
# }
def fx_tri_streams(blk, ts, rows):
    out = []
    names = blk["tri_names"]
    tris = blk["tris"]
    cur = [cc for cc in strength.CURRENCIES]
    base, quote = strength.pair_index(PAIRS)
    tab = triangle.pair_lookup(base, quote)
    for nm in ("USDEURJPY", "USDGBPJPY", "USDJPYAUD", "USDJPYNZD", "USDJPYCAD", "USDJPYCHF"):
        i = names.index(nm)
        a, b, c = tris[i]
        legs = [tab[(a, b)][0], tab[(b, c)][0], tab[(a, c)][0]]
        cost = sum(cost_of(PAIRS[x]) for x in legs)
        z, d = blk["tri_z"][:, i], blk["tri_dev"][:, i]
        d1 = np.r_[d[1:], np.nan]  # 1時間後(次の正時の行)
        for thr in (2.0, 3.0):
            m = np.isfinite(z) & np.isfinite(d1) & (np.abs(z) > thr)
            pnl = -np.sign(z[m]) * (d1[m] - d[m]) - cost
            label = "".join(cur[x][:3] for x in (a, b, c))
            out.append(
                mk_stream(
                    f"rv:tri_{label}_z{int(thr)}", "rv_tri", ts[m], pnl, np.ones(int(m.sum())), 1.0
                )
            )
    return out


# {
#   "責務": {"cr_rev_streams": "暗号資産の固有の動きの反転。固有の動きの窓Lの順位が最低のk銘柄を買い、最高のk銘柄を売る(ドル中立)。保有H時間。universe=全14か、GMOで取り引きできる6"},
#   "引数": {"logp": "(T,14)", "rows": "正時の行", "blk": "crypto_relative_block", "ts": "時刻"},
#   "戻り値": {"streams": "Streamの一覧"}
# }
def cr_rev_streams(logp, rows, blk, ts):
    out = []
    for uname, cols, k in (
        ("all14", list(range(len(CRYPTO))), 2),
        ("gmo6", [CRYPTO.index(c) for c in GMO_CRYPTO], 1),
    ):
        for lh in (4, 24, 72):
            sc = blk["idio"][lh][:, cols]  # 固有の動き(窓の合計)
            order = np.argsort(np.where(np.isnan(sc), np.inf, sc), axis=1)
            valid = (~np.isnan(sc)).sum(1) >= 2 * k + 1
            for hh in (4, 24):
                fwd = 1e4 * (logp[rows + 12 * hh][:, cols] - logp[rows][:, cols])
                pnl = np.zeros(len(rows))
                ok = np.zeros(len(rows), dtype=bool)
                for t in np.where(valid)[0]:
                    lo, hi = order[t, :k], order[t, -k:]  # 負けた銘柄(買う)、勝った銘柄(売る)
                    f = np.r_[fwd[t, lo], -fwd[t, hi]]
                    if np.isfinite(f).all():
                        pnl[t] = np.mean(f - CR_COST_BP)
                        ok[t] = True
                for mom in (False,):
                    out.append(
                        mk_stream(
                            f"rv:crrev_{uname}_L{lh}h_H{hh}h",
                            "rv_crrev",
                            ts[ok],
                            pnl[ok],
                            np.ones(int(ok.sum())),
                            float(hh),
                        )
                    )
                out.append(
                    mk_stream(
                        f"rv:crmom_{uname}_L{lh}h_H{hh}h",
                        "rv_crmom",
                        ts[ok],
                        -(pnl[ok] + CR_COST_BP) - CR_COST_BP,
                        np.ones(int(ok.sum())),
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
    s1 = fx_rank_streams(lfx, rows, blk, ts)
    save_streams(s1, outp.with_name(outp.name + "_rank.csv"))
    s2 = fx_tri_streams(blk, ts, rows)
    save_streams(s2, outp.with_name(outp.name + "_tri.csv"))
    print("fx streams", len(s1), len(s2), flush=True)
    lcr, ncr = load_crypto(data, db)
    rows = hour_rows(T0_CR, ncr)
    rows = rows[(rows >= 1000) & (rows + 288 < ncr)]
    ts = T0_CR + (rows + 1) * BAR
    cblk = crypto_relative_block(lcr, rows)
    s3 = cr_rev_streams(lcr, rows, cblk, ts)
    save_streams(s3, outp.with_name(outp.name + "_cr.csv"))
    print("cr streams", len(s3), flush=True)
