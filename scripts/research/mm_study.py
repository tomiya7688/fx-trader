# 板貼りの測定: 探索(期間A)・凍結の測り直し(期間B)・感度・逐次・流れの出力。設計と結果は docs/features/market-making.md
# 使い方: python scripts/research/mm_study.py explore BTC ETH   (期間A 2025-01-01〜05-31 で設定の格子を測る)
#         python scripts/research/mm_study.py frozen BTC ETH XRP  (凍結した仕様で期間B 2025-06-01〜11-30 を測り直す)
import itertools
import sys
from dataclasses import asdict, replace

import pandas as pd

sys.path.insert(0, "scripts/research")
from mm_lib import SYMS, evaluate, rank_score, summarize  # noqa: E402

from fx_trader.strategies.mm_sim import MMParams  # noqa: E402

A = ("2025-01-01", "2025-05-31")
B = ("2025-06-01", "2025-11-30")


# {
#   "責務": {"base_params": "銘柄の手数料を入れた基準の設定を返す"},
#   "引数": {"sym": "銘柄", "kw": "上書きする項目"},
#   "戻り値": "MMParams"
# }
def base_params(sym, **kw):
    s = SYMS[sym]
    return MMParams(maker_fee=s["maker"], taker_fee=s["taker"], **kw)


# {
#   "責務": {"grid": "探索の格子(仕様v1。期間Aだけで測る)"},
#   "戻り値": "設定のdictの一覧"
# }
def grid(stage=3):
    out = []
    if stage == 2:
        return grid2()
    # 第3段: スプレッドが広い時だけ出す(min_spread_bp)・Binanceの方向へ寄せる(tox_shift)。期間Aだけで
    for dl, ms in itertools.product((2, 4), (4, 8, 12)):
        out.append(dict(delta_bp=dl, skew_bp=2, min_spread_bp=ms))
        out.append(dict(delta_bp=dl, skew_bp=2, min_spread_bp=ms, tox_thr=1.0, tox_pull_s=20.0))
    for sh in (0.5, 1.0):
        out.append(dict(delta_bp=4, skew_bp=2, tox_thr=1.0, tox_pull_s=20.0, tox_shift=sh))
    return out


def grid2():
    out = []
    # 第1段(56設定。BTCの期間Aで測った記録は /tmp の実行ログのみ。要点は設計書): δ{2,4,8,16}×skew{0,2}×(毒性なし、閾値{1,1.5,2.5}×引き{5,20})
    # 第2段(下の16設定): 第1段で、遠く(δ16)・低い閾値・長い引きが良かったので、その外側を足す(期間Aだけで)
    for dl, sk, thr, pull in itertools.product((16, 24), (0, 2), (0.5, 1.0), (20.0, 60.0)):
        out.append(dict(delta_bp=dl, skew_bp=sk, tox_thr=thr, tox_pull_s=pull))
    return out


# {
#   "責務": {"explore": "期間Aで設定の格子を測り、1行ずつCSVへ書き足す(途中で止まっても残る)"},
#   "引数": {"syms": "銘柄", "period": "取引日の範囲", "tag": "出力名の印"}
# }
def explore(syms, period=A, tag="A3"):
    import os

    path = f"results/mm/explore_{tag}_{syms[0]}.csv"
    done = set()
    if os.path.exists(path):
        old = pd.read_csv(path)
        done = {
            (
                r.sym,
                r.delta_bp,
                r.skew_bp,
                r.tox_thr if r.tox_thr == r.tox_thr else 0.0,
                r.tox_pull_s if r.tox_pull_s == r.tox_pull_s else 0.0,
                getattr(r, "min_spread_bp", 0.0)
                if getattr(r, "min_spread_bp", 0.0) == getattr(r, "min_spread_bp", 0.0)
                else 0.0,
                getattr(r, "tox_shift", 0.0)
                if getattr(r, "tox_shift", 0.0) == getattr(r, "tox_shift", 0.0)
                else 0.0,
            )
            for r in old.itertuples()
        }
    for sym in syms:
        for kw in grid():
            key = (
                sym,
                kw["delta_bp"],
                kw["skew_bp"],
                kw.get("tox_thr", 0.0),
                kw.get("tox_pull_s", 0.0),
                kw.get("min_spread_bp", 0.0),
                kw.get("tox_shift", 0.0),
            )
            if key in done:
                continue
            r = evaluate(sym, *period, base_params(sym, **kw), use_bn=True)
            s = summarize(r["daily"])
            s.update(
                sym=sym,
                **kw,
                mo1=r["markout"][1],
                mo10=r["markout"][10],
                mo60=r["markout"][60],
                **{f"n_{k}": v for k, v in r["counts"].items()},
            )
            pd.DataFrame([s]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            print(
                sym,
                kw,
                f"win={s['win']} mean={s['mean_bp']:.1f} fills={s['fills_day']:.0f}",
                flush=True,
            )


FULL = ("2025-01-01", "2025-11-30")


# {
#   "責務": {"day_no": "日付(文字列)を取引日の番号(1970-01-01=0。日本時間の日付と同じ)にする"},
#   "引数": {"d": "日付"},
#   "戻り値": "整数"
# }
def day_no(d):
    import datetime as dt

    return dt.date.fromisoformat(d).toordinal() - dt.date(1970, 1, 1).toordinal()


# {
#   "責務": {"cfg_key": "設定のdictを、並び順に依らない文字列の鍵にする"},
#   "引数": {"kw": "設定"},
#   "戻り値": "JSON文字列"
# }
def cfg_key(kw):
    import json

    return json.dumps(kw, sort_keys=True)


# {
#   "責務": {"run_cfg": "設定dict(MMParamsの項目と、lot_jpy)で1銘柄・1期間を測る"},
#   "引数": {"sym": "銘柄", "kw": "設定。lot_jpyはMMParamsではなく金額", "period": "取引日の範囲"},
#   "戻り値": "evaluateの結果"
# }
def run_cfg(sym, kw, period=FULL):
    kw = dict(kw)
    lot = kw.pop("lot_jpy", 30000.0)
    sp = SYMS[sym]
    kw.setdefault("maker_fee", sp["maker"])
    kw.setdefault("taker_fee", sp["taker"])
    return evaluate(sym, *period, MMParams(**kw), lot_jpy=lot, use_bn=True)


# {
#   "責務": {"full_run": "設定の一覧を全期間で測り、日ごとの損益(圧縮CSV)と設定ごとの逆選択などを追記する(測った設定は飛ばす)"},
#   "引数": {"sym": "銘柄", "cfgs": "設定dictの一覧", "tag": "出力名の印"}
# }
def full_run(sym, cfgs, tag="main", period=FULL):
    import os

    dpath, cpath = f"results/mm/daily_{tag}_{sym}.csv.gz", f"results/mm/cfg_{tag}_{sym}.csv"
    done = set(pd.read_csv(cpath)["cfg"]) if os.path.exists(cpath) else set()
    for kw in cfgs:
        key = cfg_key(kw)
        if key in done:
            continue
        r = run_cfg(sym, kw, period)
        d = r["daily"].copy()
        d.insert(0, "cfg", key)
        d.to_csv(dpath, mode="a", header=not os.path.exists(dpath), index=False, compression="gzip")
        row = {
            "cfg": key,
            "sym": sym,
            "mo1": r["markout"][1],
            "mo10": r["markout"][10],
            "mo60": r["markout"][60],
            "n_fills": r["n_fills"],
            "inv_abs_lots": r["inv_abs_mean"],
            **{f"n_{k}": v for k, v in r["counts"].items()},
        }
        pd.DataFrame([row]).to_csv(cpath, mode="a", header=not os.path.exists(cpath), index=False)
        print(sym, key, flush=True)


# {
#   "責務": {"window_summary": "日ごとの損益の表(1設定)から、指定の取引日の範囲の指標を出す"},
#   "引数": {"daily": "日の表(day, pnl_bp, fills, active)", "d0/d1": "取引日の範囲(日付)"},
#   "戻り値": "summarizeの辞書"
# }
def window_summary(daily, d0, d1):
    m = (daily["day"] >= day_no(d0)) & (daily["day"] <= day_no(d1))
    return summarize(daily[m].reset_index(drop=True))


if __name__ == "__main__":
    cmd, syms = sys.argv[1], sys.argv[2:]
    if cmd == "explore":
        explore(syms)
    elif cmd == "full":  # python mm_study.py full 設定のJSONファイル 印 銘柄...
        import json

        cfgs = json.load(open(syms[0]))
        for sym in syms[2:]:
            full_run(sym, cfgs, tag=syms[1], period=B if syms[1].startswith("sens") else FULL)


# {
#   "責務": {"hedged_daily": "診断: 約定ごとに、h秒後の基準価格で在庫を即座にヘッジしたと仮定した日損益(円とbp)。在庫の価格リスクを除いた『約定の取り分』だけの日の勝率・シャープを測る(実際にはヘッジできない上限)"},
#   "引数": {"sym": "銘柄", "kw": "設定", "period": "取引日の範囲", "h": "ヘッジまでの秒"},
#   "戻り値": "DataFrame(day, pnl_jpy, pnl_bp, fills, active)"
# }
def hedged_daily(sym, kw, period=FULL, h=10, lot_jpy=30000.0):
    import numpy as np

    from fx_trader.strategies.mm_sim import run_mm

    from mm_lib import load_bn, load_gmo, lot_per_row, period_slice

    g = load_gmo(sym)
    lo, hi = period_slice(g["ts_ms"], *period)
    ts, px, sz, sd = (g[k][lo:hi] for k in ("ts_ms", "px", "sz", "sd"))
    sp = SYMS[sym]
    lot = lot_per_row(ts, px, lot_jpy, sp["step"], sp["minq"])
    t0, _, z = load_bn(sym)
    t = ts / 1000.0
    kw = dict(kw)
    kw.setdefault("maker_fee", sp["maker"])
    kw.setdefault("taker_fee", sp["taker"])
    p = MMParams(**kw)
    r = run_mm(t, px, sz, sd, lot, z, t0, sp["tick"], p)
    f = r.fills[r.fills[:, 4] == 1]
    i = f[:, 0].astype(int)
    j = np.minimum(np.searchsorted(t, t[i] + h), len(t) - 1)
    notional = f[:, 2] * f[:, 3]
    pnl = (
        f[:, 1] * (r.ref[j] - f[:, 2]) * f[:, 3] - p.maker_fee * notional
    )  # 約定価格との差+手数料(負=還元)
    day = (ts[i] + 2 * 3_600_000) // 86_400_000
    days = np.unique((ts + 2 * 3_600_000) // 86_400_000)
    pj = np.zeros(len(days))
    nf = np.zeros(len(days))
    ix = np.searchsorted(days, day)
    np.add.at(pj, ix, pnl)
    np.add.at(nf, ix, 1)
    cap = p.inv_max * lot_jpy
    return pd.DataFrame(
        {"day": days, "pnl_jpy": pj, "pnl_bp": pj / cap * 1e4, "fills": nf, "active": nf > 0}
    )


LEV_FEE = {
    "BTC": 0.0,
    "ETH": 0.0,
    "XRP": 0.0,
    "DOGE": 0.0003,
    "SOL": 0.0003,
}  # GMOレバレッジ取引のテイカー手数料率(公式のsymbols、2026-12-01)


# {
#   "責務": {"load_lev": "GMOレバレッジ取引(銘柄_JPY)の1秒集計(data/ticks1s)から、売り手主導・買い手主導の最初の価格と、最後の価格の有効な秒の列を作る"},
#   "引数": {"sym": "現物の銘柄名(BTC等)"},
#   "戻り値": "dict(sell_t, sell_p, buy_t, buy_p: 最初の価格 / sell_lt, sell_lp, buy_lt, buy_lp: 最後の価格)"
# }
def load_lev(sym):
    import glob

    import numpy as np

    parts = [np.load(f) for f in sorted(glob.glob(f"data/ticks1s/gmo_{sym}_JPY/2025-*.npz"))]
    t = np.concatenate([p["t"] for p in parts])
    o = np.argsort(t, kind="stable")
    t = t[o]
    out = {}
    for nm, first, last in (("sell", "sell_first", "sell_last"), ("buy", "buy_first", "buy_last")):
        f = np.concatenate([p[first] for p in parts])[o]
        l = np.concatenate([p[last] for p in parts])[o]  # noqa: E741
        m = ~np.isnan(f)
        out[f"{nm}_t"], out[f"{nm}_p"] = t[m], f[m]
        m2 = ~np.isnan(l)
        out[f"{nm}_lt"], out[f"{nm}_lp"] = t[m2], l[m2]
    return out


# {
#   "責務": {"hedged_equity_daily": "板貼りの約定ごとに、GMOレバレッジ取引(銘柄_JPY、手数料0〜0.03%)で、lh秒後に反対売買して在庫の価格リスクを消した場合の日損益(円とbp)を、保守的な価格(遅延後の最初の同じ向きの約定)と手数料・日のレバレッジ手数料込みで測る"},
#   "引数": {"sym": "銘柄", "kw": "板貼りの設定", "lh": "ヘッジの遅れ(秒)", "slip_bp": "ヘッジの追加の不利(bp)", "fee_day": "建玉の1日あたりのレバレッジ手数料率(公式 0.04%)", "lot_jpy": "1個の金額"},
#   "戻り値": "DataFrame(day, pnl_jpy, pnl_bp, fills, active)",
#   "補足": "ヘッジ後の損益=現物の(現金+在庫×基準価格)+ヘッジの(現金+建玉×レバレッジ側の中値)-日のレバレッジ手数料。現物の基準価格とレバレッジの価格のずれ(基底)は損益に入る。ヘッジの最小数量・証拠金は見ていない"
# }
def hedged_equity_daily(
    sym, kw, lh=1.0, slip_bp=0.0, fee_day=0.0004, period=FULL, lot_jpy=30000.0, band_lots=0.0
):
    import numpy as np

    from mm_lib import load_bn, load_gmo, lot_per_row, period_slice

    from fx_trader.strategies.mm_sim import run_mm

    g = load_gmo(sym)
    lo, hi = period_slice(g["ts_ms"], *period)
    ts, px, sz, sd = (g[k][lo:hi] for k in ("ts_ms", "px", "sz", "sd"))
    sp = SYMS[sym]
    lot = lot_per_row(ts, px, lot_jpy, sp["step"], sp["minq"])
    t0, _, z = load_bn(sym)
    t = ts / 1000.0
    kw = dict(kw)
    kw.setdefault("maker_fee", sp["maker"])
    kw.setdefault("taker_fee", sp["taker"])
    p = MMParams(**kw)
    r = run_mm(t, px, sz, sd, lot, z, t0, sp["tick"], p)
    L = load_lev(sym)
    f = r.fills
    i = f[:, 0].astype(int)
    side, q = f[:, 1], f[:, 3]
    # ヘッジの操作の列: (反映の時刻, 建玉の変化(負=売り))。band_lots=0なら、約定ごとに反対売買。band_lots>0なら、(相対在庫+建玉)が帯を超えた時だけ、在庫と同じ量にそろえる
    th_l, dq_l = [], []
    inv_s, hold = 0.0, 0.0
    for a in range(len(f)):
        inv_s += f[a, 1] * f[a, 3]
        if band_lots <= 0:
            th_l.append(np.ceil(t[i[a]] + lh))
            dq_l.append(-f[a, 1] * f[a, 3])
        elif abs(inv_s + hold) > band_lots * lot[i[a]]:
            th_l.append(np.ceil(t[i[a]] + lh))
            dq_l.append(-inv_s - hold)
            hold = -inv_s
    th, dq = np.array(th_l), np.array(dq_l)
    price = np.empty(len(th))
    for sgn, nm in (
        (-1.0, "sell"),
        (1.0, "buy"),
    ):  # 建玉を減らす(売る)なら売り手主導の価格、増やすなら買い手主導の価格
        m = np.sign(dq) == sgn
        k = np.minimum(np.searchsorted(L[f"{nm}_t"], th[m]), len(L[f"{nm}_t"]) - 1)
        price[m] = L[f"{nm}_p"][k]
    price = price * (1 + np.sign(dq) * slip_bp / 1e4)
    o = np.argsort(th, kind="stable")
    th, dq, price = th[o], dq[o], price[o]
    cash_h = np.cumsum(-dq * price - LEV_FEE[sym] * np.abs(dq) * price)
    pos_h = np.cumsum(dq)
    # 日末の時刻
    day = (ts + 2 * 3_600_000) // 86_400_000
    ud, first = np.unique(day, return_index=True)
    last = np.concatenate([first[1:] - 1, [len(day) - 1]])
    e = t[last]
    kk = np.searchsorted(th, e, side="right") - 1
    ch = np.where(kk >= 0, cash_h[np.maximum(kk, 0)], 0.0)
    ph = np.where(kk >= 0, pos_h[np.maximum(kk, 0)], 0.0)
    bi = np.maximum(np.searchsorted(L["buy_lt"], e, side="right") - 1, 0)
    si = np.maximum(np.searchsorted(L["sell_lt"], e, side="right") - 1, 0)
    mid = 0.5 * (L["buy_lp"][bi] + L["sell_lp"][si])
    eq = r.cash[last] + r.inv[last] * r.ref[last] + ch + ph * mid
    fee = fee_day * np.abs(ph) * mid
    pnl = np.diff(np.concatenate([[0.0], eq])) - fee
    nf = np.zeros(len(ud))
    np.add.at(nf, np.searchsorted(ud, day[i]), 1)
    cap = p.inv_max * lot_jpy
    return pd.DataFrame(
        {"day": ud, "pnl_jpy": pnl, "pnl_bp": pnl / cap * 1e4, "fills": nf, "active": nf > 0}
    )
