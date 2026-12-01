# 板貼りの測定結果の集計: 日損益のCSV(mm_study.py full の出力)から、設計書の表(Markdown)を出す
# 使い方: python scripts/research/mm_report.py main|tox|sens|walk|stat|streams BTC ETH ...
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/research")
from mm_lib import rank_score, summarize  # noqa: E402
from mm_study import A, B, FULL, cfg_key, day_no, window_summary  # noqa: E402

from fx_trader.analysis.inference_overfit import (
    benjamini_hochberg,
    dsr,
    hac_tstat,
    sharpe_ratio,
    moments,
)  # noqa: E402

P = dict(delta_bp=8, skew_bp=2, tox_thr=1.0, tox_pull_s=20.0)
C = dict(delta_bp=8, skew_bp=2)


# {
#   "責務": {"load": "銘柄・印の日損益と設定ごとの指標を読む"},
#   "引数": {"tag": "full_runの印", "sym": "銘柄"},
#   "戻り値": "(日損益のDataFrame, 設定ごとのDataFrame)"
# }
def load(tag, sym):
    return pd.read_csv(f"results/mm/daily_{tag}_{sym}.csv.gz"), pd.read_csv(
        f"results/mm/cfg_{tag}_{sym}.csv"
    )


def pct(x):
    return "-" if x is None or x != x else f"{x * 100:.1f}%"


def num(x, f="{:+.1f}"):
    return "-" if x is None or x != x else f.format(x)


# {
#   "責務": {"windows": "1設定の日損益から、期間ごとの指標の行を作る(全期間・期間A・期間B・Bの前半/後半・直近30/90日)"},
#   "引数": {"d": "1設定の日の表"},
#   "戻り値": "{窓の名前: summarizeの辞書}"
# }
def windows(d):
    d = d.reset_index(drop=True)
    out = {
        "全期間": window_summary(d, *FULL),
        "期間A(1〜5月)": window_summary(d, *A),
        "期間B(6〜11月)": window_summary(d, *B),
    }
    mid = day_no("2025-09-01")
    b = d[(d.day >= day_no(B[0])) & (d.day <= day_no(B[1]))].reset_index(drop=True)
    for nm, seg in (("B前半(6〜8月)", b[b.day < mid]), ("B後半(9〜11月)", b[b.day >= mid])):
        out[nm] = summarize(seg.reset_index(drop=True))
    last = d[d.active].tail(90).reset_index(drop=True)
    out["直近90稼働日"] = summarize(last)
    out["直近30稼働日"] = summarize(d[d.active].tail(30).reset_index(drop=True))
    return out


def row(name, s, jpy=None):
    return f"| {name} | {s['days']} | {pct(s['win'])} | {pct(s['win_low'])} | {num(s['mean_bp'])} | {num(s['sharpe'], '{:+.2f}')} | {num(s['worst_bp'], '{:+.0f}')} | {num(s['max_dd_bp'], '{:.0f}')} | {num(s['fills_day'], '{:.0f}')} |"


HEAD = "| 窓 | 稼働日 | 日勝率 | 下限 | 平均bp/日 | 日シャープ | 最悪の日bp | 最大DD bp | 約定/日 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |"


def main_table(syms, tag="pool", kw=P):
    for sym in syms:
        d, c = load(tag, sym)
        x = d[d.cfg == cfg_key(kw)]
        print(f"\n#### {sym}（主設定P）\n\n{HEAD}")
        for nm, s in windows(x).items():
            print(row(nm, s))
        full = x[x.active]
        print(
            f"\n1日の損益: 平均{full.pnl_jpy.mean():+.1f}円、中央値{full.pnl_jpy.median():+.1f}円、最悪{full.pnl_jpy.min():+.0f}円。相対在庫の日末の絶対値の最大: {np.abs(full.inv_end).max():.4f}（銘柄の単位）"
        )


def tox_table(syms, tag="pool"):
    print(
        "| 銘柄 | 設定 | 期間 | 日勝率 | 下限 | 平均bp/日 | 約定/日 | 逆選択(10秒後 bp) | 逆選択(60秒後 bp) | 出し直し/日 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for sym in syms:
        d, c = load(tag, sym)
        for nm, kw in (("回避あり(P)", P), ("回避なし(C)", C)):
            x = d[d.cfg == cfg_key(kw)]
            cc = c[c.cfg == cfg_key(kw)].iloc[0]
            for pn, per in (("A", A), ("B", B)):
                s = window_summary(x, *per)
                nd = max(s["days"], 1)
                print(
                    f"| {sym} | {nm} | {pn} | {pct(s['win'])} | {pct(s['win_low'])} | {num(s['mean_bp'])} | {num(s['fills_day'], '{:.0f}')} | {num(cc.mo10, '{:+.2f}')} | {num(cc.mo60, '{:+.2f}')} | {cc.n_requote / 334:.0f} |"
                )


def sens_table(syms):
    print(
        "| 銘柄 | 設定の変更 | 日勝率 | 下限 | 平均bp/日 | 日シャープ | 最悪bp | 約定/日 | 逆選択10秒 | 逆選択60秒 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for sym in syms:
        d, c = load("sens", sym)
        dp, cp = load("pool", sym)
        base = [
            ("基準P", dp[dp.cfg == cfg_key(P)], cp[cp.cfg == cfg_key(P)]),
            ("基準C(毒性なし)", dp[dp.cfg == cfg_key(C)], cp[cp.cfg == cfg_key(C)]),
        ]
        rows = []
        for key in d.cfg.unique():
            kw = json.loads(key)
            diff = {k: v for k, v in kw.items() if P.get(k) != v and C.get(k) != v}
            tag = "P" if kw.get("tox_thr") else "C"
            rows.append((f"{tag}+{diff}", d[d.cfg == key], c[c.cfg == key]))
        for nm, x, cc in base:
            s = window_summary(x.reset_index(drop=True), *B)
            print(
                f"| {sym} | {nm} | {pct(s['win'])} | {pct(s['win_low'])} | {num(s['mean_bp'])} | {num(s['sharpe'], '{:+.2f}')} | {num(s['worst_bp'], '{:+.0f}')} | {num(s['fills_day'], '{:.0f}')} | {num(cc.mo10.iloc[0], '{:+.2f}')} | {num(cc.mo60.iloc[0], '{:+.2f}')} |"
            )
        for nm, x, cc in rows:
            s = summarize(x.reset_index(drop=True))
            print(
                f"| {sym} | {nm} | {pct(s['win'])} | {pct(s['win_low'])} | {num(s['mean_bp'])} | {num(s['sharpe'], '{:+.2f}')} | {num(s['worst_bp'], '{:+.0f}')} | {num(s['fills_day'], '{:.0f}')} | {num(cc.mo10.iloc[0], '{:+.2f}')} | {num(cc.mo60.iloc[0], '{:+.2f}')} |"
            )


# {
#   "責務": {"walk": "未来を使わない逐次: 月ごとに、直前60日の順位(複数指標の順位の和)で設定を選び、次の1か月を測る"},
#   "引数": {"sym": "銘柄"},
#   "戻り値": "(逐次の日損益のDataFrame, 選ばれた設定の一覧)"
# }
def walk(sym, lookback=60, min_fills=10.0):
    d, _ = load("pool", sym)
    cfgs = list(d.cfg.unique())
    out, picks = [], []
    for m in range(1, 11):  # 2〜11月の各月を、直前60日で選んだ設定で測る
        start = pd.Timestamp(2025, m + 1, 1)
        end = start + pd.offsets.MonthBegin(1) - pd.Timedelta(days=1)
        t0, t1 = day_no(str(start.date())), day_no(str(end.date()))
        rows = []
        for k in cfgs:
            x = d[d.cfg == k]
            h = x[(x.day < t0) & (x.day >= t0 - lookback)].reset_index(drop=True)
            s = summarize(h)
            s["cfg"] = k
            rows.append(s)
        r = pd.DataFrame(rows)
        r = r[r.fills_day >= min_fills]
        if r.empty:
            picks.append((str(start.date()), None))
            continue
        r["win_last90"] = r["win_last90"].fillna(-1)
        best = r.assign(rk=rank_score(r)).sort_values("rk").iloc[0]["cfg"]
        picks.append((str(start.date()), best))
        x = d[(d.cfg == best) & (d.day >= t0) & (d.day <= t1)]
        out.append(x.assign(pick=best))
    return (pd.concat(out) if out else pd.DataFrame()), picks


def walk_table(syms):
    print(HEAD)
    for sym in syms:
        w, picks = walk(sym)
        if w.empty:
            print(f"| {sym} 逐次 | 0 | - | - | - | - | - | - | - |")
            continue
        s = summarize(w.reset_index(drop=True))
        print(row(f"{sym} 逐次(月ごとに直前60日で選ぶ)", s))
        wb = w[w.day >= day_no(B[0])]
        print(row(f"{sym} 逐次(期間Bの月のみ)", summarize(wb.reset_index(drop=True))))
        print("<!-- picks", sym, picks, "-->")


def stat_table(syms):
    print(
        "| 銘柄 | 主設定Pの期間B 日シャープ | 歪度 | 尖度 | HAC t | 片側p | 試した数(期間A) | DSR | プールの10設定のBH調整p(Pの値) |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for sym in syms:
        d, _ = load("pool", sym)
        sh, ps = {}, {}
        for k in d.cfg.unique():
            xb = d[
                (d.cfg == k) & d.active & (d.day >= day_no(B[0])) & (d.day <= day_no(B[1]))
            ].pnl_bp.values
            sh[k] = sharpe_ratio(xb) if len(xb) > 5 else 0.0
            ps[k] = hac_tstat(xb)["p_one_sided"] if len(xb) > 5 else 1.0
        kP = cfg_key(P)
        xb = d[
            (d.cfg == kP) & d.active & (d.day >= day_no(B[0])) & (d.day <= day_no(B[1]))
        ].pnl_bp.values
        sk, ku = moments(xb)
        var_sr = float(np.var(list(sh.values()), ddof=1))
        n_tr = 86
        dv = dsr(sh[kP], n_tr, var_sr, len(xb), sk, ku)
        keys = list(ps)
        adj = benjamini_hochberg([ps[k] for k in keys])["adj_p"][keys.index(kP)]
        t = hac_tstat(xb)
        print(
            f"| {sym} | {sh[kP]:+.3f} | {sk:+.2f} | {ku:.1f} | {t['t']:+.2f} | {t['p_one_sided']:.3f} | {n_tr} | {dv:.3f} | {adj:.3f} |"
        )


def streams(syms, path="results/streams/mm_streams.csv"):
    from fx_trader.integration.streams import Stream, save_streams

    out = []
    for sym in syms:
        d, _ = load("pool", sym)
        x = d[d.cfg == cfg_key(P)].sort_values("day")
        out.append(
            Stream(
                f"mm:P:{sym}",
                "mm",
                x.day.values.astype(np.int64),
                x.pnl_bp.values,
                x.fills.values.astype(np.int64),
            )
        )
    save_streams(out, path)
    print("saved", path, len(out))


# {
#   "責務": {"hedge_table": "ヘッジあり(レバレッジ取引で反対売買)の日損益の表(期間A・B・Bの前半後半・直近90日)を出す"},
#   "引数": {"syms": "銘柄(省略で全て)"}
# }
def hedge_table(syms):
    h = pd.read_csv("results/mm/hedged_equity.csv.gz")
    print(
        "| 銘柄 | 実行 | 窓 | 稼働日 | 日勝率 | 下限 | 平均bp/日 | 日シャープ | 最悪の日bp | 最大DD bp | 約定/日 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for (sym, run), g in h.groupby(["sym", "run"], sort=False):
        if syms and sym not in syms:
            continue
        for nm, s in windows(g.reset_index(drop=True)).items():
            if nm in (
                "全期間",
                "期間A(1〜5月)",
                "期間B(6〜11月)",
                "B前半(6〜8月)",
                "B後半(9〜11月)",
                "直近90稼働日",
            ):
                print(
                    f"| {sym} | {run} | {nm} | {s['days']} | {pct(s['win'])} | {pct(s['win_low'])} | {num(s['mean_bp'])} | {num(s['sharpe'], '{:+.2f}')} | {num(s['worst_bp'], '{:+.0f}')} | {num(s['max_dd_bp'], '{:.0f}')} | {num(s['fills_day'], '{:.0f}')} |"
                )


# {
#   "責務": {"streams_hedged": "ヘッジあり主設定Pの日損益を、流れのCSV(mm_hedged_streams.csv)にする"},
#   "引数": {"syms": "銘柄"}
# }
def streams_hedged(syms, path="results/streams/mm_hedged_streams.csv"):
    from fx_trader.integration.streams import Stream, save_streams

    h = pd.read_csv("results/mm/hedged_equity.csv.gz")
    out = []
    for sym in syms:
        x = h[(h.sym == sym) & (h.run == "P")].sort_values("day")
        if len(x):
            out.append(
                Stream(
                    f"mmh:P:{sym}",
                    "mmh",
                    x.day.values.astype(np.int64),
                    x.pnl_bp.values,
                    x.fills.values.astype(np.int64),
                )
            )
    save_streams(out, path)
    print("saved", path, len(out))


if __name__ == "__main__":
    cmd, syms = sys.argv[1], sys.argv[2:]
    {
        "main": main_table,
        "tox": tox_table,
        "sens": sens_table,
        "walk": walk_table,
        "stat": stat_table,
        "streams": streams,
        "hedge": hedge_table,
        "streams_hedged": streams_hedged,
    }[cmd](syms)
