# 通年の先行遅行の拡張(SOL・DOGEのレバレッジを足す)の集計: 拡張前(BTC/ETH/XRP)と拡張後(5銘柄)を並べる
# 使い方: python ll25x_eval.py 作業フォルダ(ll25_run.pyの出力) 出力フォルダ(results/streams) 報告JSON
# 流れCSV(ll25_lev_sp0_ext.csv.gz など)は費用の仮定ごとに別ファイル。現物はGMOにBTC/ETH/XRPしか無いので拡張しない(既存のまま)
import datetime as dt
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ll25_eval as ev  # noqa: E402
import ll25_integrate as li  # noqa: E402

from fx_trader.integration.combiner import Policy, run_combiner, run_meta  # noqa: E402
from fx_trader.integration.streams import Stream, build_book  # noqa: E402
from fx_trader.strategies.leadlag_ticks1s import equal_weight, win_stats  # noqa: E402

LEV_CASES = ("lev_sp0", "lev_sp50", "lev_sp100")
BEFORE = ("BTC", "ETH", "XRP")
ALL5 = ("BTC", "ETH", "XRP", "SOL", "DOGE")
ADDED = ("SOL", "DOGE")
# 統合の方針(利用者の指定)。ebtopkは top_k=5, shrink_k=20
POLICY = Policy(
    method="ebtopk", top_k=5, shrink_k=20.0, warmup_days=20, min_active=10,
    lookback_days=120, halflife_days=45.0,
)  # fmt: skip


# {
#   "責務": {"subset": "流れの辞書から、指定した銘柄の流れだけを取り出す"},
#   "引数": {"streams": "名前→(group, 日, 損益, 取引数)", "syms": "銘柄の名前の並び"},
#   "戻り値": {"out": "絞った辞書(名前は '銘柄_' で始まるものだけ)"}
# }
def subset(streams: dict, syms) -> dict:
    return {k: v for k, v in streams.items() if k.split("_")[0] in syms}


# {
#   "責務": {"to_book": "流れの辞書を統合の表にする"},
#   "引数": {"streams": "名前→(group, 日, 損益, 取引数)"},
#   "戻り値": {"book": "StreamBook"}
# }
def to_book(streams: dict):
    return build_book([Stream(k, g, d, p, n) for k, (g, d, p, n) in streams.items()])


# {
#   "責務": {"per_trade_breakdown": "銘柄ごとに、1回あたりの粗利・費用・費用後を出す(1回=往復1回)"},
#   "引数": {"t": "取引の列", "case": "レバの実行名"},
#   "戻り値": {"rows": "銘柄→{trades, gross, cost, net, win_trade}(bp)"}
# }
def per_trade_breakdown(t: dict, case: str) -> dict:
    _, fee, share = ev.CASES[case]
    rows = {}
    for si, sym in enumerate(ev.SYMS):
        m = (t["fam"] == 0) & (t["sym"] == si)
        if not m.any():
            continue
        f1 = ev.FEE_LEV[sym] if fee is None else fee
        cost = 2.0 * f1 + share * ev.SPREAD[sym]
        g = t["gross"][m]
        rows[sym] = {
            "trades": int(m.sum()), "gross": float(g.mean()), "cost": float(cost),
            "net": float(g.mean() - cost), "win_trade": float((g - cost > 0).mean()),
        }  # fmt: skip
    return rows


# {
#   "責務": {"vol_bins": "日の動き(BTCの10秒変動)の3分位ごとに、日の損益系列の勝率と平均を出す"},
#   "引数": {"ew": "日ごとの損益(稼働しない日はnan)", "vol": "日ごとの動き(nan可)"},
#   "戻り値": {"rows": "低・中・高の{days, win, mean}。稼働日が無い区間はdays=0"}
# }
def vol_bins(ew: np.ndarray, vol: np.ndarray) -> list[dict]:
    ok = np.isfinite(ew) & np.isfinite(vol)
    qs = np.quantile(vol[np.isfinite(vol)], [1 / 3, 2 / 3])
    b = np.digitize(vol, qs)
    out = []
    for i, lab in enumerate(("低", "中", "高")):
        y = ew[ok & (b == i)]
        out.append(
            {"bin": lab, "days": int(len(y)), "win": float((y > 0).mean()) if len(y) else None,
             "mean": float(y.mean()) if len(y) else None}
        )  # fmt: skip
    return out


# {
#   "責務": {"window_stats": "日付の並びの損益から、最後のN日(分母N)の勝率などを出す"},
#   "引数": {"x": "日ごとの損益(取引の無い日は0)", "n": "最後のN日"},
#   "戻り値": {"m": "li.statsの辞書"}
# }
def window_stats(x: np.ndarray, n: int) -> dict:
    return li.stats(x[-n:], n)


# {
#   "責務": {"integrate_set": "ある流れの集合を、ebtopkと--metaで統合し、結果(日付つき)を返す"},
#   "引数": {"streams": "流れの辞書"},
#   "戻り値": {"out": "book, ebtopk, meta(CombinerResult)"}
# }
def integrate_set(streams: dict) -> dict:
    book = to_book(streams)
    return {
        "book": book,
        "ebtopk": run_combiner(book, POLICY),
        "meta": run_meta(book, replace(POLICY, method="select"))[0],
    }


# {
#   "責務": {"integration_report": "拡張前後の統合を、同じ日(両方が稼働した日)で等配分・単体上位と比べる"},
#   "引数": {"sets": "名前→integrate_setの結果", "n_all": "全日の分母"},
#   "戻り値": {"rep": "辞書"},
#   "補足": {"単体上位": "事後(全期間の日シャープ最大)の選びで、未来を使う上限の目安"}
# }
def integration_report(sets: dict, n_all: int) -> dict:
    lo = max(int(s["book"].days[0]) for s in sets.values())
    hi = min(int(s["book"].days[-1]) for s in sets.values())
    warm = POLICY.warmup_days
    series = {}
    for nm, s in sets.items():
        b = s["book"]
        sl = slice(lo - int(b.days[0]), hi - int(b.days[0]) + 1)
        w = np.arange(len(b.days)) >= warm
        n_act = np.maximum(b.active.sum(1), 1)
        ew_pnl = np.where(b.active.any(1), b.pnl.sum(1) / n_act, 0.0)
        sh = []
        for j in range(b.pnl.shape[1]):
            x = b.pnl[w, j][b.active[w, j]]
            sh.append(x.mean() / (x.std() + 1e-12) if len(x) >= 30 else -9.0)
        order = np.argsort(sh)[::-1]
        series[nm] = {
            "ebtopk": (s["ebtopk"].pnl[sl], s["ebtopk"].active[sl]),
            "meta": (s["meta"].pnl[sl], s["meta"].active[sl]),
            "equal": (ew_pnl[sl], b.active.any(1)[sl]),
            "top1": (b.pnl[sl, order[0]], b.active[sl, order[0]]),
            "top5": (b.pnl[sl][:, order[:5]].sum(1) / 5.0, b.active[sl][:, order[:5]].any(1)),
            "top1_name": b.names[order[0]],
        }
    ndays = hi - lo + 1
    scored = np.arange(ndays) >= warm
    rep = {"days": [lo, hi], "scored": int(scored.sum())}
    # 自分の稼働日での成績と、直近窓
    for nm in sets:
        for k in ("ebtopk", "meta"):
            p, a = series[nm][k]
            m = a & scored
            r = {"own": li.stats(p[m], n_all), "abstain": int((~a & scored).sum())}
            for w in (90, 180, 365):
                r[f"last{w}"] = window_stats(np.where(a, p, 0.0), w)
            rep[f"{nm}:{k}"] = r
        rep[f"{nm}:top1_name"] = series[nm]["top1_name"]
    # 同じ日: 全ての統合(4本)が稼働した日
    common = scored.copy()
    for nm in sets:
        for k in ("ebtopk", "meta"):
            common &= series[nm][k][1]
    rep["common_n"] = int(common.sum())
    rep["common"] = {
        f"{nm}:{k}": li.stats(series[nm][k][0][common], n_all)
        for nm in sets
        for k in ("ebtopk", "meta", "equal", "top1", "top5")
    }
    return rep


# {
#   "責務": {"cli_lines": "実際のCLIで統合し、主要な行を返す(同じ数かの確認)"},
#   "引数": {"path": "流れのCSV", "meta": "--metaを付けるか"},
#   "戻り値": {"lines": "行の配列"},
#   "補足": {"--top-k/--shrink-kはCLIに無いが、Policyの既定が5/20で同じ"}
# }
def cli_lines(path: Path, meta: bool) -> list[str]:
    cmd = [
        sys.executable, "-m", "fx_trader", "integrate", "--streams", str(path), "--method", "ebtopk",
        "--warmup", "20", "--min-active", "10", "--lookback", "120", "--halflife", "45",
    ]  # fmt: skip
    if meta:
        cmd.append("--meta")
    cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return [
        ln[:230]
        for ln in cp.stdout.splitlines()
        if ln.startswith(("[等配分]", "[統合]", "  [統合・"))
    ]


# {
#   "責務": {"ew_report": "流れの集合の等配分について、通年・直近・四半期・月・前向きを出す"},
#   "引数": {"streams": "流れの辞書", "d_lo": "先頭日", "d_hi": "末日", "last": "最終測定日"},
#   "戻り値": {"rep": "辞書"}
# }
def ew_report(streams: dict, d_lo: int, d_hi: int, last: int) -> dict:
    names, P = ev.panel_of(streams, d_lo, d_hi)
    ew = equal_weight(P)
    wf, picks = ev.walk_forward(names, P, d_lo)
    n_cal_wf = int((d_hi - d_lo + 1) - (dt.date(2025, 4, 1) - dt.date(2025, 1, 1)).days)
    return {
        "n_streams": len(names), "windows": ev.window_rows(ew, d_lo, last),
        "monthly": ev.month_rows(ew, d_lo, "month"), "quarterly": ev.month_rows(ew, d_lo, "quarter"),
        "walk_forward": {"all": win_stats(wf[np.isfinite(wf)], n_cal_wf),
                         "by_quarter": ev.month_rows(wf, d_lo, "quarter")},
        "ew": ew,
    }  # fmt: skip


def main() -> None:
    work, outdir, rep_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    t, ft = ev.load_trades(work)
    d_lo, d_hi = ev.D0, ev.D0 + ev.NCAL - 1
    last = int(ev.trading_day_of(t["exit_t"]).max())
    report = {"last_day": ev.day_to_date(last), "cases": {}}
    # 日の動き(BTCの10秒変動の二乗平均平方根)
    vol = np.full(ev.NCAL, np.nan)
    sel = ft["f_sym"] == 0
    ss, cn = np.zeros(ev.NCAL), np.zeros(ev.NCAL)
    for d, a, b in zip(ft["f_day"][sel], ft["f_sumsq"][sel], ft["f_cnt"][sel], strict=True):
        if 0 <= d - d_lo < ev.NCAL:
            ss[d - d_lo] += a
            cn[d - d_lo] += b
    vol[cn > 0] = np.sqrt(ss[cn > 0] / cn[cn > 0])
    for case in LEV_CASES:
        streams, _, _, _ = ev.build_streams(t, case)
        streams = {k: v for k, v in streams.items() if "_lev_" in k}
        ev.write_csv(streams, outdir / f"ll25_{case}_ext.csv.gz")
        rep = {"breakdown": per_trade_breakdown(t, case), "sets": {}}
        sets = {
            "before": subset(streams, BEFORE),
            "base4": subset(streams, (*BEFORE, "DOGE")),
            "after": streams,
            "added": subset(streams, ADDED),
        }
        for sym in ADDED:
            sets[sym] = subset(streams, (sym,))
        ews = {}
        for nm, s in sets.items():
            r = ew_report(s, d_lo, d_hi, last)
            ews[nm] = r.pop("ew")
            rep["sets"][nm] = r
            print(
                f"[{case} {nm}] 流れ{r['n_streams']}本 通年 {ev.fmt(r['windows'][next(iter(r['windows']))])}"
            )
            for k, m in r["windows"].items():
                print(f"   {k}: {ev.fmt(m)}")
            print(f"   前向き: {ev.fmt(r['walk_forward']['all'])}")
        rep["vol_bins"] = {nm: vol_bins(e, vol) for nm, e in ews.items()}
        # 単体(流れ)ごとの成績: SOL・DOGE
        single = {}
        for sym in ADDED:
            names, P = ev.panel_of(subset(streams, (sym,)), d_lo, d_hi)
            st = [win_stats(P[:, j][np.isfinite(P[:, j])], ev.NCAL) for j in range(len(names))]
            ok = [(n, m) for n, m in zip(names, st, strict=True) if m["days"] >= 30]
            single[sym] = {
                "n": len(ok), "n_mean_pos": int(sum(m["mean"] > 0 for _, m in ok)),
                "win_median": float(np.median([m["win"] for _, m in ok])),
                "sharpe_median": float(np.median([m["sharpe"] for _, m in ok])),
                "top": max(ok, key=lambda a: a[1]["sharpe"]),
            }  # fmt: skip
        rep["single"] = single
        # 統合(拡張前と後)
        isets = {nm: integrate_set(sets[nm]) for nm in ("before", "base4", "after")}
        rep["integration"] = integration_report(isets, ev.NCAL - POLICY.warmup_days)
        if case == "lev_sp0":
            rep["cli_after"] = {
                m: cli_lines(outdir / f"ll25_{case}_ext.csv.gz", m == "meta")
                for m in ("ebtopk", "meta")
            }
        report["cases"][case] = rep
        print(f"[{case}] 統合 {json.dumps(rep['integration']['common_n'])}日の共通")
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
