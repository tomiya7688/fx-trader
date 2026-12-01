# 通年の先行遅行(1秒集計)の集計: ll25_run.py の取引に費用の仮定を掛け、流れのCSV・月別・直近・前向き・統合・崩れの分析を出す
# 使い方: python ll25_eval.py 作業フォルダ 出力フォルダ(results/streams) [報告JSON]
# 費用の仮定ごとに別の実行にする(混ぜて選ばない): レバ sp0/sp50/sp100(スプレッド0/半額/全額)、現物 fee0(旧仮定の再現)/fee5(実手数料)
import csv
import datetime as dt
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.strategies.leadlag_ticks1s import (
    apply_cost,
    daily_pnl,
    equal_weight,
    trading_day_of,
    win_stats,
)

SYMS = ["BTC", "ETH", "XRP", "SOL", "DOGE"]
KINDS = ["jump", "flow"]
SIDES = ["both", "up", "dn"]
FEE_LEV = {"BTC": 0.0, "ETH": 0.0, "XRP": 0.0, "SOL": 3.0, "DOGE": 3.0}  # 片道bp(公式API)
SPREAD = {
    "BTC": 2.7,
    "ETH": 5.7,
    "XRP": 4.1,
    "SOL": 5.1,
    "DOGE": 2.1,
}  # 往復ではなく1回ぶんの中央値bp(ticker実測)
# 実行(別々に出す): 名前 -> (対象, 片道手数料, スプレッドを引く割合)
CASES = {
    "lev_sp0": ("lev", None, 0.0),
    "lev_sp50": ("lev", None, 0.5),
    "lev_sp100": ("lev", None, 1.0),
    "spot_fee0": ("spot", 0.0, 0.0),
    "spot_fee5": ("spot", 5.0, 0.0),
}
D0 = (dt.date(2025, 1, 1) - dt.date(1970, 1, 1)).days
NCAL = 365
MONTH_NAMES = [f"2025-{m:02d}" for m in range(1, 13)]


def day_to_date(d: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=int(d))).isoformat()


# {
#   "責務": {"load_trades": "作業フォルダの月ごとのnpzを連結する"},
#   "引数": {"work": "作業フォルダ"},
#   "戻り値": {"t": "取引の列の辞書", "f": "日の特徴の辞書"}
# }
def load_trades(work: Path):
    tr, ft = {}, {}
    for m in MONTH_NAMES:
        f = work / f"{m}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        for k in z.files:
            (ft if k.startswith("f_") else tr).setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in tr.items()}, {
        k: np.concatenate(v) for k, v in ft.items()
    }


# {
#   "責務": {"build_streams": "ある費用の仮定で、流れごとの日損益(日、損益、取引数)を作る"},
#   "引数": {"t": "取引の列", "case": "実行の名前"},
#   "戻り値": {"streams": "名前→(group, 日の配列, 損益, 取引数)", "net": "取引ごとの費用後の損益(マスクつき全体)", "mask": "この実行に含まれる取引のブール配列"}
# }
def build_streams(t: dict, case: str):
    venue, fee, share = CASES[case]
    fam = 0 if venue == "lev" else 1
    mask = t["fam"] == fam
    net = np.zeros(len(t["gross"]))
    for si, sym in enumerate(SYMS):
        m = mask & (t["sym"] == si)
        f1 = FEE_LEV[sym] if fee is None else fee
        net[m] = apply_cost(t["gross"][m], f1, SPREAD[sym], share)
    day = trading_day_of(t["exit_t"])
    out = {}
    for si, sym in enumerate(SYMS):
        for ki, kind in enumerate(KINDS):
            for sd, side in enumerate(SIDES):
                for lag in (1, 2, 3):
                    m = (
                        mask
                        & (t["sym"] == si)
                        & (t["kind"] == ki)
                        & (t["side"] == sd)
                        & (t["lag"] == lag)
                    )
                    if not m.any():
                        continue
                    d, p, n = daily_pnl(day[m], net[m])
                    name = f"{sym}_{venue}_{kind}_{side}_l{lag}_w10_s3_h30"
                    out[name] = (f"{sym}_{venue}_bn", d, p, n)
    return out, net, mask, day


def write_csv(streams: dict, path: Path) -> None:
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["day", "stream", "group", "pnl_bp", "trades"])
        for name, (grp, d, p, n) in streams.items():
            for a, b, c in zip(d, p, n, strict=True):
                w.writerow([int(a), name, grp, f"{b:.6f}", int(c)])


def panel_of(streams: dict, d_lo: int, d_hi: int):
    names = list(streams)
    P = np.full((d_hi - d_lo + 1, len(names)), np.nan)
    for j, nm in enumerate(names):
        _, d, p, _ = streams[nm]
        ok = (d >= d_lo) & (d <= d_hi)
        P[d[ok] - d_lo, j] = p[ok]
    return names, P


def fmt(m: dict) -> str:
    if not m.get("days"):
        return "稼働なし"
    s = (
        f"稼働{m['days']}日 日勝率{m['win'] * 100:.1f}%(下限{m['lo'] * 100:.1f}%) "
        f"シャープ{m['sharpe']:+.2f} 平均{m['mean']:+.1f}bp 最悪{m['worst']:+.0f}bp"
    )
    if "cal_win" in m:
        s += f" | 全日分母 勝率{m['cal_win'] * 100:.1f}%(下限{m['cal_lo'] * 100:.1f}%)"
    return s


def window_rows(ew: np.ndarray, d_lo: int, last: int) -> dict:
    rows = {}
    x = ew[np.isfinite(ew)]
    rows["通年(2025-01-01〜12-31、分母365)"] = win_stats(x, NCAL)
    for w in (365, 180, 90):
        lo = last - w + 1
        seg = ew[max(lo - d_lo, 0) : last - d_lo + 1]
        rows[f"直近{w}日(最終測定日まで、分母{w})"] = win_stats(seg[np.isfinite(seg)], w)
    return rows


def month_rows(ew: np.ndarray, d_lo: int, by: str = "month") -> dict:
    days = np.arange(d_lo, d_lo + len(ew))
    dates = [dt.date(1970, 1, 1) + dt.timedelta(days=int(d)) for d in days]
    rows = {}
    for dte, v in zip(dates, ew, strict=True):
        key = (
            f"{dte.year}-{dte.month:02d}"
            if by == "month"
            else f"{dte.year}Q{(dte.month - 1) // 3 + 1}"
        )
        r = rows.setdefault(key, [0, []])
        r[0] += 1
        if np.isfinite(v):
            r[1].append(v)
    return {k: win_stats(np.array(v[1]), v[0]) for k, v in rows.items()}


# {
#   "責務": {"walk_forward": "四半期ごとに、直前の四半期だけで銘柄×型の中の(向き,遅れ)を日シャープで選び、その四半期に当てた等配分の日損益を返す"},
#   "引数": {"names": "流れの名前", "P": "日×流れの損益(nan=稼働なし)", "d_lo": "最初の日の番号", "min_days": "選ぶのに要る稼働日数"},
#   "戻り値": {"wf": "日ごとの前向きの等配分の損益(第1四半期はnan)", "picks": "四半期→選んだ流れの名前"}
# }
def walk_forward(names, P, d_lo, min_days=20):
    days = np.arange(d_lo, d_lo + P.shape[0])
    q = np.array([(dt.date(1970, 1, 1) + dt.timedelta(days=int(d))).month for d in days])
    q = (q - 1) // 3
    wf = np.full(P.shape[0], np.nan)
    picks = {}
    groups = {}
    for j, nm in enumerate(names):
        sym, _, kind = nm.split("_")[:3]
        groups.setdefault((sym, kind), []).append(j)
    for qi in (1, 2, 3):
        prev = q == qi - 1
        sel = []
        for js in groups.values():
            best, bs = None, -1e9
            for j in js:
                x = P[prev, j]
                x = x[np.isfinite(x)]
                if len(x) < min_days or x.std() == 0:
                    continue
                s = x.mean() / x.std()
                if s > bs:
                    best, bs = j, s
            if best is not None:
                sel.append(best)
        cur = q == qi
        if sel:
            wf[cur] = equal_weight(P[cur][:, sel])
        picks[f"Q{qi + 1}"] = [names[j] for j in sel]
    return wf, picks


def main() -> None:
    work, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    rep_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    t, ft = load_trades(work)
    d_lo, d_hi = D0, D0 + NCAL - 1
    last = int(trading_day_of(t["exit_t"]).max())
    report = {"last_day": day_to_date(last), "cases": {}}
    print(f"最終測定日 {day_to_date(last)}、取引{len(t['gross'])}件")
    all_streams = {}
    for case in CASES:
        streams, net, mask, day = build_streams(t, case)
        all_streams[case] = streams
        outdir.mkdir(parents=True, exist_ok=True)
        write_csv(streams, outdir / f"ll25_{case}.csv.gz")
        names, P = panel_of(streams, d_lo, d_hi)
        ew = equal_weight(P)
        rep = {"n_streams": len(names), "n_trades": int(mask.sum())}
        print(f"\n===== {case} 流れ{len(names)}本 取引{int(mask.sum())}件 =====")
        rep["windows"] = window_rows(ew, d_lo, last)
        for k, m in rep["windows"].items():
            print(f"[等配分 {k}] {fmt(m)}")
        # 単体
        st = []
        for j, nm in enumerate(names):
            x = P[:, j][np.isfinite(P[:, j])]
            if len(x) >= 30:
                st.append((nm, win_stats(x, NCAL)))
        if st:
            wr = np.array([m["win"] for _, m in st])
            sh = np.array([m["sharpe"] for _, m in st])
            top = max(st, key=lambda a: a[1]["sharpe"])
            rep["single"] = {
                "n": len(st), "win_median": float(np.median(wr)), "sharpe_median": float(np.median(sh)),
                "n_mean_pos": int(sum(m["mean"] > 0 for _, m in st)), "top": top[0], "top_stats": top[1],
            }  # fmt: skip
            print(
                f"[単体 {len(st)}本] 日勝率の中央値{np.median(wr) * 100:.1f}% シャープ中央値{np.median(sh):+.2f} "
                f"平均が正の流れ{rep['single']['n_mean_pos']}本 / 最高シャープ {top[0]}: {fmt(top[1])}"
            )
        rep["monthly"] = month_rows(ew, d_lo, "month")
        rep["quarterly"] = month_rows(ew, d_lo, "quarter")
        for k in ("monthly", "quarterly"):
            for key, m in rep[k].items():
                print(f"  [{key}] {fmt(m)}")
        wf, picks = walk_forward(names, P, d_lo)
        rep["walk_forward"] = {"by_quarter": month_rows(wf, d_lo, "quarter")}
        # 前向きの全日分母は、Q2〜Q4の暦の日数(欠けを含む)
        n_cal_wf = int((d_hi - d_lo + 1) - (dt.date(2025, 4, 1) - dt.date(2025, 1, 1)).days)
        rep["walk_forward"]["all"] = win_stats(wf[np.isfinite(wf)], n_cal_wf)
        print(
            f"[前向き Q2〜Q4(直前四半期の日シャープで銘柄×型ごとに選ぶ)] {fmt(rep['walk_forward']['all'])}"
        )
        rep["picks"] = picks
        report["cases"][case] = rep
        np.save(work / f"ew_{case}.npy", ew)

    report["feat"] = analyze_collapse(t, ft, all_streams, d_lo, d_hi, report)
    reproduce(all_streams, d_lo, d_hi, report)
    if rep_path:
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))


# {
#   "責務": {"analyze_collapse": "崩れる日の原因を、ボラ・時間帯・流動性で調べる(レバの各実行)"},
#   "引数": {"t": "取引", "ft": "日の特徴", "all_streams": "実行ごとの流れ", "d_lo": "先頭日", "d_hi": "末日", "report": "報告(書き足す)"},
#   "副作用": {"標準出力": "3分位ごとの負け日の割合と、時間帯ごとの1回の平均損益を出す"}
# }
def analyze_collapse(t, ft, all_streams, d_lo, d_hi, report):
    n = d_hi - d_lo + 1
    vol, gn, bn = np.full(n, np.nan), np.zeros(n), np.zeros(n)
    sel = ft["f_sym"] == 0  # BTC
    d = ft["f_day"][sel].astype(int)
    ss, cn = np.zeros(n), np.zeros(n)
    for dd, a, b, c, e in zip(
        d, ft["f_sumsq"][sel], ft["f_cnt"][sel], ft["f_gmo_n"][sel], ft["f_bn_n"][sel], strict=True
    ):
        if 0 <= dd - d_lo < n:
            ss[dd - d_lo] += a
            cn[dd - d_lo] += b
            gn[dd - d_lo] += c
            bn[dd - d_lo] += e
    ok = cn > 0
    vol[ok] = np.sqrt(ss[ok] / cn[ok])  # 10秒の動きの二乗平均平方根(bp)
    res = {}
    for case in ("lev_sp0", "lev_sp50", "lev_sp100"):
        names, P = panel_of(all_streams[case], d_lo, d_hi)
        ew = equal_weight(P)
        m = np.isfinite(ew) & ok & (gn > 0)
        r = {}
        for lab, f in (
            ("BTC 10秒変動(bp)", vol),
            ("GMO BTC_JPY 約定数/日", gn),
            ("Binance BTCUSDT 約定数/日", bn),
        ):
            x, y = f[m], ew[m]
            qs = np.quantile(x, [1 / 3, 2 / 3])
            bins = np.digitize(x, qs)
            rows = []
            for b in range(3):
                yy = y[bins == b]
                rows.append(
                    {"bin": ["低", "中", "高"][b], "days": int(len(yy)), "lose": float((yy <= 0).mean()),
                     "mean": float(yy.mean()), "feat_med": float(np.median(x[bins == b]))}
                )  # fmt: skip
            r[lab] = rows
            print(
                f"[{case}] {lab}の3分位ごと: "
                + " / ".join(
                    f"{a['bin']}(中央{a['feat_med']:.3g}) {a['days']}日 負け日{a['lose'] * 100:.0f}% 平均{a['mean']:+.0f}bp"
                    for a in rows
                )
            )
        # 時間帯(日本時間、4時間ごと): 取引ごとの費用後の平均
        venue, fee, share = CASES[case]
        mk = t["fam"] == 0
        net = np.zeros(len(t["gross"]))
        for si, sym in enumerate(SYMS):
            mm = mk & (t["sym"] == si)
            net[mm] = apply_cost(t["gross"][mm], FEE_LEV[sym], SPREAD[sym], share)
        hr = ((t["sig_t"] + 9 * 3600) // 3600) % 24
        hb = hr // 4
        rows = []
        for b in range(6):
            mm = mk & (hb == b)
            rows.append({"hours": f"{b * 4}-{b * 4 + 4}時", "trades": int(mm.sum()), "mean_bp": float(net[mm].mean()) if mm.any() else None,
                         "win_trade": float((net[mm] > 0).mean()) if mm.any() else None})  # fmt: skip
        r["hour"] = rows
        print(
            f"[{case}] 時間帯(日本時間)別の取引: "
            + " / ".join(
                f"{a['hours']} {a['trades']}件 平均{a['mean_bp']:+.1f}bp"
                for a in rows
                if a["trades"]
            )
        )
        # 負け日と勝ち日の銘柄別の平均
        res[case] = r
    return res


# {
#   "責務": {"reproduce": "前の結果(旧キャッシュのBTC流れ)と、1秒集計の現物の再現を、同じ日で突き合わせる"},
#   "引数": {"all_streams": "実行ごとの流れ", "d_lo": "先頭日", "d_hi": "末日", "report": "報告(書き足す)"},
#   "副作用": {"標準出力": "日損益の相関と平均の差、旧と同じ月(6〜9月)の現物fee0の等配分"}
# }
def reproduce(all_streams, d_lo, d_hi, report):
    old = Path("results/streams/crypto_leadlag_multi_fee0.csv.gz")
    out = {}
    if old.exists():
        with gzip.open(old, "rt") as f:
            rd = csv.DictReader(f)
            rows = {}
            for r in rd:
                if r["stream"] in (
                    "BTC_jump_bn_spot_w10_s3_l1_h30",
                    "BTC_jump_bn_spot_w10_s3_l3_h30",
                ):
                    rows.setdefault(r["stream"], {})[int(r["day"])] = (
                        float(r["pnl_bp"]),
                        int(r["trades"]),
                    )
        for lag in (1, 3):
            o = rows.get(f"BTC_jump_bn_spot_w10_s3_l{lag}_h30", {})
            for case, key in (
                ("spot_fee0", f"BTC_spot_jump_both_l{lag}_w10_s3_h30"),
                ("lev_sp0", f"BTC_lev_jump_both_l{lag}_w10_s3_h30"),
            ):
                s = all_streams[case].get(key)
                if not s or not o:
                    continue
                _, d, p, n = s
                mine = {int(a): (b, c) for a, b, c in zip(d, p, n, strict=True)}
                com = sorted(set(o) & set(mine))
                if len(com) < 5:
                    continue
                a = np.array([o[x][0] for x in com])
                b = np.array([mine[x][0] for x in com])
                ta = np.array([o[x][1] for x in com]).sum()
                tb = np.array([mine[x][1] for x in com]).sum()
                r = float(np.corrcoef(a, b)[0, 1])
                out[f"l{lag}_{case}"] = {"days": len(com), "corr": r, "old_trades": int(ta), "new_trades": int(tb),
                                          "old_per_trade": float(a.sum() / ta), "new_per_trade": float(b.sum() / max(tb, 1)),
                                          "old_day_win": float((a > 0).mean()), "new_day_win": float((b > 0).mean())}  # fmt: skip
                print(
                    f"[再現 遅れ{lag} 旧BTC流れ vs 新{case}] 共通{len(com)}日 日損益の相関{r:.2f} 取引数 旧{ta}/新{tb} 1回の平均 旧{a.sum() / ta:+.1f}/新{b.sum() / max(tb, 1):+.1f}bp 日勝率 旧{(a > 0).mean() * 100:.0f}%/新{(b > 0).mean() * 100:.0f}%"
                )
    report["reproduce"] = out


if __name__ == "__main__":
    main()
