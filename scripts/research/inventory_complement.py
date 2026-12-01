# ruff: noqa: E501
# {
#   "責務": {"inventory_complement": "補い合い(先行遅行が負ける動きの小さい日に勝つ流れ)がどこにあるかを、前向きに検証する。(A)系統ごとの事後の記述(参考) (B)前日の変動の三分位ごとに、直前までの減衰つき成績で選んだ流れ・系統の翌日の勝ち負け(未来を使わない)"},
#   "補足": ["使い方: nice -n 10 python scripts/research/inventory_complement.py 作業フォルダ 出力json", "選びは第t日の判断に、t-1日までの(同じ場面の)日だけを使う。後から選んだ上位では言わない"]
# }
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import inventory_integrate as II  # noqa: E402
from fx_trader.integration.streams import build_book  # noqa: E402

HL = 60.0
MIN_PAST = 15


# {
#   "責務": {"summ": "日損益の系列の要約(日数・勝率・Wilson下限・日シャープ・平均)"},
#   "引数": {"x": "日損益(取引の無い日を含む)"},
#   "戻り値": {"d": "辞書"}
# }
def summ(x):
    x = np.asarray(x, dtype=float)
    n_all = len(x)
    x = x[x != 0]  # 建てた(損益が0でない)日だけで勝率を見る。日数の総数は n_all
    if len(x) == 0:
        return {"n": 0, "n_all": n_all}
    w = int((x > 0).sum())
    return {
        "n_all": n_all,
        "n": len(x),
        "win": round(w / len(x), 3),
        "lo": round(II.wilson_lower(w, len(x)), 3),
        "sharpe": round(float(x.mean() / (x.std() + 1e-12)), 3),
        "mean": round(float(x.mean()), 2),
    }


# {
#   "責務": {"forward_scores": "第t日の判断のための、各流れの減衰つきシャープ。t日より前の、指定の場面の日だけを使う(未来を使わない)"},
#   "引数": {"P": "(日,流れ)損益", "A": "(日,流れ)稼働", "past_mask": "(日,)使ってよい日(t未満かつ場面一致)", "t": "判断の日の添字"},
#   "戻り値": {"score": "(流れ,)。標本が足りない流れはnan"}
# }
def forward_scores(P, A, past_mask, t):
    idx = np.where(past_mask)[0]
    if len(idx) < MIN_PAST:
        return None
    w = 0.5 ** ((t - idx) / HL)
    x, a = P[idx], A[idx]
    sw = w.sum()
    m = (w[:, None] * x).sum(0) / sw
    v = (w[:, None] * (x - m) ** 2).sum(0) / sw
    s = m / np.sqrt(v + 1e-9)
    s[a.sum(0) < MIN_PAST] = np.nan
    return s


def main():
    work, outp = Path(sys.argv[1]), Path(sys.argv[2])
    allf = sorted(glob.glob(str(II.SD / "*.csv*")))
    ll0 = [f for f in allf if "/ll25_lev_sp0" in f]
    ll1 = [f for f in allf if "/ll25_lev_sp100" in f]
    others = [f for f in allf if "/ll25_" not in f and "/crypto_leadlag_multi" not in f]
    st = II.load_set(others)
    book = build_book(st)
    days = book.days
    P, A = book.pnl, book.active
    fam = np.array(
        [
            n.split("|")[0]
            + (":" + n.split("|")[1].split(":")[0] if n.split("|")[0].startswith("flow_") else "")
            for n in book.names
        ]
    )
    cd, lab, _prev = II.vol_context(work)
    pos = np.searchsorted(cd, days)
    reg = np.where(pos < len(cd), lab[np.minimum(pos, len(cd) - 1)], 1)
    rep = {"families": {}, "forward": {}}
    # 先行遅行(手数料0・スプレッド0 と 全額スプレッド)のメタ統合の日損益
    ll_res = {}
    for tag, files in (("ll0", ll0), ("ll100", ll1)):
        r, dl = II.integrate_set(II.load_set(files))
        d2 = {
            int(d): (p, a)
            for d, p, a in zip(dl["days"], dl["meta"], dl["meta_active"], strict=True)
        }
        ll_res[tag] = d2
        # 先行遅行の等配分(同じ流れ全部の平均)も、系統ごとの記述に使う
        rep[f"{tag}_meta"] = r["meta"]
    llb = build_book(II.load_set(ll0))
    ll_eq = dict(
        zip(
            llb.days.tolist(),
            (llb.pnl.sum(1) / np.maximum(llb.active.sum(1), 1)).tolist(),
            strict=True,
        )
    )
    # (A) 系統ごとの事後の記述: 先行遅行(等配分)が勝つ日・負ける日・動きの小さい日に、系統(等配分)が勝つ割合
    llx = np.array([ll_eq.get(int(d), np.nan) for d in days])
    for f in sorted(set(fam)):
        cols = np.where(fam == f)[0]
        n_act = A[:, cols].sum(1)
        eq = np.where(n_act > 0, P[:, cols].sum(1) / np.maximum(n_act, 1), np.nan)
        ok = np.isfinite(eq) & np.isfinite(llx) & (n_act > 0)
        lose, win_, low = ok & (llx <= 0), ok & (llx > 0), ok & (reg == 0)
        rep["families"][f] = {
            "streams": int(len(cols)), "days": int(ok.sum()), "win_all": round(float((eq[ok] > 0).mean()), 3) if ok.any() else None,
            "win_on_ll_lose": round(float((eq[lose] > 0).mean()), 3) if lose.any() else None, "n_ll_lose": int(lose.sum()),
            "win_on_ll_win": round(float((eq[win_] > 0).mean()), 3) if win_.any() else None,
            "win_on_lowvol": round(float((eq[low] > 0).mean()), 3) if low.any() else None, "n_lowvol": int(low.sum()),
            "corr_ll": round(float(np.corrcoef(eq[ok], llx[ok])[0, 1]), 3) if ok.sum() > 20 else None,
        }  # fmt: skip
    # (B) 前向き: 場面ごとに、同じ場面の過去の日だけで選んだ上位k本(流れ)の翌日の損益
    K = 5
    sel_series = {
        r: {"cond": [], "uncond": [], "random": [], "ll0": [], "ll100": [], "day": []}
        for r in (0, 1, 2)
    }
    sel_hist = {}  # 低変動日に選ばれた流れ -> その翌日の損益の一覧(前向き)
    fam_fwd = {}
    rng = np.random.default_rng(0)
    for t in range(len(days)):
        r = reg[t]
        past_all = np.arange(len(days)) < t
        s_c = forward_scores(P, A, past_all & (reg == r), t)
        s_u = forward_scores(P, A, past_all, t)
        if s_c is None or s_u is None:
            continue
        okc, oku = np.isfinite(s_c), np.isfinite(s_u)
        if okc.sum() < K or oku.sum() < K:
            continue
        top_c = np.argsort(np.where(okc, s_c, -9))[::-1][:K]
        top_u = np.argsort(np.where(oku, s_u, -9))[::-1][:K]
        rnd = rng.choice(np.where(okc)[0], K, replace=False)
        sr = sel_series[r]
        sr["cond"].append(P[t, top_c].mean())
        if r == 0:
            for j in top_c:
                sel_hist.setdefault(book.names[j], []).append(P[t, j])
        sr["uncond"].append(P[t, top_u].mean())
        sr["random"].append(P[t, rnd].mean())
        sr["ll0"].append(ll_res["ll0"].get(int(days[t]), (0.0, False))[0])
        sr["ll100"].append(ll_res["ll100"].get(int(days[t]), (0.0, False))[0])
        sr["day"].append(int(days[t]))
        # 系統ごと: 場面で選んだその系統の最良1本が翌日勝つか(系統の中での前向き選び)
        for f in set(fam):
            cols = np.where(fam == f)[0]
            sc = s_c[cols]
            if np.isfinite(sc).any():
                j = cols[int(np.nanargmax(sc))]
                fam_fwd.setdefault((r, f), []).append(P[t, j])
    names_r = {0: "前日の変動が低い", 1: "中", 2: "高"}
    for r in (0, 1, 2):
        sr = sel_series[r]
        rep["forward"][names_r[r]] = {k: summ(v) for k, v in sr.items() if k != "day"}
        ll_lose = np.array(sr["ll0"]) <= 0
        cond = np.array(sr["cond"])
        rep["forward"][names_r[r]]["ll0が負ける日にcondが勝つ割合"] = {
            "n": int(ll_lose.sum()),
            "win": round(float((cond[ll_lose & (cond != 0)] > 0).mean()), 3)
            if (ll_lose & (cond != 0)).any()
            else None,
            "n_active": int((ll_lose & (cond != 0)).sum()),
        }
        ll_lose1 = np.array(sr["ll100"]) <= 0
        rep["forward"][names_r[r]]["ll100が負ける日にcondが勝つ割合"] = {
            "n": int(ll_lose1.sum()),
            "win": round(float((cond[ll_lose1 & (cond != 0)] > 0).mean()), 3)
            if (ll_lose1 & (cond != 0)).any()
            else None,
            "n_active": int((ll_lose1 & (cond != 0)).sum()),
        }
    rep["family_forward_lowvol"] = {f: summ(v) for (r, f), v in sorted(fam_fwd.items()) if r == 0}
    rep["family_forward_all_regimes"] = {}
    for f in sorted(set(fam)):
        v = [x for (r, ff), xs in fam_fwd.items() if ff == f for x in xs]
        rep["family_forward_all_regimes"][f] = summ(v)
    rep["selected_lowvol"] = {
        k: summ(v) | {"times": len(v)}
        for k, v in sorted(sel_hist.items(), key=lambda kv: -len(kv[1]))[:15]
    }
    fam_cnt = {}
    for k, v in sel_hist.items():
        fam_cnt[
            k.split("|")[0] + (":" + k.split("|")[1].split(":")[0] if k.startswith("flow_") else "")
        ] = fam_cnt.get(
            k.split("|")[0]
            + (":" + k.split("|")[1].split(":")[0] if k.startswith("flow_") else ""),
            0,
        ) + len(v)
    rep["selected_lowvol_by_family"] = dict(sorted(fam_cnt.items(), key=lambda kv: -kv[1])[:12])
    outp.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(rep["forward"], ensure_ascii=False, indent=1))
    print("--- 系統の事後の記述")
    for f, v in rep["families"].items():
        print(f, v)
    print("--- 系統ごとの前向き選び(低変動日)")
    for f, v in rep["family_forward_lowvol"].items():
        print(f, v)


if __name__ == "__main__":
    main()
