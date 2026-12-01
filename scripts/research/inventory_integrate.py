# ruff: noqa: E501
# {
#   "責務": {"inventory_integrate": "棚卸し後の全流れを、先行遅行のみ・他のみ・全部の集合で、同じ方針(暖機20・稼働10・直近60・半減期20)のメタ統合に入れ、同じ日の等配分・未来を使わない単体追従(top1・top5)と並べる。前日の変動の三分位を場面として渡した版も測る"},
#   "補足": ["使い方: nice -n 10 python scripts/research/inventory_integrate.py 作業フォルダ 出力json [集合名...]", "対象日は2025-01-01〜2025-12-01(取引日20089〜20423)。流れ名はファイル名を前置して重複を避ける"]
# }
import glob
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from fx_trader.engine.retests import wilson_lower
from fx_trader.integration.combiner import Policy, run_combiner, run_meta
from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.streams import Stream, build_book, load_streams, with_context

D0, D1 = 20089, 20423
SD = Path("/home/user/fx-trader/results/streams")
NCAL = D1 - D0 + 1
# 方式mv(平均分散)は300本で275秒かかり(日ごとの逆行列計算)、約1900本では現実的でないため、メタの候補から外す(全集合で同じにそろえる)
METHODS = ("equal", "topk", "select", "ewma", "hedge", "ctx", "multi", "adaptive", "ep")


# {
#   "責務": {"load_set": "ファイルの一覧から、窓内に切った流れを読む(名前にファイル名を前置)"},
#   "引数": {"files": "パスの一覧"},
#   "戻り値": {"streams": "Streamの一覧"}
# }
def load_set(files):
    out = []
    for f in files:
        tag = Path(f).name.split(".")[0]
        for s in load_streams(Path(f)):
            m = (s.days >= D0) & (s.days <= D1)
            if m.sum() == 0:
                continue
            out.append(Stream(f"{tag}|{s.name}", s.group, s.days[m], s.pnl_bp[m], s.trades[m]))
    return out


# {
#   "責務": {"stats": "日損益の系列の指標(稼働日の勝率と下限、日シャープ、平均、最悪、全日分母の勝率と下限)"},
#   "引数": {"x": "日損益", "act": "稼働の印", "n_all": "全日の分母"},
#   "戻り値": {"m": "辞書"}
# }
def stats(x, act, n_all):
    m = daily_metrics(x, act)
    if m["days"] == 0:
        return {"days": 0}
    w = int((np.asarray(x)[np.asarray(act)] > 0).sum())
    return {"days": m["days"], "win": m["win_rate"], "lo": m["win_low"], "sharpe": m["sharpe"], "mean": m["mean_bp"], "worst": m["worst_bp"],
            "cal_win": w / n_all, "cal_lo": max(wilson_lower(w, n_all), 0.0)}  # fmt: skip


# {
#   "責務": {"integrate_set": "1つの集合を統合し、同じ日(統合が稼働した日)の等配分・top1・top5と比べる"},
#   "引数": {"streams": "Streamの一覧", "ctx": "(日の番号, 場面)かNone"},
#   "戻り値": {"res": "辞書。daily=統合の日損益配列(日の番号つき)も返す"}
# }
def integrate_set(streams, ctx=None):
    book = build_book(streams)
    if ctx is not None:
        book = with_context(book, ctx[0], ctx[1])
    pol = Policy(lookback_days=60, min_active=10, warmup_days=20, halflife_days=20)
    meta = run_meta(book, pol, methods=METHODS)[0]
    tk5 = run_combiner(book, replace(pol, method="topk", top_k=5))
    tk1 = run_combiner(book, replace(pol, method="topk", top_k=1))
    warm = np.arange(len(book.days)) >= pol.warmup_days
    s = meta.active & warm
    n_act = np.maximum(book.active.sum(1), 1)
    eq = np.where(book.active.any(1), book.pnl.sum(1) / n_act, 0.0)
    n_all = NCAL - pol.warmup_days
    r = {
        "n_streams": len(book.names), "days_scored": int(warm.sum()), "meta_active": int(s.sum()),
        "meta": stats(meta.pnl[s], meta.active[s], n_all),
        "same_days": {
            "equal": stats(eq[s], eq[s] != 0, n_all),
            "topk5": stats(tk5.pnl[s], tk5.pnl[s] != 0, n_all),
            "top1": stats(tk1.pnl[s], tk1.pnl[s] != 0, n_all),
        },
        "topk5_own_days": stats(tk5.pnl[warm & tk5.active], tk5.active[warm & tk5.active], n_all),
    }  # fmt: skip
    return r, {
        "days": book.days,
        "meta": meta.pnl,
        "meta_active": s,
        "eq": eq,
        "tk5": tk5.pnl,
        "tk1": tk1.pnl,
    }


# {
#   "責務": {"vol_context": "前日の暗号資産(BTC)の実現変動の三分位(直前250日の分位、未来を使わない)を、取引日ごとの場面にする"},
#   "引数": {"work": "作業フォルダ(panel.npzがある)"},
#   "戻り値": {"days": "取引日", "label": "0=低・1=中・2=高", "vol": "前日の実現変動"}
# }
def vol_context(work):
    import pandas as pd

    z = np.load(Path(work) / "panel.npz", allow_pickle=True)
    ts, ent = z["ts"], z["ent"].item()["BTC"]
    lr = np.diff(np.log(ent), prepend=np.nan)
    day = (ts + 2 * 3_600_000) // 86_400_000
    v = pd.Series(lr**2).groupby(day).sum(min_count=12)
    v = np.sqrt(v)
    prev = v.shift(1)  # 取引日nの場面は、n-1日の変動(n日の始まりまでに分かる)
    q1 = prev.shift(1).rolling(250, min_periods=60).quantile(1 / 3)
    q2 = prev.shift(1).rolling(250, min_periods=60).quantile(2 / 3)
    lab = np.where(prev <= q1, 0, np.where(prev <= q2, 1, 2))
    lab = np.where(q1.isna() | prev.isna(), 1, lab)
    return v.index.to_numpy(), lab.astype(int), prev.to_numpy()


def main():
    work, outp = Path(sys.argv[1]), Path(sys.argv[2])
    want = sys.argv[3:] or [
        "ll",
        "ll0",
        "other_old",
        "other_new",
        "other_all",
        "all",
        "all_ctx",
        "all0",
        "all0_ctx",
    ]
    allf = sorted(glob.glob(str(SD / "*.csv*")))
    ll = [f for f in allf if "/ll25_lev_sp100" in f]
    ll0 = [f for f in allf if "/ll25_lev_sp0" in f]
    excl = ("/ll25_", "/crypto_leadlag_multi")
    old = [f for f in allf if not any(e in f for e in excl) and "/flow_" not in f]
    new = [f for f in allf if "/flow_" in f]
    sets = {
        "ll": ll,
        "ll0": ll0,
        "other_old": old,
        "other_new": new,
        "other_all": old + new,
        "all": ll + old + new,
        "all_ctx": ll + old + new,
        "all0": ll0 + old + new,
        "all0_ctx": ll0 + old + new,
    }
    ctxd = vol_context(work)
    rep, daily = {}, {}
    for name in want:
        st = load_set(sets[name])
        r, dl = integrate_set(st, (ctxd[0], ctxd[1]) if name.endswith("_ctx") else None)
        rep[name] = r
        daily[name] = dl
        print(
            f"== {name} 流れ{r['n_streams']} 統合稼働{r['meta_active']}日: {r['meta']}", flush=True
        )
        for k, v in r["same_days"].items():
            print(f"   同じ日 {k}: {v}", flush=True)
        outp.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float))
    np.savez(
        outp.with_suffix(".npz"),
        **{f"{k}__{kk}": vv for k, d in daily.items() for kk, vv in d.items()},
    )


if __name__ == "__main__":
    main()
