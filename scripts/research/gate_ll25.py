# {
#   "責務": {
#     "gate_ll25": "通年の先行遅行72本に、前日までの特徴(前日の変動・約定数・曜日・月・直近勝敗・BTCの荒さ)から、場面つき・較正済みの期待損益を予測し、重みを決めて、場面なしの統合と同じ日で比べる"
#   },
#   "補足": [
#     "使い方: .venv/bin/python scripts/research/gate_ll25.py [流れCSV] [出力JSON]  (Python 3.14。nice -n 10 OMP_NUM_THREADS=1)",
#     "特徴は第t日より前だけ(ticks1s/gmo_*_JPY の前日の集計)。予測は時間減衰・21日ごとの再学習、等温回帰で較正",
#     "比べる: 場面つき(ctxpred)、場面なしのメタ統合(eta3・eta20)、ewma、等配分、直近で選ぶ単体上位(top1・top5)、場面つきを腕に加えたメタ"
#   ]
# }
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from fx_trader.integration.combiner import Policy, _finish, run_combiner, run_meta
from fx_trader.integration.gate_factory import ctxpred_weights, integration_row, meta_with
from fx_trader.integration.gating import (
    calendar_features,
    book_features,
    calibration_table,
    own_features,
    pooled_expected,
)
from fx_trader.integration.streams import build_book, load_streams

ROOT = Path(__file__).resolve().parents[2]
SYMS = {"BTC": "gmo_BTC_JPY", "ETH": "gmo_ETH_JPY", "XRP": "gmo_XRP_JPY", "DOGE": "gmo_DOGE_JPY"}


# {
#   "責務": {"tick_daily": "ticks1s(月ごとのnpz)から、取引日(日本時間7:00境)ごとの約定数・1分の収益の標準偏差・値幅・収益・売買の偏りを集計する"},
#   "引数": {"folder": "ticks1s/銘柄のフォルダ", "days": "取引日の番号(連続)"},
#   "戻り値": {"f": "dict: 名前→日の配列(その日の値。欠けはNaN)"}
# }
def tick_daily(folder: Path, days):
    g = int(days[0])
    names = ("n", "rv", "rng", "ret", "imb")
    out = {k: np.full(len(days), np.nan) for k in names}
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        t = z["t"]
        px = np.where(np.isnan(z["buy_last"]), z["sell_last"], z["buy_last"])
        idx = np.where(np.isnan(px), 0, np.arange(len(px)))
        np.maximum.accumulate(idx, out=idx)
        px = px[idx]
        cnt = z["buy_n"] + z["sell_n"]
        bq, sq = z["buy_qty"], z["sell_qty"]
        d = (t + 7200) // 86400
        for dd in np.unique(d):
            pos = int(dd) - g
            if pos < 0 or pos >= len(days):
                continue
            m = d == dd
            p = px[m]
            p = p[~np.isnan(p)]
            if len(p) < 600:
                continue
            q = p[::60]
            r = np.diff(np.log(q))
            out["n"][pos] = float(cnt[m].sum())
            out["rv"][pos] = float(r.std())
            out["rng"][pos] = float((p.max() - p.min()) / p.mean())
            out["ret"][pos] = float(np.log(p[-1] / p[0]))
            tot = bq[m].sum() + sq[m].sum()
            out["imb"][pos] = float((bq[m].sum() - sq[m].sum()) / tot) if tot > 0 else 0.0
    return out


# {
#   "責務": {"tick_features": "tick_dailyの結果を、前日までの特徴(直近20日平均に対する比、前日の収益÷変動、売買の偏り)にする。第t日の行は第t-1日の値"},
#   "引数": {"f": "tick_daily", "": ""}, "戻り値": {"X": "日×5"}
# }
def tick_features(f):
    def ratio(x, w=20):
        x = np.nan_to_num(x, nan=np.nanmean(x))
        c = np.concatenate([[0.0], np.cumsum(x)])
        t = np.arange(len(x))
        lo = np.maximum(t - w, 0)
        mean = (c[t + 1] - c[lo]) / (t + 1 - lo)
        # 当日を含まない直近(前日まで)の平均に対する、前日の値の比
        return x / (mean + 1e-12)

    n = np.log(ratio(f["n"]) + 1e-6)
    rv = np.log(ratio(f["rv"]) + 1e-6)
    rg = np.log(ratio(f["rng"]) + 1e-6)
    ret = np.nan_to_num(f["ret"]) / (np.nan_to_num(f["rv"], nan=1e-3) * np.sqrt(1440) + 1e-9)
    X = np.column_stack([n, rv, rg, ret, np.nan_to_num(f["imb"])])
    return np.vstack([np.zeros((1, 5)), X[:-1]])


# {
#   "責務": {"build_features": "流れごとの特徴行列(日×特徴)を作る。流れ自身の成績(大きさに依らない形)、同群、前日の約定数、銘柄の前日の集計、BTCの荒さ、カレンダー、全流れの平均"},
#   "引数": {"book": "表", "ticks": "{銘柄: tick_features}", "ntr": "日×流れの約定数"},
#   "戻り値": {"Xs": "流れごとの行列", "names": "特徴名"}
# }
def build_features(book, ticks):
    cal = calendar_features(book.days)
    shared, gm = book_features(book.pnl, book.active, book.groups)
    btc = ticks["BTC"]
    Xs = []
    for j, name in enumerate(book.names):
        sym = name.split("_")[0]
        o = own_features(book.pnl[:, j], book.active[:, j])
        sd = o[:, 6] + 1e-9
        own = np.column_stack(
            [o[:, 0] / sd, o[:, 1] / sd, o[:, 2] / sd, o[:, 3], o[:, 4], o[:, 5] / sd,
             o[:, 7], o[:, 8], o[:, 9], o[:, 10], o[:, 11], gm[:, j] / sd]
        )  # fmt: skip
        oh = np.array([[float(sym == s) for s in SYMS]] * len(book.days))
        Xs.append(np.column_stack([own, ticks[sym], btc[:, [1, 2]], oh, cal, shared]))
    return Xs


# {
#   "責務": {"row_of": "統合の結果から、指定の日だけの成績を出す(稼働日と全日の両方)"},
#   "引数": {"res": "CombinerResult", "keep": "日の真偽"}, "戻り値": {"row": "dict"}
# }
def row_of(res, keep):
    r = integration_row(res, keep)
    return {k: v for k, v in r.items()}


# {
#   "責務": {"static_result": "重みの行列(日×流れ)から評価モード込みの結果を作る"},
#   "引数": {"book": "表", "W": "重み", "policy": "方針"}, "戻り値": {"res": "CombinerResult"}
# }
def static_result(book, W, policy):
    return _finish(book, W, policy)


# {
#   "責務": {"trailing_topk": "直近の日シャープ(減衰つき)が上位k本の流れを等配分する、未来を使わない単体追従"},
#   "引数": {"book": "表", "k": "本数", "policy": "方針"}, "戻り値": {"W": "日×流れの重み"}
# }
def trailing_topk(book, k, policy):
    from fx_trader.integration.weighting import decay_weights

    t_n, n = book.pnl.shape
    W = np.zeros((t_n, n))
    for t in range(policy.warmup_days, t_n):
        lo = max(0, t - policy.lookback_days)
        x, a = book.pnl[lo:t], book.active[lo:t]
        dw = decay_weights(len(x), policy.halflife_days)
        sc = np.full(n, -9.0)
        for j in range(n):
            if a[:, j].sum() >= policy.min_active:
                v, w = x[a[:, j], j], dw[a[:, j]]
                mu = (w * v).sum() / w.sum()
                sd = np.sqrt((w * (v - mu) ** 2).sum() / w.sum()) + 1e-9
                sc[j] = mu / sd
        top = np.argsort(sc)[::-1][:k]
        top = top[sc[top] > 0]
        if len(top):
            W[t, top] = 1.0 / len(top)
    return W


# {
#   "責務": {"modulate": "場面なしの基準の重みに、場面(較正済みの期待損益の、その流れの平均からの差)で大小をつける。基準が選んだ流れの中で、強い場面は大きく、弱い場面は小さく、確率が低ければ見送る"},
#   "処理": ["z = 較正済み期待損益÷標準偏差。その流れの、予測のあった日の過去の平均m_jを引き、全体の標準偏差で割る", "倍率 = exp(kappa×差)を0.5〜2に切る。行ごとに、基準の重みの合計を保つ", "較正済みの勝つ確率がmin_p未満の流れは0"],
#   "引数": {"W": "日×流れの基準の重み", "E": "較正済み期待損益", "P": "較正済み勝つ確率", "sd": "標準偏差", "kappa": "強さ", "min_p": "見送る確率", "start": "この日の位置から"},
#   "戻り値": {"Wm": "場面つきの重み"}
# }
def modulate(W, E, P, sd, kappa=1.0, min_p=0.0, start=0):
    z = E / np.maximum(sd, 1e-6)
    t_n, n = W.shape
    Wm = W.copy()
    zz = np.nan_to_num(z)
    ok = np.isfinite(z)
    c1 = np.cumsum(np.where(ok, zz, 0.0), axis=0)
    cn = np.cumsum(ok.astype(float), axis=0)
    spread = float(np.nanstd(z)) + 1e-9
    for t in range(start, t_n):
        mj = (
            np.where(cn[t - 1] > 0, c1[t - 1] / np.maximum(cn[t - 1], 1), 0.0)
            if t > 0
            else np.zeros(n)
        )
        f = np.where(ok[t], np.exp(np.clip(kappa * (zz[t] - mj) / spread, -0.7, 0.7)), 1.0)
        row = W[t] * f
        row = np.where(ok[t] & (np.nan_to_num(P[t], nan=1.0) < min_p), 0.0, row)
        if row.sum() > 0 and W[t].sum() > 0:
            row = row * (W[t].sum() / row.sum())
        Wm[t] = row
    return Wm


# {
#   "責務": {"main": "ll25の流れで、場面つき・較正済みの期待損益重みを、場面なしと同じ日で比べ、較正の十分位表を出す"},
#   "引数": {"argv": "[流れCSV, 出力JSON]"}
# }
def main(argv):
    path = Path(argv[0]) if argv else ROOT / "results/streams/ll25_lev_sp0.csv.gz"
    outp = Path(argv[1]) if len(argv) > 1 else ROOT / "results/gated/gate_ll25_sp0.json"
    import gzip
    import tempfile

    if str(path).endswith(".gz"):
        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        tmp.write(gzip.open(path).read())
        tmp.close()
        streams = load_streams(Path(tmp.name))
    else:
        streams = load_streams(path)
    book = build_book(streams)
    days = book.days
    print(f"流れ{len(streams)}本 日{len(days)}", flush=True)
    ticks = {s: tick_features(tick_daily(ROOT / "data/ticks1s" / d, days)) for s, d in SYMS.items()}
    Xs = build_features(book, ticks)
    pol = Policy(lookback_days=60, min_active=10, warmup_days=20, halflife_days=20)
    ex = pooled_expected(Xs, book.pnl, book.active, refit_days=21, min_rows=60)
    oos = ex["oos"]
    first = int(np.where(oos.any(1))[0][0])
    print("予測のある最初の日の位置", first, "日数", int(oos.any(1).sum()), flush=True)
    res = {"first_oos_pos": first, "streams": len(streams), "days": len(days)}
    # 較正の十分位表: 勝つ確率(勝ち日)と期待損益(bp)。較正前後
    m = oos & book.active
    win = (book.pnl > 0).astype(float)
    res["calib"] = {
        "win_raw": calibration_table(ex["P_raw"][m], win[m]),
        "win_cal": calibration_table(ex["P"][m], win[m]),
        "pnl_raw": calibration_table(ex["E_raw"][m], book.pnl[m]),
        "pnl_cal": calibration_table(ex["E"][m], book.pnl[m]),
    }
    for k, v in res["calib"].items():
        print(f"[較正 {k}] 傾き{v['slope']} ECE{v['ece']} 順位相関{v['rho']}")
        for row in v["table"]:
            print("   ", row)
    # 同じ日の比較
    keep = np.arange(len(days)) >= first
    pol_eval = replace(pol, warmup_days=first)
    W_ctx = ctxpred_weights(book, ex["E"], ex["P"], ex["sd"], pol, 0.0, first)
    W_ctx55 = ctxpred_weights(book, ex["E"], ex["P"], ex["sd"], pol, 0.55, first)
    arms = {
        "ctxpred": static_result(book, W_ctx, pol_eval),
        "ctxpred_p55": static_result(book, W_ctx55, pol_eval),
        "meta_eta3": run_meta(book, pol, eta=3.0)[0],
        "meta_eta20": run_meta(book, pol, eta=20.0)[0],
        "ewma": run_combiner(book, replace(pol, method="ewma")),
        "multi": run_combiner(book, replace(pol, method="multi")),
        "top1": static_result(book, trailing_topk(book, 1, pol), pol),
        "top5": static_result(book, trailing_topk(book, 5, pol), pol),
    }
    from fx_trader.integration.combiner import weight_matrix

    mods = {}
    for b in ("select", "ewma", "multi"):
        Wb = weight_matrix(book, replace(pol, method=b))
        mods[f"{b}_ctx"] = modulate(Wb, ex["E"], ex["P"], ex["sd"], 1.0, 0.0, first)
        mods[f"{b}_ctx_p40"] = modulate(Wb, ex["E"], ex["P"], ex["sd"], 1.0, 0.40, first)
        arms[f"{b}_base"] = static_result(book, Wb, pol_eval)
        arms[f"{b}_ctx"] = static_result(book, mods[f"{b}_ctx"], pol_eval)
        arms[f"{b}_ctx_p40"] = static_result(book, mods[f"{b}_ctx_p40"], pol_eval)
    W5 = trailing_topk(book, 5, pol)
    arms["top5_ctx"] = static_result(
        book, modulate(W5, ex["E"], ex["P"], ex["sd"], 1.0, 0.0, first), pol_eval
    )
    arms["top5_ctx_p40"] = static_result(
        book, modulate(W5, ex["E"], ex["P"], ex["sd"], 1.0, 0.40, first), pol_eval
    )
    n = book.pnl.shape[1]
    Wq = np.where(book.active[:, :].any(1)[:, None], 1.0 / n, 0.0) * np.ones((len(days), n))
    arms["equal_all"] = static_result(book, Wq, pol)
    arms["meta+ctxpred_eta3"] = meta_with(
        book, pol, ("select", "ewma", "multi"), {"ctxpred": W_ctx}, 3.0
    )[0]
    arms["meta+ctxpred_eta20"] = meta_with(
        book, pol, ("select", "ewma", "multi"), {"ctxpred": W_ctx}, 20.0
    )[0]
    ext = {k: v for k, v in mods.items() if k.endswith("_ctx")}
    arms["meta_ctxarms_eta3"] = meta_with(book, pol, ("select", "ewma", "multi"), ext, 3.0)[0]
    arms["meta_ctxarms_eta20"] = meta_with(book, pol, ("select", "ewma", "multi"), ext, 20.0)[0]
    arms["meta3_noctx"] = run_meta(book, pol, methods=("select", "ewma", "multi"), eta=3.0)[0]
    arms["meta20_noctx"] = run_meta(book, pol, methods=("select", "ewma", "multi"), eta=20.0)[0]
    res["compare_oos_days"] = {k: row_of(r, keep) for k, r in arms.items()}
    # 同じ日(場面つきが稼働した日)に限った比較
    same = keep & arms["ctxpred"].active
    res["compare_same_days"] = {"n": int(same.sum())}
    for k, r in arms.items():
        x = r.pnl[same]
        res["compare_same_days"][k] = {
            "win_all": float((x > 0).mean()) if len(x) else None,
            "mean_bp": float(x.mean()) if len(x) else None,
            "worst_bp": float(x.min()) if len(x) else None,
        }
    for k, v in res["compare_oos_days"].items():
        g = lambda x, f=".3f": "-" if x is None else format(x, f)  # noqa: E731
        print(
            f"{k:20s} 稼働{v['active_days']}/{v['eval_days']} 稼働日勝率{g(v['win_active'])} 全日勝率{g(v['win_all'])} シャープ(全日){g(v['sharpe_all'])} 平均{g(v['mean_bp'], '.1f')} 最悪{g(v['worst_bp'], '.0f')} 直近90/180全日 {g(v.get('win_all_90'))} {g(v.get('win_all_180'))}"
        )
    # 場面つきと場面なしの差が偶然の範囲か: 同じ日の対の差を、5日ブロックで再抽出(2000回)
    pairs = [("select_ctx", "select_base"), ("ewma_ctx", "ewma_base"), ("multi_ctx", "multi_base"),
             ("top5_ctx", "top5"), ("meta_ctxarms_eta20", "meta20_noctx"), ("meta_ctxarms_eta3", "meta3_noctx"),
             ("ctxpred", "meta_eta20")]  # fmt: skip
    rng = np.random.default_rng(0)
    res["paired"] = {}
    for a_, b_ in pairs:
        xa, xb = arms[a_].pnl[keep], arms[b_].pnl[keep]
        n_ = len(xa)
        starts = rng.integers(0, n_ - 5, (2000, n_ // 5 + 1))
        idx = (starts[:, :, None] + np.arange(5)).reshape(2000, -1)[:, :n_]
        dw = (xa[idx] > 0).mean(1) - (xb[idx] > 0).mean(1)
        dm = xa[idx].mean(1) - xb[idx].mean(1)
        res["paired"][f"{a_} - {b_}"] = {
            "d_win": float((xa > 0).mean() - (xb > 0).mean()), "d_win_ci": [float(np.quantile(dw, .05)), float(np.quantile(dw, .95))],
            "d_mean": float(xa.mean() - xb.mean()), "d_mean_ci": [float(np.quantile(dm, .05)), float(np.quantile(dm, .95))],
        }  # fmt: skip
        v = res["paired"][f"{a_} - {b_}"]
        print(
            f"[対] {a_} - {b_}: 全日勝率差{v['d_win']:+.3f} 90%区間{v['d_win_ci'][0]:+.3f}〜{v['d_win_ci'][1]:+.3f} 平均差{v['d_mean']:+.1f}bp 区間{v['d_mean_ci'][0]:+.1f}〜{v['d_mean_ci'][1]:+.1f}"
        )
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
