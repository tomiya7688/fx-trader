# {
#   "責務": {
#     "gate_factory": "流れ一式にゲート(gating.py)をかけて、ゲートつきの流れを作り、補正後の検定・placebo・統合の前後比較を出す"
#   },
#   "補足": [
#     "ゲートの特徴: 流れ自身の成績、カレンダー、指標日、BTC・VIX・S&P500・日経・ユーロ円の前日の動き、全流れ・同じ群の直近の成績",
#     "ゲートつきの流れは、最初の再学習以降(評価期間)だけ値を持ち、閉じた日は0・稼働なしです",
#     "使い方: python -m fx_trader.integration.gate_factory --help"
#   ]
# }
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from fx_trader.integration.combiner import (
    Policy,
    _cap_weights,
    _finish,
    run_combiner,
    run_meta,
    weight_matrix,
)
from fx_trader.integration.gating import (
    CAL_NAMES,
    GateConfig,
    GateResult,
    bh_fdr,
    book_features,
    calendar_features,
    gate_stats,
    lag_series_features,
    meta_label_gate,
    own_features,
    pooled_walk_forward,
    random_gate,
    shift_placebo,
    shifted_gate,
    walk_forward_gate,
)
from fx_trader.integration.market_context import event_flags
from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.streams import Stream, StreamBook, build_book, load_streams, trading_day
from fx_trader.integration.weighting import decay_weights as _decay

ROOT = Path(__file__).resolve().parents[3]
_YAHOO = ("^VIX", "^GSPC", "^N225")


# {
#   "責務": {"load_all_streams": "results/streams/ の全CSV(.gz含む)から流れを読み、名前の重複を除く"},
#   "引数": {"folder": "流れのフォルダ", "min_days": "短すぎる流れを除く日数"},
#   "戻り値": {"streams": "Streamの一覧"}
# }
def load_all_streams(folder: Path, min_days: int = 1) -> list[Stream]:
    import tempfile

    seen, out = set(), []
    for f in sorted(Path(folder).glob("*.csv*")):
        path = f
        tmp = None
        if f.suffix == ".gz":
            tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
            tmp.write(gzip.open(f).read())
            tmp.close()
            path = Path(tmp.name)
        try:
            for s in load_streams(path):
                if s.name not in seen and len(s.days) >= min_days:
                    seen.add(s.name)
                    out.append(s)
        finally:
            if tmp is not None:
                Path(tmp.name).unlink(missing_ok=True)
    return out


# {
#   "責務": {"_on_grid": "(日の番号, 値)の組を、日のそろえ先(連続)へ入れる。無い日はNaN"},
#   "引数": {"grid": "日の番号の配列", "d": "日の番号", "v": "値"}, "戻り値": {"x": "配列"}
# }
def _on_grid(grid, d, v) -> np.ndarray:
    out = np.full(len(grid), np.nan)
    d = np.asarray(d, dtype=np.int64)
    pos = d - int(grid[0])
    ok = (pos >= 0) & (pos < len(grid))
    out[pos[ok]] = np.asarray(v, dtype=float)[ok]
    return out


# {
#   "責務": {"market_features": "BTC・VIX・S&P500・日経・ユーロ円(前日まで)と、指標日の印から、日ごとの市場の場面の特徴を作る"},
#   "処理": ["data/ の取得済みの日次(BTCはrelcatの1時間足、他はyahoo_aux、ユーロ円はexternalのECB)を取引日へそろえる", "各系列を lag_series_features で前日までの特徴にする。指標は当日・前後の印"],
#   "引数": {"days": "取引日の番号(連続)", "data_dir": "dataフォルダ"},
#   "戻り値": {"X": "日×特徴", "names": "特徴の名前", "missing": "取れなかった系列の名前"}
# }
def market_features(days, data_dir: Path):
    days = np.asarray(days)
    cols, names, missing = [], [], []

    def add(tag, close, level=False):
        f = lag_series_features(close, level)
        cols.extend([f[:, 0], f[:, 1]] + ([f[:, 2]] if level else []))
        names.extend([f"{tag}_r1", f"{tag}_vr"] + ([f"{tag}_lv"] if level else []))

    try:
        import csv as _csv

        ts, cl = [], []
        with (Path(data_dir) / "relcat" / "bn_BTCUSDT_1h.csv").open() as fh:
            for r in _csv.DictReader(fh):
                ts.append(int(r["t_ms"]))
                cl.append(float(r["close"]))
        d = trading_day(np.array(ts))
        last = {}
        for di, c in zip(d, cl, strict=True):
            last[int(di)] = c
        add("btc", _on_grid(days, list(last), list(last.values())))
    except Exception:
        missing.append("btc")
    try:
        con = sqlite3.connect(f"file:{Path(data_dir) / 'yahoo_aux.sqlite3'}?mode=ro", uri=True)
        for sym in _YAHOO:
            rows = con.execute(
                "select start_ms, close from bars "
                "where source='yahoo_1d' and symbol=? order by start_ms",
                (sym,),
            ).fetchall()
            if not rows:
                missing.append(sym)
                continue
            dd = trading_day(np.array([r[0] for r in rows]))
            vv = [float(r[1]) for r in rows]
            last = dict(zip(map(int, dd), vv, strict=True))
            add(
                sym.strip("^").lower(),
                _on_grid(days, list(last), list(last.values())),
                sym == "^VIX",
            )
        con.close()
    except Exception:
        missing.append("yahoo")
    try:
        con = sqlite3.connect(f"file:{Path(data_dir) / 'external.sqlite3'}?mode=ro", uri=True)
        rows = con.execute(
            "select date, value from series where source='ecb' and series_id='EURJPY' order by date"
        ).fetchall()
        dd = np.array([np.datetime64(r[0], "D").astype(np.int64) for r in rows])
        add("eurjpy", _on_grid(days, dd, [r[1] for r in rows]))
        ev = con.execute("select kind, ts_ms from events").fetchall()
        con.close()
        on, bf, af = event_flags([e[1] for e in ev], days)
        cols += [on.astype(float), bf.astype(float), af.astype(float)]
        names += ["ev_on", "ev_before", "ev_after"]
        for kind in ("fomc", "nfp", "us_cpi"):
            o, _, _ = event_flags([e[1] for e in ev if e[0] == kind], days)
            cols.append(o.astype(float))
            names.append(f"ev_{kind}")
    except Exception:
        missing.append("external")
    X = np.column_stack(cols) if cols else np.zeros((len(days), 0))
    return X, names, missing


# {
#   "責務": {"build_feature_blocks": "全流れ共通の特徴(カレンダー・市場・全流れの平均)と、流れごとの群の特徴を作る"},
#   "引数": {"book": "StreamBook", "data_dir": "dataフォルダ"},
#   "戻り値": {"shared": "日×共通特徴", "group_m20": "日×流れ", "names": "共通特徴の名前", "missing": "取れなかった系列"}
# }
def build_feature_blocks(book: StreamBook, data_dir: Path):
    cal = calendar_features(book.days)
    mk, mk_names, missing = market_features(book.days, data_dir)
    bshared, gm = book_features(book.pnl, book.active, book.groups)
    names = list(CAL_NAMES) + mk_names + ["bk_m5", "bk_m20", "bk_vr", "bk_up5"]
    return np.column_stack([cal, mk, bshared]), gm, names, missing


# {
#   "責務": {"gate_book": "全流れにゲートを付ける"},
#   "引数": {"book": "StreamBook", "cfg": "設定", "data_dir": "dataフォルダ", "limit": "先頭からこの本数だけ(小標本の確認用)", "log": "進捗を出すか"},
#   "戻り値": {"results": "{流れの添字: GateResult}", "names": "特徴の名前", "missing": "取れなかった系列"}
# }
def gate_book(book: StreamBook, cfg: GateConfig, data_dir: Path, limit=None, idx=None, log=False):
    shared, gm, names, missing = build_feature_blocks(book, data_dir)
    out: dict[int, GateResult] = {}
    todo = list(range(book.pnl.shape[1])) if idx is None else list(idx)
    if limit:
        todo = todo[:limit]
    t0 = time.time()
    for k, j in enumerate(todo):
        own = own_features(book.pnl[:, j], book.active[:, j])
        X = np.column_stack([own, shared, gm[:, j]])
        out[j] = walk_forward_gate(X, book.pnl[:, j], book.active[:, j], cfg)
        if log and (k % 20 == 0):
            print(f"  gate {k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    return out, names, missing


# {
#   "責務": {"evaluate_gates": "流れごとの上積みと技量を出し、日をずらしたplaceboのzとBHのFDRを付ける"},
#   "引数": {"book": "表", "results": "gate_bookの結果", "n_shifts": "対照の数", "q": "FDRの水準"},
#   "戻り値": {"rows": "流れごとの指標の一覧(dict)", "summary": "有意な流れの数など"}
# }
def evaluate_gates(book: StreamBook, results: dict[int, GateResult], n_shifts: int = 300, q=0.05):
    rows = []
    for j, r in results.items():
        if not r.oos.any():
            continue
        st = gate_stats(book.pnl[:, j], r.size, r.oos, book.active[:, j])
        if st.get("n", 0) < 80:
            continue
        pl = shift_placebo(book.pnl[:, j], r.size, r.oos, n_shifts, seed=j)
        st.update(
            {"name": book.names[j], "group": book.groups[j], "z_skill": pl["z"], "p_skill": pl["p"],
             "trials": r.trials, "n_refit": len(r.chosen),
             "off_frac": float(np.mean([c == "off" for c in r.chosen]))}
        )  # fmt: skip
        rows.append(st)
    p = np.array([r["p_skill"] for r in rows])
    rej, adj = bh_fdr(p, q)
    for r, a, ok in zip(rows, adj, rej, strict=True):
        r["p_adj"], r["sig"] = float(a), bool(ok)
        both = r["first_skill"] > 0 and r["second_skill"] > 0
        r["consistent"] = bool(both)
        r["apparent_flip"] = bool(r["mean_off"] <= 0 < r["mean_on"])
        r["genuine"] = bool(ok and both)
    n = len(rows)
    summ = {
        "streams": n, "trials_total": int(sum(r["trials"] for r in rows)),
        "sig_fdr": int(rej.sum()), "sig_frac": float(rej.mean()) if n else 0.0,
        "genuine": int(sum(r["genuine"] for r in rows)),
        "uplift_pos": int(sum(r["uplift"] > 0 for r in rows)),
        "skill_pos": int(sum(r["skill"] > 0 for r in rows)),
        "skill_pos_both_halves": int(sum(r["consistent"] for r in rows)),
        "apparent_flip": int(sum(r["apparent_flip"] for r in rows)),
        "apparent_flip_sig": int(sum(r["apparent_flip"] and r["sig"] for r in rows)),
        "mean_uplift_bp": float(np.mean([r["uplift"] for r in rows])) if n else 0.0,
        "mean_skill_bp": float(np.mean([r["skill"] for r in rows])) if n else 0.0,
        "mean_first_skill": float(np.mean([r["first_skill"] for r in rows])) if n else 0.0,
        "mean_second_skill": float(np.mean([r["second_skill"] for r in rows])) if n else 0.0,
        "mean_open_frac": float(np.mean([r["open_frac"] for r in rows])) if n else 0.0,
    }  # fmt: skip
    return rows, summ


# {
#   "責務": {"placebo_summary": "日をずらしたゲート・ランダムなゲートで同じ評価をし、技量・上積みの平均が実際とどう違うかを出す(全流れ)"},
#   "引数": {"book": "表", "results": "ゲートの結果", "seeds": "対照の回数"},
#   "戻り値": {"summary": "実際/ずらし/ランダムの、上積みの平均・技量の平均・技量が正の割合"}
# }
def placebo_summary(book: StreamBook, results: dict[int, GateResult], seeds: int = 5):
    def agg(maker):
        up, sk = [], []
        for j, r in results.items():
            if not r.oos.any():
                continue
            s = maker(j, r)
            st = gate_stats(book.pnl[:, j], s, r.oos, book.active[:, j])
            if st.get("n", 0) >= 80:
                up.append(st["uplift"])
                sk.append(st["skill"])
        return {"uplift": float(np.mean(up)), "skill": float(np.mean(sk)),
                "skill_pos": float((np.array(sk) > 0).mean()), "n": len(sk)}  # fmt: skip

    out = {"actual": agg(lambda j, r: r.size)}
    rng = np.random.default_rng(1)
    for name, mk in (
        ("shifted", lambda j, r, k: shifted_gate(r.size, r.oos, int(rng.integers(20, 400)))),
        ("random", lambda j, r, k: random_gate(r.size, r.oos, seed=1000 * k + j)),
    ):
        reps = [agg(lambda j, r, k=k, mk=mk: mk(j, r, k)) for k in range(seeds)]
        out[name] = {
            key: float(np.mean([x[key] for x in reps])) for key in ("uplift", "skill", "skill_pos")
        }
        out[name]["skill_sd"] = float(np.std([x["skill"] for x in reps]))
    return out


# {
#   "責務": {"gated_streams": "ゲートの結果から、ゲートつきの流れ(評価期間だけ・閉じた日は稼働なし)と、同じ期間のゲートなしの流れを作る"},
#   "引数": {"book": "表", "results": "ゲートの結果", "prefix": "名前の頭"},
#   "戻り値": {"on": "ゲートつき Stream の一覧", "off": "同じ期間のゲートなし Stream の一覧"}
# }
def gated_streams(book: StreamBook, results: dict[int, GateResult], prefix: str = "g:"):
    on, off = [], []
    for j, r in results.items():
        m = r.oos
        if not m.any():
            continue
        d = book.days[m]
        p = book.pnl[m, j]
        a = book.active[m, j].astype(np.int64)
        sz = r.size[m]
        grp = book.groups[j]
        off.append(Stream(book.names[j], grp, d, p, a))
        on.append(Stream(prefix + book.names[j], grp, d, p * sz, np.where(sz > 0, a, 0)))
    return on, off


# {
#   "責務": {"save_gated_csv": "ゲートつきの流れをCSV(.gzなら圧縮)に保存。列は stream,group,day,pnl_bp,trades"},
#   "引数": {"streams": "Streamの一覧", "path": "保存先"},
#   "副作用": {"ファイル": "書く"}
# }
def save_gated_csv(streams, path: Path) -> None:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stream", "group", "day", "pnl_bp", "trades"])
        for s in streams:
            for d, p, n in zip(s.days, s.pnl_bp, s.trades, strict=True):
                if n > 0:
                    w.writerow([s.name, s.group, int(d), f"{p:.5f}", int(n)])


# {
#   "責務": {"meta_of": "流れの名前から、(手法, 銘柄, 商品群)を決める。重みの方式poolの階層に使う"},
#   "引数": {"name": "流れの名前", "group": "群"}, "戻り値": {"meta": "(手法, 銘柄, 商品群)"}
# }
def meta_of(name: str, group: str):
    parts = name.replace("|", ":").split(":")
    sym = parts[-1]
    method = ":".join(parts[:-1]) or name
    up = name.upper()
    if any(k in up for k in ("BTC", "ETH", "XRP", "SOL", "DOGE", "LTC")):
        asset = "crypto"
    elif any(k in up for k in ("JPY", "USD", "EUR", "GBP", "AUD", "CAD", "NZD")):
        asset = "fx"
    else:
        asset = "equity_other"
    return method, sym, asset


# {
#   "責務": {"book_from": "Streamの一覧から、poolの情報つきの表を作る"},
#   "引数": {"streams": "Streamの一覧", "lo_day": "この日より前は切る(計算量の削減。履歴の窓の分は呼び出し側で残す)"},
#   "戻り値": {"book": "StreamBook"}
# }
def book_from(streams, lo_day=None) -> StreamBook:
    from fx_trader.integration.streams import with_meta

    if lo_day is not None:
        streams = [
            Stream(s.name, s.group, s.days[s.days >= lo_day], s.pnl_bp[s.days >= lo_day],
                   s.trades[s.days >= lo_day])
            for s in streams
        ]  # fmt: skip
        streams = [s for s in streams if len(s.days)]
    b = build_book(streams)
    names = [s.name.removeprefix("g:") for s in streams]
    grp = [s.group for s in streams]
    return with_meta(
        b, lambda n: meta_of(names[list(b.names).index(n)], grp[list(b.names).index(n)])
    )


# {
#   "責務": {"integration_row": "統合の結果から、稼働日・全日の日勝率、日シャープ、最悪の日、直近の窓を出す"},
#   "引数": {"res": "CombinerResult", "keep": "評価する日(真偽)"},
#   "戻り値": {"row": "dict"}
# }
def integration_row(res, keep) -> dict:
    a = res.active & keep
    m = daily_metrics(res.pnl[keep], a[keep])
    allp = res.pnl[keep]
    n = int(keep.sum())
    out = {
        "active_days": m["days"], "eval_days": n, "win_active": m["win_rate"], "win_active_low": m["win_low"],
        "win_all": float((allp > 0).mean()) if n else None, "mean_bp": float(allp.mean()) if n else None,
        "sharpe_active": m["sharpe"], "sharpe_all": float(allp.mean() / (allp.std() + 1e-12)) if n else None,
        "worst_bp": m["worst_bp"],
    }  # fmt: skip
    pp, aa = res.pnl[keep], a[keep]
    for w in (90, 180, 365):
        if len(pp) > w:
            q = pp[-w:]
            qa = aa[-w:]
            out[f"win_active_{w}"] = float((q[qa] > 0).mean()) if qa.any() else None
            out[f"win_all_{w}"] = float((q > 0).mean())
            out[f"sharpe_all_{w}"] = float(q.mean() / (q.std() + 1e-12))
    return out


# {
#   "責務": {"run_method": "1つの重みの方式で統合を走らせ、評価の窓の成績を返す"},
#   "引数": {"book": "表", "method": "pool/hier/multi/select/ewma/meta", "keep": "評価する日"},
#   "戻り値": {"row": "integration_row"}
# }
def run_method(book: StreamBook, method: str, keep) -> dict:
    pol = Policy(method="multi" if method == "meta" else method, lookback_days=250, warmup_days=30,
                 min_sharpe=0.05 if method != "meta" else 0.0, max_weight=0.3, group_cap=0.8,
                 abstain_lookback=20)  # fmt: skip
    if method == "meta":
        res, _ = run_meta(book, pol, methods=("select", "ewma", "multi"))
    else:
        if method == "hier":
            from fx_trader.integration.streams import with_vol_regime

            book = with_vol_regime(book)
        res = run_combiner(book, pol)
    return integration_row(res, keep)


# {
#   "責務": {"ctxpred_weights": "場面つき・較正済みの期待損益で重みを決める。重み ∝ max(期待損益,0)÷分散(ケリー型)。強い場面の流れは大きく、弱い場面は小さく・見送り"},
#   "引数": {"book": "表", "E": "日×流れの較正済み期待損益(bp。予測なしはNaN)", "P": "日×流れの較正済み勝つ確率", "sd": "日×流れの標準偏差", "policy": "上限などの方針", "min_p": "これ未満の勝つ確率の流れは見送る", "start": "この日の位置より前は重み0"},
#   "戻り値": {"W": "日×流れの素の重み(_finishへ渡す)"}
# }
def ctxpred_weights(book: StreamBook, E, P, sd, policy: Policy, min_p: float = 0.0, start: int = 0):
    t_n, n = E.shape
    W = np.zeros((t_n, n))
    for t in range(start, t_n):
        e = np.nan_to_num(E[t], nan=0.0)
        ok = (e > 0) & (np.nan_to_num(P[t], nan=0.0) >= min_p)
        if not ok.any():
            continue
        sc = np.where(ok, e / np.maximum(sd[t], 1e-6) ** 2, 0.0)
        w = _cap_weights(sc / sc.sum(), book.groups, policy)
        W[t] = w
    return W


# {
#   "責務": {"meta_with": "重みの方式の選び(メタ)に、外から作った重みの行列(場面つき期待損益など)も腕として加える"},
#   "引数": {"book": "表", "policy": "方針", "methods": "既存の方式", "extra": "{名前: 日×流れの素の重み}", "eta": "選びの強さ", "floor": "各腕の下限(合計)"},
#   "戻り値": {"result": "CombinerResult", "lam": "日×腕の重み", "arms": "腕の名前"}
# }
def meta_with(
    book: StreamBook, policy: Policy, methods, extra: dict, eta: float = 3.0, floor: float = 0.05
):
    mats = [weight_matrix(book, replace(policy, method=m)) for m in methods] + list(extra.values())
    arms = list(methods) + list(extra)
    virt = np.stack([np.einsum("tn,tn->t", book.pnl, W) for W in mats], axis=1)
    t_n, k = virt.shape
    lam = np.full((t_n, k), 1.0 / k)
    for t in range(policy.warmup_days + 10, t_n):
        lo = max(0, t - policy.lookback_days)
        v = virt[lo:t]
        dws = _decay(len(v), policy.halflife_days)
        score = eta * ((v / (v.std(0) + 1e-9)) * dws[:, None]).sum(0) / dws.sum()
        e = np.exp(score - score.max())
        lam[t] = floor / k + (1 - floor) * e / e.sum()
    W = sum(lam[:, [j]] * mats[j] for j in range(k))
    return _finish(book, W, policy), lam, arms


# {
#   "責務": {"pooled_gate_book": "全流れで1つのモデルを学ぶ共有のゲートを付ける(改善案G2)"},
#   "引数": {"book": "表", "cfg": "設定", "data_dir": "dataフォルダ"},
#   "戻り値": {"results": "{流れの添字: GateResult}", "names": "特徴", "missing": "取れなかった系列"}
# }
def pooled_gate_book(book: StreamBook, cfg: GateConfig, data_dir: Path):
    shared, gm, names, missing = build_feature_blocks(book, data_dir)
    Xs = []
    for j in range(book.pnl.shape[1]):
        o = own_features(book.pnl[:, j], book.active[:, j])
        sd = o[:, 6] + 1e-9
        sf = np.column_stack(
            [o[:, 0] / sd, o[:, 1] / sd, o[:, 2] / sd, o[:, 3], o[:, 4], o[:, 5] / sd,
             o[:, 7], o[:, 8], o[:, 9], o[:, 10], o[:, 11], gm[:, j] / sd]
        )  # fmt: skip
        Xs.append(np.column_stack([sf, shared]))
    res = pooled_walk_forward(Xs, book.pnl, book.active, cfg)
    return dict(enumerate(res)), names, missing


# {
#   "責務": {"portfolio_gate": "統合後の日損益の全体に、ゲートを付ける(改善案G3。流れごとでなく、統合の出力が勝てる日だけ建てる)"},
#   "引数": {"book": "表", "method": "重みの方式", "cfg": "設定", "data_dir": "dataフォルダ", "keep": "評価する日"},
#   "戻り値": {"rows": "ゲートなし/ゲートありの統合の成績", "stats": "gate_stats", "z_skill": "日をずらしたplaceboのz"}
# }
def portfolio_gate(book: StreamBook, method: str, cfg: GateConfig, data_dir: Path, keep0=None):
    pol = Policy(method=method, lookback_days=250, warmup_days=30, min_sharpe=0.05,
                 max_weight=0.3, group_cap=0.8, abstain_lookback=20)  # fmt: skip
    res = run_combiner(book, pol)
    shared, _, _, _ = build_feature_blocks(book, data_dir)
    pnl = res.virtual
    act = res.active
    X = np.column_stack([own_features(res.pnl, act), shared])
    g = walk_forward_gate(X, res.pnl, act, replace(cfg, min_rows=150))
    keep = g.oos & (np.ones(len(pnl), dtype=bool) if keep0 is None else keep0)
    st = gate_stats(res.pnl, g.size, keep, act)
    pl = shift_placebo(res.pnl, g.size, keep, 500)
    on = replace(res, pnl=res.pnl * g.size, active=act & (g.size > 0))
    return {"off": integration_row(res, keep), "on": integration_row(on, keep), "stats": st,
            "z_skill": pl["z"], "p_skill": pl["p"], "chosen": g.chosen}  # fmt: skip


# {
#   "責務": {"trade_gate_report": "取引単位のデータ(先行遅行)に、メタラベリングのゲートをかけて測る"},
#   "処理": ["特徴: 合図の強さz、時間帯、曜日、直前の取引の損益の平均(20・100件)、直前の勝率、取引の間隔、直近1日の取引数", "歩進で学習し、採用した取引だけの1回の損益・日勝率(取引のある日/全日)を、ゲートなし・ランダムと比べる"],
#   "引数": {"path": "取引CSV(sym,lag,ts_s,pnl_bp[,z])", "lag": "遅れ秒", "cfg": "設定", "fee_bp": "追加の往復手数料"},
#   "戻り値": {"rows": "銘柄ごと+全体の結果"}
# }
def trade_gate_report(path: Path, lag: int, cfg: GateConfig, fee_bp: float = 0.0, seed: int = 0):
    import pandas as pd

    df = pd.read_csv(path)
    df = df[df.lag == lag].sort_values("ts_s").reset_index(drop=True)
    pnl = df.pnl_bp.to_numpy(float) - fee_bp
    ts = df.ts_s.to_numpy(np.int64)
    day = trading_day(ts * 1000)
    sym = df.sym.to_numpy()
    hour = ((ts // 3600) % 24).astype(float)
    wd = ((day + 3) % 7).astype(float)
    z = df["z"].to_numpy(float) if "z" in df else np.zeros(len(df))
    f = np.zeros((len(df), 0))
    cols = [z, hour, wd, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)]
    prev = np.concatenate([[0.0], pnl[:-1]])
    for w in (20, 100):
        c = np.concatenate([[0.0], np.cumsum(pnl)])
        i = np.arange(len(pnl))
        cols.append((c[i] - c[np.maximum(i - w, 0)]) / w)
        cw = np.concatenate([[0.0], np.cumsum(pnl > 0)])
        cols.append((cw[i] - cw[np.maximum(i - w, 0)]) / np.maximum(np.minimum(i, w), 1))
    gap = np.diff(ts, prepend=ts[0]).astype(float)
    cols += [np.log1p(gap), prev]
    cnt = np.searchsorted(ts, ts - 86400, side="left")
    cols.append((np.arange(len(ts)) - cnt).astype(float))
    cols.append((sym == "BTC").astype(float))
    cols.append((sym == "ETH").astype(float))
    X = np.column_stack(cols) if cols else f
    take, oos, trials = meta_label_gate(X, pnl, day, cfg, min_rows=300)
    rng = np.random.default_rng(seed)
    rnd = oos & (rng.random(len(pnl)) < take[oos].mean())
    rows = {}
    for label, sel in (("ungated", oos), ("gate", oos & take), ("random_same_rate", rnd)):
        p = pnl[sel]
        dd = day[sel]
        ud, inv = np.unique(dd, return_inverse=True)
        dp = np.bincount(inv, p) if len(p) else np.array([])
        all_days = np.unique(day[oos])
        rows[label] = {
            "trades": int(sel.sum()), "mean_trade_bp": float(p.mean()) if len(p) else None,
            "win_trade": float((p > 0).mean()) if len(p) else None,
            "days_active": int(len(ud)), "win_day_active": float((dp > 0).mean()) if len(dp) else None,
            "win_day_all": float((dp > 0).sum() / max(len(all_days), 1)), "all_days": int(len(all_days)),
            "mean_day_bp": float(dp.sum() / max(len(all_days), 1)),
        }  # fmt: skip
    rows["_meta"] = {"trials": trials, "n": int(len(pnl)), "oos_trades": int(oos.sum()),
                     "open_rate": float(take[oos].mean()) if oos.any() else None}  # fmt: skip
    # 技量: ゲートの採用の平均損益 - ランダム(同じ割合)の期待値(=ゲートなしの平均)
    rows["_meta"]["skill_bp_per_trade"] = (
        rows["gate"]["mean_trade_bp"] - rows["ungated"]["mean_trade_bp"]
        if rows["gate"]["mean_trade_bp"] is not None
        else None
    )
    # 採用の標準誤差による検定(採用側の平均 - 全体の平均、置換で)
    if oos.any() and take[oos].any():
        po = pnl[oos]
        tk = take[oos]
        obs = po[tk].mean() - po.mean()
        null = []
        for _ in range(500):
            sh = np.roll(tk, int(rng.integers(50, max(len(tk) - 50, 51))))
            null.append(po[sh].mean() - po.mean())
        rows["_meta"]["skill_z_shift"] = float((obs - np.mean(null)) / (np.std(null) + 1e-12))
    return rows


# {
#   "責務": {"gate_streams_for_integrate": "integrate --gate 用。表の全流れにゲートを付け、ゲートつきの流れだけの表を返す(評価期間のみ)"},
#   "引数": {"streams": "Streamの一覧", "data_dir": "dataフォルダ", "cfg": "設定"},
#   "戻り値": {"streams": "ゲートつきの流れ(名前は g: 付き)"}
# }
def gate_streams_for_integrate(
    streams, data_dir: Path | None = None, cfg: GateConfig | None = None
):
    book = build_book(streams)
    results, _, _ = gate_book(book, cfg or GateConfig(), data_dir or ROOT / "data")
    on, _ = gated_streams(book, results)
    return on


# {
#   "責務": {"main": "ゲート工場の一括実行。ゲート・評価・placebo・統合の前後比較・取引単位を、JSONで保存する"},
#   "引数": {"argv": "コマンド行の引数"}, "戻り値": {"code": "終了コード"}
# }
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gate_factory")
    ap.add_argument("--streams-dir", type=Path, default=ROOT / "results" / "streams")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "gated")
    ap.add_argument("--limit", type=int, default=None, help="先頭の本数だけ(小標本)")
    ap.add_argument("--min-days", type=int, default=400)
    ap.add_argument("--refit", type=int, default=63)
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--models", default="logit,gbm,stump")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--integrate", default="", help="例 pool,multi,meta,hier")
    ap.add_argument("--trades", action="store_true")
    ap.add_argument("--trades-only", action="store_true")
    ap.add_argument(
        "--cache", type=Path, default=None, help="ゲートの結果のpickle(あれば再計算しない)"
    )
    ap.add_argument("--pooled", action="store_true", help="共有のゲート(G2)")
    ap.add_argument("--portfolio", default="", help="統合後のゲート(G3)の方式。例 multi,pool")
    ap.add_argument("--shifts", type=int, default=300)
    a = ap.parse_args(argv)
    cfg = GateConfig(refit_days=a.refit, soft=a.soft, models=tuple(a.models.split(",")))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "tag": a.tag,
        "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
    }
    t0 = time.time()
    if not a.trades_only:
        streams = load_all_streams(a.streams_dir, a.min_days)
        if a.limit:
            rng = np.random.default_rng(0)
            streams = [
                streams[i]
                for i in sorted(rng.choice(len(streams), min(a.limit, len(streams)), replace=False))
            ]
        book = build_book(streams)
        out["n_streams"] = len(streams)
        print(f"流れ {len(streams)}本 日{len(book.days)}", flush=True)
        if a.cache and a.cache.exists():
            import pickle

            results, names, missing = pickle.loads(a.cache.read_bytes())
        else:
            results, names, missing = (
                pooled_gate_book(book, cfg, a.data_dir)
                if a.pooled
                else gate_book(book, cfg, a.data_dir, log=True)
            )
            if a.cache:
                import pickle

                a.cache.write_bytes(pickle.dumps((results, names, missing)))
        out["features"], out["missing_series"] = names, missing
        rows, summ = evaluate_gates(book, results, a.shifts)
        out["summary"], out["streams"] = summ, rows
        out["placebo"] = placebo_summary(book, results)
        print(json.dumps(summ, ensure_ascii=False), flush=True)
        print(json.dumps(out["placebo"], ensure_ascii=False), flush=True)
        on, off = gated_streams(book, results)
        save_gated_csv(on, a.out_dir / f"gated_streams_{a.tag}.csv.gz")
        if a.integrate:
            d_ok = np.array([s.days[0] for s in on])
            d0 = int(np.sort(d_ok)[min(49, len(d_ok) - 1)])
            lo = d0 - 260
            out["integration"] = {"d0": d0}
            rng = np.random.default_rng(7)
            full_off = [Stream(s.name, s.group, s.days, s.pnl_bp, s.trades) for s in streams]
            variants = {"ungated_full_history": full_off, "ungated_same_window": off, "gated": on}
            sh_on, rd_on = [], []
            for j, r in results.items():
                if not r.oos.any():
                    continue
                sh = shifted_gate(r.size, r.oos, int(rng.integers(30, 400)))
                rn = random_gate(r.size, r.oos, seed=j)
                for lst, sz in ((sh_on, sh), (rd_on, rn)):
                    m = r.oos
                    aa = book.active[m, j].astype(np.int64)
                    lst.append(Stream("g:" + book.names[j], book.groups[j], book.days[m],
                                      book.pnl[m, j] * sz[m], np.where(sz[m] > 0, aa, 0)))  # fmt: skip
            variants["placebo_shifted"] = sh_on
            variants["placebo_random"] = rd_on
            for vname, sts in variants.items():
                b = book_from(sts, lo)
                keep = b.days >= d0
                out["integration"][vname] = {}
                for m in a.integrate.split(","):
                    t1 = time.time()
                    out["integration"][vname][m] = run_method(b, m, keep)
                    r = out["integration"][vname][m]
                    print(f"[{vname}/{m}] 稼働日勝率{r['win_active']} 全日勝率{r['win_all']} "
                          f"シャープ{r['sharpe_all']:.3f} {time.time() - t1:.0f}s", flush=True)  # fmt: skip
    if a.portfolio:
        d_on = np.array([s.days[0] for s in on])
        d0 = int(np.sort(d_on)[min(49, len(d_on) - 1)])
        out["portfolio"] = {}
        pb = book_from(streams, d0 - 260)
        for m in a.portfolio.split(","):
            out["portfolio"][m] = portfolio_gate(pb, m, cfg, a.data_dir, pb.days >= d0)
            print(
                "portfolio",
                m,
                json.dumps(out["portfolio"][m], ensure_ascii=False, default=float)[:600],
                flush=True,
            )
    if a.trades or a.trades_only:
        out["trades"] = {}
        for label, path, lag, fee in (
            ("spot_lag1_fee0", ROOT / "results/trades/leadlag_spot_2025-06_10.csv", 1, 0.0),
            ("spot_lag1_fee2", ROOT / "results/trades/leadlag_spot_2025-06_10.csv", 1, 2.0),
            (
                "lev_lag1_fee0",
                ROOT / "results/trades/leadlag_leverage_2025-06_08_strength.csv",
                1,
                0.0,
            ),
            (
                "lev_lag1_fee2",
                ROOT / "results/trades/leadlag_leverage_2025-06_08_strength.csv",
                1,
                2.0,
            ),
            (
                "lev_lag3_fee0",
                ROOT / "results/trades/leadlag_leverage_2025-06_08_strength.csv",
                3,
                0.0,
            ),
        ):
            tcfg = replace(cfg, refit_days=14, halflife=30.0)
            out["trades"][label] = trade_gate_report(path, lag, tcfg, fee)
            print(label, json.dumps(out["trades"][label], ensure_ascii=False), flush=True)
    out["seconds"] = time.time() - t0
    (a.out_dir / f"gate_result_{a.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
