# cx_run.py の取引(pkl)を、日の流れにして指標を出す
# 使い方:
#   python cx_eval.py design 設計月.pkl            : 設計の月で設定を選び cx_fixed.json に書く(試した数も出す)
#   python cx_eval.py apply 月ごとの.pkl... --fee 0|10 : 固定した設定の成績(月ごと、全期間)
#   python cx_eval.py streams 出力.csv 月ごとの.pkl... --fee 0|10 : integrate 用の流れのCSV
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from fx_trader.integration.metrics import daily_metrics  # noqa: E402
from fx_trader.integration.streams import Stream, save_streams, streams_from_trades  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def name_of(key):
    sym, kind, src, W, thr, lag, hold = key
    return f"{sym}_{kind}_{src}_w{W}_s{thr:g}_l{lag}_h{hold}"


# {
#   "責務": {"stream_of": "取引(時刻と損益)を日の流れにする。手数料(往復bp)を引く"},
#   "引数": {"tt": "出の時刻(秒)", "pp": "損益bp", "fee": "往復の手数料bp", "name": "名前", "group": "仲間"},
#   "戻り値": {"stream": "Stream。取引が無ければNone"}
# }
def stream_of(tt, pp, fee, name, group):
    if len(tt) == 0:
        return None
    return streams_from_trades(
        name, group, (np.asarray(tt) * 1000).astype(np.int64), np.asarray(pp) - fee
    )


# {
#   "責務": {"metrics_of": "流れの指標。稼働日の勝率に加え、期間の全日(取引の無い日は勝ちに数えない)の勝率も出す"},
#   "引数": {"s": "Stream", "first": "期間の最初の日", "last": "期間の最後の日"},
#   "戻り値": {"m": "辞書"}
# }
def metrics_of(s, first, last):
    m = daily_metrics(s.pnl_bp, s.trades > 0)
    nd = last - first + 1
    m["cal_win"] = float((s.pnl_bp > 0).sum() / nd)
    m["cal_days"] = int(nd)
    m["trades_per_day"] = float(s.trades.sum() / nd)
    m["bp_per_trade"] = float(s.pnl_bp.sum() / max(s.trades.sum(), 1))
    return m


def load(paths):
    d = {}
    for p in paths:
        for k, v in pickle.load(open(p, "rb")).items():
            d.setdefault(k, []).append(v)
    return {
        k: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
        for k, v in d.items()
    }


def cmd_design(path):
    tr = load([path])
    rows = []
    for key, (tt, pp) in tr.items():
        s = stream_of(tt, pp, 0.0, name_of(key), key[0])
        if s is None or len(s.days) < 15:
            continue
        m = metrics_of(s, int(s.days[0]), int(s.days[-1]))
        rows.append((key, m))
    print("試した設定(設計の月)の数:", len(tr), "有効:", len(rows))
    fixed = []
    # 銘柄×(型,先行側)ごとに、遅れ3秒の中で日シャープが最大の(W,閾値,保有)を選び、遅れ1秒と3秒の両方を固定する
    best = {}
    for key, m in rows:
        sym, kind, src, W, thr, lag, hold = key
        if lag != 3 or m["sharpe"] is None:
            continue
        g = (sym, kind, src)
        if g not in best or m["sharpe"] > best[g][1]["sharpe"]:
            best[g] = (key, m)
    for g, (key, m) in sorted(best.items()):
        sym, kind, src, W, thr, lag, hold = key
        for lg in (1, 3):
            fixed.append({"sym": sym, "sig": [kind, src, W, thr], "lag": lg, "hold": hold})
        print(
            f"選択 {name_of(key)}: 稼働{m['days']}日 日勝率{m['win_rate'] * 100:.0f}% シャープ{m['sharpe']:.2f} 平均{m['bp_per_trade']:+.1f}bp/回 {m['trades_per_day']:.0f}回/日"
        )
    json.dump(fixed, open(os.path.join(HERE, "cx_fixed.json"), "w"), indent=1)
    print("固定した設定", len(fixed))


def fixed_keys(tr):
    return sorted(tr.keys(), key=str)


def cmd_apply(paths, fee):
    for p in paths:
        tr = load([p])
        print("==", os.path.basename(p), "fee", fee)
        for key in fixed_keys(tr):
            s = stream_of(*tr[key], fee, name_of(key), key[0])
            if s is None:
                print(name_of(key), "取引なし")
                continue
            m = metrics_of(s, int(s.days[0]), int(s.days[-1]))
            print(
                f"{name_of(key)} 稼働{m['days']}/{m['cal_days']}日 勝率{m['win_rate'] * 100:.0f}% 全日勝率{m['cal_win'] * 100:.0f}% シャープ{m['sharpe']:+.2f} 最悪{m['worst_bp']:+.0f} {m['trades_per_day']:.0f}回/日 {m['bp_per_trade']:+.1f}bp/回"
            )


def cmd_streams(out, paths, fee):
    tr = load(paths)
    ss = []
    for key in fixed_keys(tr):
        s = stream_of(*tr[key], fee, name_of(key), key[0] + "_" + key[2])
        if s is not None:
            ss.append(s)
    save_streams(ss, out)
    print("流れ", len(ss), "->", out)


# {
#   "責務": {"cmd_corr": "遅れ3秒の流れの日損益の相互相関の要約と、型ごとの等配分の日勝率を出す"},
#   "引数": {"paths": "pkl", "fee": "往復手数料bp"}
# }
def cmd_corr(paths, fee):
    from fx_trader.integration.streams import build_book

    tr = load(paths)
    ss = {k: stream_of(*tr[k], fee, name_of(k), k[0]) for k in tr if k[5] == 3}
    ss = {k: v for k, v in ss.items() if v is not None}
    keys = sorted(ss, key=str)
    book = build_book([ss[k] for k in keys])
    X = book.pnl
    c = np.corrcoef(X.T)
    n = len(keys)
    same, cross, kinds = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            if np.isnan(c[i, j]):
                continue
            (same if keys[i][0] == keys[j][0] else cross).append(c[i, j])
            if keys[i][0] == keys[j][0] and keys[i][1] != keys[j][1]:
                kinds.append(c[i, j])
    print(
        f"流れ{n}本 同じ銘柄の相関 平均{np.mean(same):.2f}(中央{np.median(same):.2f}) 違う銘柄の相関 平均{np.mean(cross):.2f}(中央{np.median(cross):.2f}) 同じ銘柄で型が違う 平均{np.mean(kinds):.2f}"
    )
    for label, sel in (
        ("全部", lambda k: True),
        ("jumpだけ", lambda k: k[1] == "jump"),
        ("flowだけ", lambda k: k[1] == "flow"),
        ("銘柄ごと1本(jump multi)", lambda k: k[1] == "jump" and k[2] == "multi"),
        ("銘柄ごとjump_multi+flow_multi", lambda k: k[2] == "multi" and k[1] in ("jump", "flow")),
    ):
        idx = [i for i, k in enumerate(keys) if sel(k)]
        if not idx:
            continue
        port = X[:, idx].mean(1)
        act = book.active[:, idx].any(1)
        m = daily_metrics(port[act], act[act])
        print(
            f"等配分[{label}]({len(idx)}本): 稼働{m['days']}日 日勝率{m['win_rate'] * 100:.0f}% シャープ{m['sharpe']:+.2f} 最悪{m['worst_bp']:+.0f}"
        )


# {
#   "責務": {"cmd_wf": "未来を使わない逐次の成績と、全期間で当てはめた成績を並べて出す"},
#   "処理": [
#     "月ごとの全設定のpkl(時間順)を受ける。各月mについて、mより前の月だけで、銘柄×(型,先行側)ごとに遅れ3秒の日シャープ最大の設定を選び、mに当てる(逐次)",
#     "全期間の当てはめは、全部の月で同じ選び方をした設定を全部の月に当てる(過大になりうる)"
#   ],
#   "引数": {"paths": "月ごとのpkl(時間順)", "fee": "往復手数料bp"}
# }
def cmd_wf(paths, fee):
    from fx_trader.integration.streams import build_book

    months = [load([p]) for p in paths]

    def best_by_group(trs):
        merged = load_merge(trs)
        best = {}
        for key, (tt, pp) in merged.items():
            if key[5] != 3:
                continue
            s = stream_of(tt, pp, fee, "x", "x")
            if s is None or len(s.days) < 10:
                continue
            sh = daily_metrics(s.pnl_bp, s.trades > 0)["sharpe"]
            g = key[:3] + ()
            g = (key[0], key[1], key[2])
            if g not in best or sh > best[g][0]:
                best[g] = (sh, key)
        return {g: k for g, (sh, k) in best.items()}

    def run(label, pick):
        out = {}
        for i, m in enumerate(months):
            ch = pick(i)
            for g, key in ch.items():
                if key in m:
                    out.setdefault(g, []).append(m[key])
        ss = []
        for g, v in out.items():
            tt = np.concatenate([a for a, _ in v])
            pp = np.concatenate([b for _, b in v])
            st = stream_of(tt, pp, fee, "_".join(map(str, g)), g[0])
            if st is not None:
                ss.append(st)
        book = build_book(ss)
        keys = [n for n in book.names]
        res = {}
        for lab, sel in (
            ("全部", lambda n: True),
            ("flowだけ", lambda n: "_flow_" in n),
            ("jump_multiだけ", lambda n: "_jump_multi" in n),
        ):
            idx = [i for i, n in enumerate(keys) if sel(n)]
            if not idx:
                continue
            act = book.active[:, idx].any(1)
            port = book.pnl[:, idx].mean(1)
            m = daily_metrics(port[act], act[act])
            res[lab] = m
            print(
                f"[{label}][等配分 {lab} {len(idx)}本] 稼働{m['days']}日 日勝率{m['win_rate'] * 100:.0f}% シャープ{m['sharpe']:+.2f} 最悪{m['worst_bp']:+.0f}"
            )
        # 単独の流れの日勝率の中央値
        w = [daily_metrics(book.pnl[:, j], book.active[:, j]) for j in range(len(keys))]
        print(
            f"  [{label}] 単独の流れ{len(keys)}本 日勝率の中央値{np.median([x['win_rate'] for x in w]) * 100:.0f}% 日シャープの中央値{np.median([x['sharpe'] for x in w]):+.2f}"
        )

    allbest = best_by_group(months)
    run("全期間の当てはめ", lambda i: allbest)
    run("逐次(前の月まで)", lambda i: best_by_group(months[:i]) if i > 0 else {})


def load_merge(trs):
    d = {}
    for t in trs:
        for k, v in t.items():
            d.setdefault(k, []).append(v)
    return {
        k: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
        for k, v in d.items()
    }


if __name__ == "__main__":
    c = sys.argv[1]
    fee = 0.0
    args = sys.argv[2:]
    if "--fee" in args:
        i = args.index("--fee")
        fee = float(args[i + 1])
        args = args[:i] + args[i + 2 :]
    if c == "design":
        cmd_design(args[0])
    elif c == "apply":
        cmd_apply(args, fee)
    elif c == "wf":
        cmd_wf(args, fee)
    elif c == "corr":
        cmd_corr(args, fee)
    elif c == "streams":
        cmd_streams(args[0], args[1:], fee)
