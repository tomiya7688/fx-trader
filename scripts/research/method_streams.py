# method_review.py が保存した予測(mr_*.npz)から、手法×銘柄の日の損益の流れ(CSV)を作り、日の勝率・日シャープを出す
# 使い方: python method_streams.py 研究フォルダ 出力CSV 手法1,手法2 [--tag base] [--share 0.1] [--lag-hours]
# 取引: 自信が直前30日の分布の上位 share の行を、1本遅れで入り h本後に出る(未来を使わない閾値)。費用は暗号資産2bp、為替1bp
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import method_review as MR  # noqa: E402
from fx_trader.integration.combiner import Policy, run_combiner  # noqa: E402
from fx_trader.integration.metrics import daily_metrics, format_row  # noqa: E402
from fx_trader.integration.streams import build_book, save_streams, streams_from_trades  # noqa: E402
from fx_trader.predict.selection import trailing_share_mask  # noqa: E402

BAR = 300_000
COST = {"cr": 2.0, "fx": 1.0}


# {
#   "責務": {"make_streams": "保存した予測から、手法ごとの流れ(銘柄別)を作る"},
#   "引数": {"folder": "npzのある場所", "methods": "手法名", "tag": "特徴の組の名前", "share": "上位の割合", "cells": "(kind, h)の一覧", "vol_share": "高ボラ選別で残す割合(0は使わない)"},
#   "戻り値": {"streams": "Streamの一覧"}
# }
def make_streams(folder, methods, tag, share, cells, vol_share=0.0):
    out = []
    for kind, h in cells:
        if not os.path.exists(f"{folder}mr_{kind}_{h}_{tag}.npz"):
            continue
        z = np.load(f"{folder}mr_{kind}_{h}_{tag}.npz")
        Y, T, S = z["Y"], z["T"], z["S"]
        sg = None
        if vol_share > 0:
            MR.prepare(kind, h, "base")
            sg = MR.LAST_SG[0]
        for m in methods:
            if f"s_{m}" not in z.files:
                continue
            s = z[f"s_{m}"]
            ok = np.isfinite(s)
            mask = np.zeros(len(s), dtype=bool)
            # 銘柄をまたいだ自信の分布(時刻順)で、直前の日々だけから閾値を決める
            idx = np.where(ok)[0]
            order = idx[np.argsort(T[idx], kind="stable")]
            mask[order] = trailing_share_mask(np.abs(s[order]), T[order], share)
            if sg is not None:
                # 変動が直前30日の上位vol_shareの時だけ建てる(高ボラ選別)
                vm = np.zeros(len(s), dtype=bool)
                vm[order] = trailing_share_mask(sg[order], T[order], vol_share)
                mask &= vm
            for sym in sorted(set(S)):
                sel = mask & (S == sym)
                if not sel.any():
                    continue
                pnl = np.sign(s[sel]) * Y[sel] * 1e4 - COST[kind]
                ts = T[sel] + (h + 1) * BAR
                out.append(streams_from_trades(f"{kind}{h * 5}m:{m}:{sym}", f"{kind}_{m}", ts, pnl))
    return out


# {
#   "責務": {"summarize": "流れの集合を、等配分と統合器で評価した1行にする"},
#   "引数": {"name": "見出し", "streams": "流れ"},
#   "戻り値": {"line": "表示"}
# }
def summarize(name, streams):
    if not streams:
        return f"{name}: 流れなし"
    book = build_book(streams)
    policy = Policy()
    res = run_combiner(book, policy)
    warm = np.arange(len(book.days)) >= policy.warmup_days
    n_act = np.maximum(book.active.sum(1), 1)
    eq = book.active.any(1) & warm
    lines = [
        format_row(
            f"{name} [等配分{len(streams)}本]", daily_metrics((book.pnl.sum(1) / n_act)[eq], eq[eq])
        )
    ]
    lines.append(
        format_row(f"{name} [統合]", daily_metrics(res.pnl[res.active], res.active[res.active]))
    )
    return "\n".join(lines)


# {
#   "責務": {"main": "手法ごとの流れを作ってCSVに保存し、等配分と統合の日勝率を表示する"},
#   "引数": {},
#   "戻り値": {"value": "なし"},
#   "副作用": {"ファイル": "CSVを書く"}
# }
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("methods")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--share", type=float, default=0.1)
    ap.add_argument("--vol-share", type=float, default=0.0)
    a = ap.parse_args()
    folder = a.folder.rstrip("/") + "/"
    cells = [("cr", 12), ("cr", 48), ("fx", 12), ("fx", 48)]
    methods = a.methods.split(",")
    allst = []
    for m in methods:
        st = make_streams(folder, [m], a.tag, a.share, cells, a.vol_share)
        allst += st
        print(summarize(f"{m}", st))
        for kind in ("cr", "fx"):
            print(summarize(f"{m}/{kind}", [s for s in st if s.name.startswith(kind)]))
    save_streams(allst, a.out)
    print(len(allst), "本の流れを保存しました:", a.out)


if __name__ == "__main__":
    main()
