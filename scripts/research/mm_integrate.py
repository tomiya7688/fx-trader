# 板貼りの流れ(results/streams/mm_streams.csv)を、既存の流れ(base_cr_fx_20.csv)に足して、統合の日勝率が変わるかを測る
# 使い方: python scripts/research/mm_integrate.py   (出力はMarkdownの表)
import sys

import numpy as np

sys.path.insert(0, "scripts/research")
from mm_study import day_no  # noqa: E402

from fx_trader.integration.combiner import Policy, run_combiner  # noqa: E402
from fx_trader.integration.metrics import daily_metrics  # noqa: E402
from fx_trader.integration.streams import build_book, load_streams  # noqa: E402

BASE = "results/streams/base_cr_fx_20.csv"
MM = "results/streams/mm_streams.csv"
MMH = "results/streams/mm_hedged_streams.csv"


# {
#   "責務": {"run_book": "流れの一覧を統合し、日付・損益・稼働・重みを返す"},
#   "引数": {"streams": "流れ", "method": "統合の方式"},
#   "戻り値": "(book, 結果)"
# }
def run_book(streams, method="select"):
    book = build_book(streams)
    res = run_combiner(book, Policy(method=method))
    return book, res


# {
#   "責務": {"window": "統合の日の損益から、期間(取引日の範囲)の指標の行を返す"},
#   "引数": {"book/res": "run_bookの結果", "d0/d1": "取引日の範囲(日付)"},
#   "戻り値": "daily_metricsの辞書"
# }
def window(book, res, d0, d1):
    m = (res.days >= day_no(d0)) & (res.days <= day_no(d1)) & res.active
    return daily_metrics(res.pnl[m], np.ones(int(m.sum()), bool))


def main():
    base = load_streams(BASE)
    mm = load_streams(MM)
    mmh = load_streams(MMH)
    print(
        "| 方式 | 構成 | 期間 | 稼働日 | 日勝率 | 下限 | 平均bp/日 | 日シャープ | 最悪の日bp |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for method in ("select", "ewma"):
        for name, st in (
            ("既存のみ", base),
            ("既存+板貼り(5本)", base + mm),
            ("既存+板貼り(ヘッジあり5本)", base + mmh),
        ):
            book, res = run_book(st, method)
            for per_name, (d0, d1) in (
                ("2025-03〜11", ("2025-03-01", "2025-11-30")),
                ("2025-06〜11(期間B)", ("2025-06-01", "2025-11-30")),
            ):
                m = window(book, res, d0, d1)
                if not m["days"]:
                    continue
                print(
                    f"| {method} | {name} | {per_name} | {m['days']} | {m['win_rate'] * 100:.1f}% | {m['win_low'] * 100:.1f}% | {m['mean_bp']:+.1f} | {m['sharpe']:+.3f} | {m['worst_bp']:+.0f} |"
                )
            if "板貼り" in name:
                idx = [i for i, n in enumerate(book.names) if n.startswith("mm")]
                sel = (res.days >= day_no("2025-03-01")) & (res.days <= day_no("2025-11-30"))
                print(
                    f"<!-- {method} 板貼りの重みの平均(2025-03〜11): {res.weights[sel][:, idx].sum(1).mean():.4f} -->"
                )


if __name__ == "__main__":
    main()
