# ruff: noqa: E501
# {
#   "責務": {"relative_pred_streams": "歩進の予測(自信が上位20%だけ建てる)を、対象×先読みごとの日損益の流れにしてCSVに保存する。基準Bと基準+相対値BRなどモデルごとに別のCSV"},
#   "補足": ["使い方: relative_pred_streams.py fx|cr 予測のフォルダ 出力のプレフィックス モデル名[,モデル名]", "半減期は直前の四半期の成績で選ぶ版(sel)を使う。取引した日だけを流れの稼働日にする"]
# }
import sys
from pathlib import Path

import numpy as np
from relative_lib import GMO_CRYPTO, JPY_PAIRS, cost_of
from relative_report import CR_COST_BP, HOURS, load_variants

from fx_trader.integration.streams import Stream, save_streams
from fx_trader.relative.evaluate import prediction_report

if __name__ == "__main__":
    kind, d, outp = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    models = sys.argv[4].split(",")
    tags = JPY_PAIRS if kind == "fx" else GMO_CRYPTO
    for m in models:
        ss = []
        for hn in ("1h", "4h", "1d"):
            for tag in tags:
                meta = np.load(d / f"meta_{tag}.npz")
                ts, fwd = meta["ts"], meta[f"fwd_{hn}"]
                y = np.where(np.isnan(fwd) | (fwd == 0), np.nan, (fwd > 0).astype(float))
                p = load_variants(d, tag, hn, y, ts)[f"{m}_sel"]
                rep = prediction_report(
                    p, fwd, ts, cost_of(tag) if kind == "fx" else CR_COST_BP, HOURS[hn], (0.2,), 1
                )
                c = rep["cov"].get(0.2)
                if c is None:
                    continue
                keep = c["active"]
                ss.append(
                    Stream(
                        f"rvp{m}{hn}:{tag}",
                        f"rvp_{kind}",
                        c["days"][keep],
                        c["daily"][keep],
                        np.ones(int(keep.sum()), dtype=np.int64),
                    )
                )
        save_streams(ss, Path(f"{outp}_{kind}_{m}.csv"))
        print(kind, m, len(ss), flush=True)
