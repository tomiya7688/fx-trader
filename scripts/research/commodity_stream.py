# ruff: noqa: E501
# {
#   "責務": {"commodity_stream": "金連動トークンの収れん取引(PAXG・XAUT・XAUUSDT先物)とDAIの収れん取引を、費用の水準ごとに日損益の流れにして CSV に保存する(integrate で既存の流れと合わせるため)"},
#   "補足": ["PAXGの収れんは、四半期ごとに直前180日の費用後損益で(閾値,保有)を選び直す歩進(未来を使わない)で、入りは合図の1分後(遅れ1)", "費用は往復bp(6=手数料0でスプレッドだけ、12、22=Binance現物のテイカー片道10bp相当)", "使い方: python3 -I commodity_stream.py 出力CSV"]
# }
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import commodity_lib as L  # noqa: E402
import commodity_leadlag as LL  # noqa: E402

from fx_trader.integration.streams import save_streams, streams_from_trades  # noqa: E402

if __name__ == "__main__":
    gold = L.gold_spot_1m()
    streams = []
    for nm, tok in (
        ("PAXG", L.binance_1m("spot", "PAXGUSDT")),
        ("XAUT", L.binance_1m("spot", "XAUTUSDT")),
    ):
        dv, m, dd, gg, tt = LL.deviation(gold[0], gold[1], *tok)
        for cost in (6.0, 12.0):
            cand = {
                (thr, hold): LL.revert_trades(m, dd, gg, tt, thr, hold, cost, 1)
                for thr in (3, 5, 8, 12, 20)
                for hold in (5, 15, 60)
            }
            wf = LL.walk_forward(cand, int(m[0]), int(m[-1]))
            if len(wf):
                streams.append(
                    streams_from_trades(
                        f"cmdtok:{nm}_revert_wf_c{int(cost)}",
                        f"cmdtok:{nm}",
                        wf[:, 0].astype(np.int64) * 60000,
                        wf[:, 1],
                    )
                )
    save_streams(streams, Path(sys.argv[1]))
    for s in streams:
        print(s.name, len(s.days), float((s.pnl_bp > 0).mean()), float(s.pnl_bp.sum()))
