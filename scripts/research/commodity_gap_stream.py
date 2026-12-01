# ruff: noqa: E501
# {
#   "責務": {"commodity_gap_stream": "BTC・ETHの週末の動き→豪ドル円の再開後ギャップの未解消分の取引を、部品 WeekendGapDecider で日損益の流れにして CSV に保存し、研究の一括計算(commodity_gap.evaluate)と一致するかも確かめる"},
#   "補足": ["仕様は結果を見る前に決めた既定(min_n=30、しきい値10bp、費用2bp、再開後1分に入り60分保有)で、設計書に凍結して書く", "使い方: python3 -I commodity_gap_stream.py 出力CSV"]
# }
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import commodity_gap as G  # noqa: E402
import commodity_lib as L  # noqa: E402

from fx_trader.integration.streams import save_streams, streams_from_trades  # noqa: E402
from fx_trader.strategies.weekend_gap import GapSettings, WeekendGapDecider  # noqa: E402

if __name__ == "__main__":
    target = L.db_1m("fxcm", "AUD_JPY")
    streams = []
    for nm in ("BTCUSDT", "ETHUSDT"):
        tok = L.binance_1m("spot", nm)
        ev = G.events_minute(*target, *tok, "weekend", 1, 60)
        dec = WeekendGapDecider(GapSettings(min_n=30, thr_bp=10.0, cost_bp=2.0))
        ts, pnl = [], []
        for o, gap, x, post in ev:
            d = dec.decide(x, gap)
            n = dec.settle(x, gap, d, post)
            if n is not None:
                ts.append(int(o))
                pnl.append(n)
        ref = G.evaluate(ev, 2.0, 30, 120)["resid_trade"]["thr10"]
        print(
            nm,
            "部品の取引数",
            len(pnl),
            "研究の取引数",
            ref["n"],
            "平均bp",
            float(np.mean(pnl)),
            ref["mean_bp"],
        )
        streams.append(
            streams_from_trades(
                f"cmdtok:gap_AUDJPY_{nm}", "cmdtok:gap", np.array(ts, dtype=np.int64) * 60000, pnl
            )
        )
    save_streams(streams, Path(sys.argv[1]))
