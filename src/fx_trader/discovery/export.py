# {
#   "責務": {"export": "探索で見つけた規則の位置を、日の損益の流れ(integration.streams.Stream)に直してCSVへ保存する"},
#   "補足": ["損益は 位置×先のリターン−費用(bp)。取引の時刻は出た時刻(判断+遅れ+保有)で日に割る"]
# }
from pathlib import Path

import numpy as np

from fx_trader.discovery.dataset import Dataset
from fx_trader.discovery.panel import BIN_MS
from fx_trader.discovery.stats import winsor
from fx_trader.integration.streams import Stream, save_streams, streams_from_trades


# {
#   "責務": {"position_streams": "位置の列から、銘柄ごとの流れ(名前=prefix:銘柄)を作る"},
#   "引数": {"ds": "Dataset", "pos": "位置", "key": "(H,遅れ)", "prefix": "流れの名前の頭", "group": "仲間", "cost": "往復費用(bp)", "symbols": "銘柄名"},
#   "戻り値": {"streams": "Streamの一覧"}
# }
def position_streams(
    ds: Dataset,
    pos,
    key,
    prefix: str,
    group: str,
    cost: float = 2.0,
    symbols=("BTC", "ETH", "XRP", "SOL"),
) -> list[Stream]:
    H, d = key
    y = winsor(ds.y[key])
    out = []
    for si, s in enumerate(symbols):
        m = (ds.sym == si) & (pos != 0) & np.isfinite(y)
        if m.sum() == 0:
            continue
        ts = ds.ts_ms[m] + (d + H) * BIN_MS
        out.append(streams_from_trades(f"{prefix}:{s}", group, ts, pos[m] * y[m] - cost))
    return out


# {
#   "責務": {"save": "流れをCSVに保存する(integration.streams.save_streams の薄い包み)"},
#   "副作用": {"ファイル": "CSVを書く"}
# }
def save(streams: list[Stream], path: Path) -> None:
    save_streams(streams, Path(path))
