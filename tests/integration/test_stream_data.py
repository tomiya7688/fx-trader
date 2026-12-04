"""コミットした流れの表に、価格の欠陥が残っていないことの検査。"""

from pathlib import Path

import numpy as np
import pytest

from fx_trader.integration.streams import load_streams

_FOLDER = Path(__file__).resolve().parents[2] / "results" / "streams"
# 指数に連動するETFは、倍率1の建玉で1日に30%も損益が出ることはない(出れば足の価格の欠陥)
_ETFS = ("1306.T", "1321.T", "SPY", "QQQ", "IWM")
_LIMIT_BP = 3000.0


# {
#   "責務": {"test_etf_streams_have_no_split_sized_days": "ETFの流れに分割の欠陥がないことの検査"},
#   "引数": {"name": "流れの表のファイル名"},
#   "戻り値": []
# }
@pytest.mark.parametrize("name", ["literature_26plus.csv.gz", "impA_lit_vt.csv.gz"])
def test_etf_streams_have_no_split_sized_days(name):
    streams = [
        s
        for s in load_streams(_FOLDER / name)
        if s.name.removesuffix("_vt").rsplit(":", 1)[-1] in _ETFS
    ]
    assert streams
    worst = {s.name: float(np.abs(s.pnl_bp).max()) for s in streams}
    assert {k: v for k, v in worst.items() if v > _LIMIT_BP} == {}
