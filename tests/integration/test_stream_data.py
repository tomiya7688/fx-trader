"""コミットした流れの表に、価格の欠陥が残っていないことの検査。"""

from pathlib import Path

import numpy as np
import pytest

from fx_trader.engine.retests import load_streams as rank_streams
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


# {
#   "責務": "1本の流れの表を一時の場所に書く",
#   "処理": "指定の日と損益の行をCSVで書く",
#   "引数": {"folder": "一時の場所", "rows": "日と損益の組"},
#   "戻り値": ["書いたファイル"]
# }
def _table(folder: Path, rows: list[tuple[int, str]]) -> Path:
    path = folder / "x.csv"
    lines = ["stream,group,day,pnl_bp,trades"] + [f"s1,g,{d},{p},1" for d, p in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# 実在の急変の最大(19,477bp)は通し、分割の欠陥(95,000bp以上)と壊れた値は読み込みで止める
@pytest.mark.parametrize("loader", ["integration", "ranking"])
@pytest.mark.parametrize(
    "rows",
    [
        [(100, "95000")],
        [(100, "-31000")],
        [(100, "nan")],
        [(100, "inf")],
        [(100, "16000"), (100, "16000")],
        # 足すと打ち消し合う行も、行ごとに止める
        [(100, "40000"), (100, "-40000")],
    ],
)
def test_loaders_reject_broken_days(tmp_path, loader, rows):
    path = _table(tmp_path, rows)
    with pytest.raises(ValueError, match="s1.*100"):
        load_streams(path) if loader == "integration" else rank_streams(tmp_path)


def test_loaders_accept_real_extreme_day(tmp_path):
    path = _table(tmp_path, [(100, "19477"), (101, "-5000")])
    assert load_streams(path)[0].pnl_bp.max() == 19477.0
    assert float(rank_streams(tmp_path)[0].max().iloc[0]) == 19477.0
