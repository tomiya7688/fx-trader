"""版ごとの円の要約が、日番号の期間と対照の欠けを正しく扱うことの検査。"""

import importlib.util
from pathlib import Path

import pandas as pd

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "research" / "pool_yen_summary.py"
_SPEC = importlib.util.spec_from_file_location("pool_yen_summary", _PATH)
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


# {
#   "責務": {"test_cut_day_is_aug_28": "打ち切りの日番号が2026-08-28であることの検査"},
#   "引数": {},
#   "戻り値": []
# }
def test_cut_day_is_aug_28():
    assert str(pd.to_datetime(script.CUT, unit="D").date()) == "2026-08-28"
    assert str(pd.to_datetime(script.Y2024, unit="D").date()) == "2024-01-01"


# {
#   "責務": {"test_load_nulls_reports_missing": "対照の欠けた種を返すことの検査"},
#   "引数": {"tmp_path": "一時の場所"},
#   "戻り値": []
# }
def test_load_nulls_reports_missing(tmp_path):
    (tmp_path / "streams_shift2_clean.csv").write_text(
        f"day,B\n{script.CUT},1\n{script.CUT + 1},9\n", encoding="utf-8"
    )
    nulls, missing = script.load_nulls(tmp_path, "clean", 3)
    assert missing == [1, 3]
    assert len(nulls) == 1
    assert list(nulls[0].index) == [script.CUT]
