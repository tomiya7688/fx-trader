"""流れを作る台本の、手元にない外部の日足の扱いの検査。"""

import importlib.util
import sqlite3
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "method_flows_run.py"
HOUR = 3_600_000


# {
#   "責務": {"test_macro_without_external_bars_gives_no_streams":
#     "外部の日足が1本もない場合は、誤りにせず流れを作らないことの検査"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_macro_without_external_bars_gives_no_streams(tmp_path):
    db = tmp_path / "external.sqlite3"
    con = sqlite3.connect(db)
    con.execute("create table bars(source, symbol, start_ms, close)")
    con.commit()
    con.close()
    spec = importlib.util.spec_from_file_location("method_flows_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.AUX_DB = db.as_posix()
    ts = np.arange(19_723 * 24, 19_730 * 24, dtype=np.int64) * HOUR
    price = {k: np.full(len(ts), 100.0) for k in [*mod.FX, *mod.CR]}
    assert mod.fam_macro(ts, price, price) == []
