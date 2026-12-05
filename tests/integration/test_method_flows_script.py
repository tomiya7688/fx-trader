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


# {
#   "責務": {"test_charge_scale_zero_gives_gross_pnl":
#     "費用の倍率を0にすると、建て方を変えずに費用の前の損益になることの検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_charge_scale_zero_gives_gross_pnl():
    spec = importlib.util.spec_from_file_location("method_flows_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ts = np.arange(19_724 * 24, 19_728 * 24, dtype=np.int64) * HOUR
    pos = np.where(np.arange(len(ts)) % 5 < 2, 1.0, -1.0)
    ret = np.linspace(-3.0, 4.0, len(ts))
    net, gross = [], []
    mod.emit(net, "a", "g", ts, pos, ret, 10.0)
    mod.CHARGE_SCALE = 0.0
    mod.emit(gross, "a", "g", ts, pos, ret, 10.0)
    assert np.isclose(gross[0].pnl_bp.sum(), float(np.sum(pos * ret)))
    assert gross[0].pnl_bp.sum() > net[0].pnl_bp.sum()
    assert np.array_equal(gross[0].trades, net[0].trades)
