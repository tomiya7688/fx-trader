"""3規則の前向きの入力(約定の足、ロング/ショート比)が、古い値や気配の足を混ぜないことを確かめます。"""

import importlib.util
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.discovery import forward3 as f3
from fx_trader.discovery.panel import T0_MS

HOUR = 3_600_000
ROOT = Path(__file__).resolve().parents[2]


def _runner():
    spec = importlib.util.spec_from_file_location(
        "disc3_forward_run", ROOT / "scripts" / "research" / "disc3_forward_run.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_latest_closed_uses_only_finished_hour": "その時間が終わった後の判断だけが、その時間の値を使う"},
#   "引数": {},
#   "戻り値": []
# }
def test_latest_closed_uses_only_finished_hour():
    hourly = pd.Series([1.0, 2.0], index=[0, HOUR])
    got = f3.latest_closed(hourly, np.array([HOUR - 1, HOUR, 2 * HOUR]))
    assert np.isnan(got[0])
    assert got[1] == 1.0
    assert got[2] == 2.0


# {
#   "責務": {"test_latest_closed_drops_stale_value": "元の時間が古すぎる値は、前の値で埋めずに欠けにする"},
#   "引数": {},
#   "戻り値": []
# }
def test_latest_closed_drops_stale_value():
    hourly = pd.Series([3.0], index=[0])
    got = f3.latest_closed(hourly, np.array([HOUR, 3 * HOUR, 3 * HOUR + 1, 100 * HOUR]))
    assert got[0] == 3.0
    assert got[1] == 3.0  # 終わってから2時間までは使う
    assert np.isnan(got[2])
    assert np.isnan(got[3])


# {
#   "責務": {"test_stale_crowd_gives_no_position": "比率の取得が止まった後の判断は、クラウドの規則で建てない"},
#   "引数": {},
#   "戻り値": []
# }
def test_stale_crowd_gives_no_position():
    n = 1000
    ts = np.arange(1, n + 1) * HOUR
    rng = np.random.default_rng(0)
    values = rng.normal(1.0, 0.1, 600)
    values[-1] = 5.0  # 最後の値が極端でも、止まった後へ持ち越さない
    hourly = pd.Series(values, index=np.arange(600) * HOUR)
    z = f3.trailing_z(f3.latest_closed(hourly, ts))
    feat = {k: np.zeros(n) for k in ("lvol24", "rg12", "std96", "up96")}
    pos = f3.positions(feat, z)["disc_crowd240"]
    assert pos[599] != 0
    assert (pos[605:] == 0).all()


# {
#   "責務": {"test_load_gmo_reads_trade_bars_only": "気配の足(askとbid)があっても、約定の足の終値と出来高だけを使う"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_load_gmo_reads_trade_bars_only(tmp_path):
    db = tmp_path / "t.sqlite3"
    c = sqlite3.connect(db)
    c.execute(
        "create table bars(source,symbol,timeframe,start_ms,price_type,open,high,low,close,volume)"
    )
    for k, ptype, close, vol in (
        (0, "trade", "100", "2"),
        (0, "ask", "999", None),
        (1, "bid", "888", None),  # 約定の足がない分は、欠けのまま
    ):
        c.execute(
            "insert into bars values('gmo_crypto','BTC','1m',?,?,?,?,?,?,?)",
            (T0_MS + k * f3.BIN_MS, ptype, close, close, close, close, vol),
        )
    c.commit()
    c.close()
    close, vol, n = _runner().load_gmo(db, T0_MS + 3 * f3.BIN_MS, ("BTC",))["BTC"]
    assert close[0] == 100
    assert vol[0] == 2
    assert n[1] == 0
    assert np.isnan(vol[1])


# {
#   "責務": {"test_stale_inputs_are_reported": "約定の足や比率が古いと、理由の一覧を返す。新しければ空"},
#   "引数": {},
#   "戻り値": []
# }
def test_stale_inputs_are_reported():
    run = _runner()
    now = 1000 * HOUR
    fresh = {"BTC": {"trade_ms": now - HOUR, "metrics_ms": now - 40 * HOUR}}
    assert run.stale_inputs(fresh, now) == []
    old = {"BTC": {"trade_ms": now - 20 * HOUR, "metrics_ms": now - 80 * HOUR}}
    assert len(run.stale_inputs(old, now)) == 2
    missing = {"BTC": {"trade_ms": None, "metrics_ms": None}}
    assert len(run.stale_inputs(missing, now)) == 2


# {
#   "責務": {"test_stale_run_keeps_previous_results": "入力が古い時は本体の結果と取引表を上書きしない"},
#   "引数": {"tmp_path": "一時の置き場"},
#   "戻り値": []
# }
def test_stale_run_keeps_previous_results(tmp_path):
    out = tmp_path / "disc3_forward.json"
    out.write_text("old", encoding="utf-8")
    t = pd.DataFrame({"期間": ["前向き"], "net": [1.0]})
    _runner().write_outputs(out, t, {"入力の不足": ["止まっています"]}, main_symbols=True)
    assert out.read_text(encoding="utf-8") == "old"
    assert (tmp_path / "disc3_forward.stale.json").exists()
    assert not (tmp_path / "disc3_trades.csv").exists()
    _runner().write_outputs(out, t, {"入力の不足": []}, main_symbols=True)
    assert out.read_text(encoding="utf-8") != "old"
    assert (tmp_path / "disc3_trades.csv").exists()
    assert not (tmp_path / "disc3_forward.stale.json").exists()  # 古い不足の結果は残さない
