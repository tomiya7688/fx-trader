"""先行遅行の判定スクリプトの月の境と、12月の予想が作られることを確かめます。"""

import datetime as dt
import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "xlag_ev_run.py"


# {
#   "責務": {"load_script": "判定スクリプトを、モジュールとして読み込む"},
#   "引数": {},
#   "戻り値": ["読み込んだモジュール"]
# }
def load_script():
    spec = importlib.util.spec_from_file_location("xlag_ev_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_month_edges_cover_all_twelve_months": "月の境は13個、12月の終わりは翌年1月1日"},
#   "引数": {},
#   "戻り値": []
# }
def test_month_edges_cover_all_twelve_months():
    mod = load_script()
    edges = mod.month_edges_of(2026)
    assert edges.size == 13
    assert np.all(np.diff(edges) > 0)
    assert edges[0] == int(dt.datetime(2026, 1, 1, tzinfo=dt.UTC).timestamp())
    assert edges[11] == int(dt.datetime(2026, 12, 1, tzinfo=dt.UTC).timestamp())
    assert edges[12] == int(dt.datetime(2027, 1, 1, tzinfo=dt.UTC).timestamp())


# {
#   "責務": {"test_walk_forward_predicts_december": "12月の合図にも予想が付く"},
#   "引数": {},
#   "戻り値": []
# }
def test_walk_forward_predicts_december():
    from fx_trader.flows import ev_model

    mod = load_script()
    edges = mod.month_edges_of(2026)
    rng = np.random.default_rng(0)
    n = 4000
    signal_s = np.sort(rng.integers(edges[0], edges[12] - 1, n))
    close_s = signal_s + 300
    x = rng.normal(size=(n, 3))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.1, n)
    pred = ev_model.walk_forward(x, y, signal_s, close_s, edges, 1.0, 60.0, 50)
    december = (signal_s >= edges[11]) & (signal_s < edges[12])
    assert december.any()
    assert np.isfinite(pred[december]).all()
