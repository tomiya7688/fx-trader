"""R18の測定の部品の検査(合成データ)。"""

import importlib.util
from pathlib import Path

import numpy as np

from fx_trader.flows import xlag

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "r18", ROOT / "scripts/research/r18_concentration.py"
)
r18 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r18)

CFG = {
    "slip_bp": 1.0,
    "test_start": "2026-02-01",
    "test_end": "2026-02-11",
}
RULE = {"vol_quantile": 1.0, "move_quantile": 0.5}


# {"責務": "検査用の1銘柄の表を作る",
#  "処理": ["検証前と検証中の合図を並べる"],
#  "引数": {"times": "合図の秒の列", "pnl": "費用前の値幅の列", "move": "向きの動きの列"},
#  "戻り値": "列の辞書"}
def _table(times, pnl, move):
    n = len(times)
    t = np.asarray(times, np.int64)
    return {
        "signal_s": t,
        "entry_s": t + 2,
        "way": np.ones(n),
        "hold": np.full(n, 60),
        "pnl_bp": np.asarray(pnl, float),
        "vol1h": np.ones(n),
        "lead_move60": np.asarray(move, float),
    }


def test_account_uses_pre_period_quantile_and_one_position():
    start = r18.epoch("2026-02-01")
    pre = [start - 1000, start - 900, start - 800]
    # 2件目は1件目の建玉の間。3件目は動きが分位より小さい
    test = [start + 100, start + 120, start + 1000, start + 2000]
    table = _table(pre + test, [0, 0, 0, 10, 20, 30, 40], [1, 2, 3, 5, 5, 1, 5])
    a = r18.account({"X": table}, {"X": 3.0}, RULE, 60, CFG)
    assert a["net"].tolist() == [10 - 7, 40 - 7]
    assert a["trades"][0] == 2
    # 検証期間の行を書き換えても、分位(合図の選び方)は変わらない
    table["lead_move60"][-1] = 100.0
    b = r18.account({"X": table}, {"X": 3.0}, RULE, 60, CFG)
    assert b["signal_s"].tolist() == a["signal_s"].tolist()


def test_drop_top_days():
    daily, trades = r18.drop_top_days(np.array([1.0, 5.0, -2.0, 3.0]), np.ones(4), 2)
    assert daily.tolist() == [1.0, 0.0, -2.0, 0.0]
    assert trades.tolist() == [1.0, 0.0, 1.0, 0.0]


def test_round_trip_cost_recovers_spread_under_drift():
    count = 2000
    seconds = np.arange(count)
    mid = 1000.0 * (1.0 + 1e-6 * seconds)  # 一方向の値動き
    half = 8e-4  # 片側8bp
    t_ms = np.concatenate([seconds * 1000 + 100, seconds * 1000 + 200])
    price = np.concatenate([mid * (1 + half), mid * (1 - half)])
    side = np.concatenate([np.ones(count), -np.ones(count)])
    order = np.argsort(t_ms, kind="stable")
    sides = xlag.by_side((t_ms[order], price[order], side[order]), 0, count)
    sec, cost = r18.round_trip_cost(np.arange(10, 1500, 50), sides, 0, count, 60, 500, 10)
    assert sec.size > 0
    assert np.allclose(cost, 16.0, atol=0.05)
