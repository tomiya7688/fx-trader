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
        "close_s": t + 62,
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


def test_fills_split_matches_original_and_keeps_late_exit():
    rng = np.random.default_rng(0)
    count = 5000
    t_ms = np.sort(rng.choice(count * 1000, 900, False))
    price = 100.0 + np.cumsum(rng.normal(0, 0.05, t_ms.size))
    side = rng.choice([1.0, -1.0], t_ms.size)
    sides = xlag.by_side((t_ms, price, side), 0, count)
    index = np.arange(5, 4500, 7)
    way = rng.choice([1.0, -1.0], index.size)
    entry, pnl, sig = xlag.fills_ms_detail(
        index, way, sides, 0, count, 60, 500, 10, exclusive=False
    )
    s, _, e, leave, p, _ = r18.fills_split(index, way, sides, 0, count, 60, 500, 10, 10)
    assert s.tolist() == sig.tolist() and e.tolist() == entry.tolist()
    assert np.allclose(p, pnl)
    assert np.all(leave >= e + 60)
    # 返しの上限を外すと、遅い返しの取引が残る(捨てない)
    s2, *_ = r18.fills_split(index, way, sides, 0, count, 60, 500, 10, 0)
    assert set(s.tolist()) < set(s2.tolist())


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


def test_deflated_skips_cells_without_enough_pre_signals(tmp_path):
    start = r18.epoch("2026-02-01")
    rng = np.random.default_rng(1)
    n = 800
    base = np.concatenate([start - 40000 + np.arange(400) * 90, start + np.arange(400) * 7000])
    cols = {
        "signal_s": base,
        "entry_s": base + 2,
        "way": np.ones(n),
        "pnl_bp": rng.normal(0, 5, n),
        "vol1h": rng.random(n),
        "lead_move60": rng.random(n),
    }
    # (look=3600, thr=24) の保有60秒と180秒だけに行がある。他の升は検証前の合図が0件
    full = {k: np.concatenate([v, v]) for k, v in cols.items()}
    full["hold"] = np.repeat([60, 180], n)
    full["look"] = np.full(2 * n, 3600)
    full["thr"] = np.full(2 * n, 24.0)
    np.savez(tmp_path / "X.npz", **full)
    cfg = {
        "slip_bp": 1.0,
        "test_start": "2026-02-01",
        "test_end": "2026-03-13",
        "look_s": 3600,
        "threshold_bp": 24.0,
    }
    out = r18.deflated(tmp_path, ["X"], {"X": 0.0}, {"a": (1.0, 0.5, 60)}, cfg)
    assert out["設定数"] == 2 * len(r18.sweep.QUANTILES)
    assert 0.0 <= out["a"]["DSR"] <= 1.0
