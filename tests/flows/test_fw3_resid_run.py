import datetime as dt
import importlib.util
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "research" / "fw3_resid_run.py"
CONFIG = ROOT / "config" / "fw3_resid.toml"


def _load():
    spec = importlib.util.spec_from_file_location("fw3_resid_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rule():
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))


def _prices(rows: int, cols: int, seed: int):
    rng = np.random.default_rng(seed)
    p0 = 100 * np.exp(np.cumsum(rng.normal(scale=1e-3, size=(rows, cols)), axis=0))
    p1 = p0 * np.exp(rng.normal(scale=1e-4, size=(rows, cols)))
    return p0, p1


def test_config_is_consistent():
    """通貨と組が対応し、版は3つ、保有は窓以下の整数時間です。"""
    rule = _rule()
    names = {c for s in rule["symbols"] for c in s.split("_")}
    assert names <= set(rule["currencies"])
    assert len(rule["variants"]) == 3
    for spec in rule["variants"].values():
        assert spec["window_min"] % 60 == 0 and spec["hold_min"] % 60 == 0
        assert all(0 <= h <= 19 for h in spec["anchor_hours"])
        # 返しの時刻(建て+保有+1分)が日本時間5時(UTC 20時)に入らない
        assert max(spec["anchor_hours"]) + spec["hold_min"] // 60 < 20


def test_signals_do_not_use_the_future():
    """先の価格を書き換えても、その前の時刻の標準化した残りは変わりません。"""
    run, rule = _load(), _rule()
    rule["std_window"], rule["std_min_count"] = 40, 20
    p0, p1 = _prices(300, len(rule["symbols"]), 0)
    spec = rule["variants"]["h1"]
    z, _ = run.signals(p0, p1, rule, spec)
    p0b, p1b = p0.copy(), p1.copy()
    p0b[200:] *= 1.5
    p1b[200:] *= 0.5
    zb, _ = run.signals(p0b, p1b, rule, spec)
    assert np.array_equal(z[:200], zb[:200], equal_nan=True)
    assert np.isfinite(z[100:200]).all()


def test_move_is_entry_to_exit_after_hold():
    """値動きは、その行の1分の始値から、保有の後の1分の始値までの対数(bp)です。"""
    run, rule = _load(), _rule()
    p0, p1 = _prices(50, len(rule["symbols"]), 1)
    _, move = run.signals(p0, p1, rule, rule["variants"]["h4"])
    assert np.isclose(move[3, 2], np.log(p1[7, 2] / p1[3, 2]) * 1e4)
    assert np.isnan(move[-1]).all()


def test_cost_grid_uses_canonical_fee_and_widens_when_harsh():
    """費用は手数料の往復0.4bp以上で、辛い版(75%点と滑り1bp)は必ず大きくなります。"""
    run, rule = _load(), _rule()
    med = run.cost_grid(rule, 60, "median", None)
    harsh = run.cost_grid(rule, 60, "p75", 1.0)
    assert med.shape == (len(rule["symbols"]), 24)
    assert (med >= 0.4 - 1e-9).all()
    assert (harsh >= med + 1.0 - 1e-9).all()


def test_daily_sums_by_utc_day():
    """取引は建ての時刻のUTCの日に合計されます。"""
    run = _load()
    day0 = int(dt.datetime(2026, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    days = day0 + np.arange(3) * 86_400_000
    at = np.array([day0 + 1000, day0 + 86_399_000, day0 + 86_400_000 + 5])
    assert run.daily(at, np.array([1.0, 2.0, 4.0]), days).tolist() == [3.0, 4.0, 0.0]


def test_placebo_p_is_small_when_actual_is_far_above_random():
    """実際が無作為の平均より十分に高ければ、割合は下限の1/(回数+1)になります。"""
    run = _load()
    rng = np.random.default_rng(0)
    gross = rng.normal(size=(200, 5))
    eligible = np.ones_like(gross, dtype=bool)
    out = run.placebo(gross, eligible, actual=5.0, draws=50)
    assert out["p"] == 1 / 51
    assert abs(out["random_mean_bp"]) < 0.5


def test_degenerate_pairs_are_excluded_when_floor_is_set():
    """通貨が1つの組にしか現れない組(残りが常に0)は、下限を置くとzがNaNになります。"""
    run, rule = _load(), _rule()
    rule["std_window"], rule["std_min_count"] = 40, 20
    p0, p1 = _prices(300, len(rule["symbols"]), 2)
    spec = rule["variants"]["h1"]
    leaf = [rule["symbols"].index(s) for s in ("CAD_JPY", "CHF_JPY")]
    without, _ = run.signals(p0, p1, rule, spec)
    rule["min_std_bp"] = 1e-6
    with_floor, _ = run.signals(p0, p1, rule, spec)
    assert np.isnan(with_floor[:, leaf]).all()
    other = [i for i in range(len(rule["symbols"])) if i not in leaf]
    assert np.isfinite(with_floor[100:, other]).all()
    assert np.array_equal(with_floor[:, other], without[:, other], equal_nan=True)
