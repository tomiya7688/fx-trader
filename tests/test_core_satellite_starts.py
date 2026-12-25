"""核と衛星の開始日チェック（scripts/research/core_satellite_starts_run.py）のテスト。

確かめること:
- 事前登録（config/core_satellite_starts.toml）は、版1の格子（9版）・3市場・
  合格線（0.70 と 0）・終わりの日と一致する
- 窓の後の日の値を変えても、窓の結果は変わらない（未来を読まない）
- 開始日より後に始まる銘柄は窓で使わない（元手は使える銘柄の数で等分する）
- 一括の相手は、版の模擬と同じ関数（hold_frac=1.0・目標なし）で作る
- 窓の中の日だけ最小数量（unit_by_day）を切り出して使う
"""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.predict.core_satellite import simulate_core_satellite

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "core_satellite_starts_run",
    REPO / "scripts" / "research" / "core_satellite_starts_run.py",
)
css = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(css)

DAY0 = 19000  # 任意の基準日の日の番号（テスト用）


# {
#   "責務": {"_series": "テスト用の1銘柄の日足（日・寄値・終値・費用・最小数量）を作る"},
#   "処理": ["n 日分の連続した日の番号と、寄値・終値の配列を作り、辞書にまとめる"],
#   "引数": {"n": "日数", "price": "価格（一定）", "first": "最初の日の日の番号"},
#   "戻り値": {"s": "銘柄の日足の辞書（days, opens, closes, cost, unit）"}
# }
def _series(n: int, price: float = 100.0, first: int = DAY0) -> dict:
    days = np.arange(first, first + n, dtype=np.int64)
    closes = np.full(n, price, dtype=float)
    return {"days": days, "opens": closes.copy(), "closes": closes, "cost": 0.0, "unit": 1.0}


# {
#   "責務": {"_cfg": "テスト用の入力（窓の開始日・終わり・元手・版の引数）をまとめる"},
#   "処理": ["窓の開始日・窓の終わり・一括の引数を返す"],
#   "引数": {},
#   "戻り値": {"c": "テスト用の入力の辞書"}
# }
def _cfg() -> dict:
    return {"start": DAY0, "end": DAY0 + 30, "capital": 1000.0}


def test_config_matches_core_grid_and_rules():
    # 事前登録の値が、版1の格子・3市場・合格線・終わりの日と一致する
    sc = tomllib.loads((REPO / "config" / "core_satellite_starts.toml").read_text(encoding="utf-8"))
    core = tomllib.loads((REPO / "config" / "core_satellite.toml").read_text(encoding="utf-8"))
    assert sc["end"] == core["end"]
    assert sc["markets"]["names"] == ["crypto", "jp", "fx"]
    assert len(core["hold_fracs"]) * len(core["rules"]) == core["measure"]["sell_versions"] == 9
    assert sc["judge"]["win_share_min"] == 0.70
    assert sc["judge"]["median_diff_min"] == 0.0
    assert sc["starts"]["window_days"] == 365


def test_window_ignores_rows_after_window_end():
    # 窓の終わり以降の終値を変えても、窓の値は変わらない（先読みなし）
    c = _cfg()
    base = _series(60)
    changed = _series(60)
    changed["closes"][c["end"] - DAY0 :] = 1e6
    changed["opens"][c["end"] - DAY0 :] = 1e6
    kw = dict(hold=0.5, target=0.10, dip=0.10, capital=c["capital"])
    a = css.window_core({"X": base}, c["start"], c["end"], **kw)
    b = css.window_core({"X": changed}, c["start"], c["end"], **kw)
    assert a["net"] == b["net"]
    assert a["maxdd"] == b["maxdd"]


def test_symbol_starting_after_window_start_is_not_used():
    # 開始日より後に始まる銘柄は使わず、元手は使える銘柄だけで等分する
    c = _cfg()
    early = _series(60)
    late = _series(60, first=DAY0 + 5)
    r = css.window_core(
        {"A": early, "B": late},
        c["start"],
        c["end"],
        hold=1.0,
        target=None,
        dip=None,
        capital=c["capital"],
    )
    assert r["n"] == 1
    single = css.window_core(
        {"A": early}, c["start"], c["end"], hold=1.0, target=None, dip=None, capital=c["capital"]
    )
    assert r["net"] == single["net"]


def test_buy_and_hold_uses_the_same_simulation_as_versions():
    # 一括（hold=1.0・目標なし）は、版の模擬と同じ関数の結果と一致する
    c = _cfg()
    s = _series(60, price=100.0)
    s["closes"] = np.linspace(100.0, 150.0, 60)
    s["opens"] = s["closes"].copy()
    win = (s["days"] >= c["start"]) & (s["days"] < c["end"])
    direct = simulate_core_satellite(
        s["days"][win],
        s["opens"][win],
        s["closes"][win],
        slot=c["capital"],
        cost=0.0,
        unit=1.0,
        hold_frac=1.0,
    )
    r = css.window_core(
        {"A": s}, c["start"], c["end"], hold=1.0, target=None, dip=None, capital=c["capital"]
    )
    assert abs(r["net"] - (direct.final_value - direct.invested)) < 1e-9


def test_unit_by_day_is_cut_to_the_window():
    # 窓の外の日の最小数量が大きくても、窓の中の日の数量だけで買える（切り出して使う）
    c = _cfg()
    plain = _series(60)
    big_outside = _series(60)
    unit = np.full(60, 1e9)
    unit[c["start"] - DAY0 : c["end"] - DAY0] = 1.0
    big_outside["unit_by_day"] = unit
    kw = dict(hold=0.0, target=None, dip=None, capital=c["capital"])
    a = css.window_core({"X": plain}, c["start"], c["end"], **kw)
    b = css.window_core({"X": big_outside}, c["start"], c["end"], **kw)
    assert a["net"] == b["net"]
    assert b["maxdd"] <= 0.0
