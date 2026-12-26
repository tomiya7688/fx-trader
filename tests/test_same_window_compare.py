"""同じ期間の持ち続けと積立てて売る方式の比較（版1）のテスト。

確かめること:
- 事前登録の値（期間・元手・比べる組・固定の版）が、既存の固定の版の設定と一致する
- 期間の終わり（2026-08-29）より後の行を書き換えても、期間の中の損益は変わらない（未来を読まない）
- 積立てて売る方式は、窓の開始日に保存データが無い銘柄を使わない
- 年あたりの円・最大の下げ・1306.T の年率（再現の検査）が手で計算した値と一致する
- 合否は、差の区間の下限が0より大きい時だけ合格になる
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "same_window_compare_run",
    REPO / "scripts" / "research" / "same_window_compare_run.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run)

EPOCH = dt.date(1970, 1, 1)


def _day(text: str) -> int:
    return (dt.date.fromisoformat(text) - EPOCH).days


def _synthetic(first: int, count: int, seed: int) -> dict:
    """決まった乱数の日足（寄り・引け）を作る。窓の外の値を変える試験に使う。"""
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, count)))
    opens = np.concatenate(([closes[0]], closes[:-1]))
    days = np.arange(first, first + count, dtype=np.int64)
    return {"days": days, "opens": opens, "closes": closes, "cost": 0.001, "unit": 1.0}


# --- 設定 ---------------------------------------------------------------


def test_config_matches_the_registered_values() -> None:
    cfg = tomllib.loads((REPO / "config" / "same_window_compare.toml").read_text(encoding="utf-8"))
    run.check_config(cfg)
    assert cfg["start"] == "2021-12-06"
    assert cfg["end"] == "2026-08-29"
    assert cfg["capital_jpy"] == 100000
    assert cfg["pairs"] == {"E1": "A", "E2": "C"}


def test_sell_versions_are_the_registered_fixed_versions() -> None:
    cfg = tomllib.loads((REPO / "config" / "same_window_compare.toml").read_text(encoding="utf-8"))
    jp = tomllib.loads(
        (REPO / "config" / "accumulate_starts_markets.toml").read_text(encoding="utf-8")
    )["fixed_version"]["jp"]
    crypto = tomllib.loads(
        (REPO / "config" / "accumulate_starts.toml").read_text(encoding="utf-8")
    )["fixed_version"]
    assert cfg["e_jp"]["freq"] == jp["freq"] and cfg["e_jp"]["target"] == jp["target"]
    assert cfg["e_jp"]["stop"] == jp["stop"]
    assert cfg["e_crypto"]["freq"] == crypto["freq"]
    assert cfg["e_crypto"]["target"] == crypto["target"]
    assert cfg["e_crypto"]["stop"] == crypto["stop"]


def test_check_config_refuses_a_different_end() -> None:
    cfg = {"end": "2026-08-28", "start": "2021-12-06"}
    try:
        run.check_config(cfg)
    except ValueError:
        return
    raise AssertionError("end が事前登録と違うのに止まらなかった")


# --- 未来を読まない ----------------------------------------------------


def test_rows_after_the_end_do_not_change_the_result() -> None:
    a = _day("2021-12-06")
    b = _day("2026-08-29")
    base = _synthetic(a - 30, b - a + 400, seed=1)
    changed = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}
    later = changed["days"] >= b
    changed["closes"][later] = 1e6
    changed["opens"][later] = 1e6

    for freq, target, stop in (("weekly", 0.10, None), ("monthly", 0.10, -0.30)):
        x = run.sell_leg({"S": base}, freq, target, stop, 100000.0, a, b)
        y = run.sell_leg({"S": changed}, freq, target, stop, 100000.0, a, b)
        assert np.array_equal(x, y)
    hx = run.hold_leg(base, 100000.0, a, b, 0.0)
    hy = run.hold_leg(changed, 100000.0, a, b, 0.0)
    assert np.array_equal(hx, hy)


def test_a_symbol_that_starts_after_the_window_start_is_not_used() -> None:
    a = _day("2021-12-06")
    b = _day("2026-08-29")
    early = _synthetic(a - 30, b - a + 400, seed=2)
    late = _synthetic(a + 90, b - a, seed=3)
    _, used = run.sell_leg_with_count(
        {"early": early, "late": late}, "monthly", 0.10, None, 100000.0, a, b
    )
    assert used == 1


# --- 集計 --------------------------------------------------------------


def test_annual_yen_and_max_drawdown_are_hand_checked() -> None:
    a = 0
    b = 1826  # 365.25 × 5 日
    pnl = np.zeros(b)
    pnl[0], pnl[1], pnl[2], pnl[3] = 100.0, -50.0, -80.0, 10.0
    s = run.summarize(pnl, a, b, years_days=365.25)
    assert s["合計の円"] == -20.0
    assert abs(s["年あたりの円"] - (-20.0 / (b / 365.25))) < 1e-9
    # 累計は 100, 50, -30, -20。山は 100、谷は -30 なので下げは 130
    assert abs(s["最大の下げ"] - 130.0) < 1e-9


def test_cagr_doubling_in_one_year_is_one_hundred_percent() -> None:
    closes = np.array([100.0, 150.0, 200.0])
    value = run.cagr_pct(closes, days=365.25)
    assert abs(value - 100.0) < 1e-9


# --- 判定 ------------------------------------------------------------


def test_pair_judge_passes_only_when_the_lower_bound_is_above_zero() -> None:
    judge = {
        "block_days": 20,
        "bootstrap_n": 2000,
        "bootstrap_seed": 20261227,
        "alpha": 0.05,
        "comparisons": 2,
    }
    n = 1200
    rng = np.random.default_rng(5)
    up = np.full(n, 50.0) + rng.normal(0, 1, n)
    flat = rng.normal(0, 50, n)
    assert run.pair_judge(up, judge)["合格"] is True
    assert run.pair_judge(flat, judge)["合格"] is False


def test_start_override_must_be_before_the_registered_end() -> None:
    run.check_start_override("2021-12-07", "2026-08-29")
    try:
        run.check_start_override("2026-08-29", "2026-08-29")
    except ValueError:
        return
    raise AssertionError("終わり以後の開始日が通った")


# --- 審査の指摘に対する試験（版1の値は変えない） --------------------------


def test_supplement_start_requires_an_explicit_out() -> None:
    try:
        run.output_path(True, None, run.OUT)
    except ValueError:
        pass
    else:
        raise AssertionError("補足の開始日で --out が無いのに通った")


def test_supplement_start_refuses_the_main_output_path() -> None:
    for out in (
        run.OUT,
        Path(str(run.OUT).replace("\\", "/")),
        run.OUT.parent / "." / run.OUT.name,
    ):
        try:
            run.output_path(True, out, run.OUT)
        except ValueError:
            continue
        raise AssertionError(f"補足が主の結果と同じ出力先を通した: {out}")


def test_supplement_start_accepts_another_out_and_main_run_keeps_default() -> None:
    other = run.OUT.parent / "v1_supp_test.json"
    assert run.output_path(True, other, run.OUT) == other
    assert run.output_path(False, None, run.OUT) == run.OUT


def test_reproduction_gate_stops_outside_the_tolerance() -> None:
    assert run.reproduction_passed(17.391, 17.39, 0.01) is True
    assert run.reproduction_passed(17.50, 17.39, 0.01) is False


def test_exit_cost_is_charged_when_carry_is_held_at_the_end() -> None:
    net = np.array([1.0, 2.0, 3.0])
    held = np.array([0.0, 1.0, 1.0])
    cost = np.array([0.001, 0.001, 0.002])
    out = run.r30.charge_exit_at_end(net, held, cost)
    assert np.allclose(out, [1.0, 2.0, 3.0 - 0.002])
    flat = run.r30.charge_exit_at_end(net, np.zeros(3), cost)
    assert np.array_equal(flat, net)
