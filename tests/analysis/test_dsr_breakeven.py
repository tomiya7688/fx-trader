"""DSRの試行数の扱いと、呼び出し元の単位の検査(合成データ)。"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from fx_trader.analysis import inference_overfit as io

ROOT = Path(__file__).resolve().parents[2]


# {"責務": "研究のスクリプトを部品として読み込む",
#  "処理": ["ファイルの場所からモジュールを作って実行する"],
#  "引数": {"name": "scripts/research の下のファイル名(拡張子なし)"},
#  "戻り値": "読み込んだモジュール"}
def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/research/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_breakeven_trials_is_last_count_that_passes():
    args = dict(sr_hat=0.35, var_sr=0.013, n=303, skew=0.5, kurt=8.0)
    count = io.dsr_breakeven_trials(**args)
    assert 2 < count < 10**9
    assert io.dsr(args["sr_hat"], count, args["var_sr"], 303, 0.5, 8.0) >= 0.95
    assert io.dsr(args["sr_hat"], count + 1, args["var_sr"], 303, 0.5, 8.0) < 0.95


def test_breakeven_trials_edges():
    # 試行1つでも基準に届かなければ0、試行間のばらつきが0なら何本でも通る
    assert io.dsr_breakeven_trials(0.01, 0.013, 100) == 0
    assert io.dsr_breakeven_trials(0.5, 0.0, 300) == math.inf
    assert io.dsr_breakeven_trials(0.15, 1.0, 300) == 1
    assert io.dsr_breakeven_trials(float("nan"), 0.013, 300) == 0


def test_combine_all_stream_sharpes_use_traded_days_in_eval_period():
    combine = _script("combine_all")
    rng = np.random.default_rng(1)
    days = np.arange(combine.EVAL_FIRST - 100, combine.EVAL_FIRST + 400)
    active = np.zeros((len(days), 3), bool)
    active[::2, 0] = True  # 半分の日だけ建てる流れ
    active[:, 1] = True
    active[:110, 2] = True  # 評価の期間の建てた日が足りない流れ
    pnl = np.where(active, rng.normal(1.0, 10.0, active.shape), 0.0)
    found = combine.stream_sharpes(days, pnl, active)
    expected = [
        io.sharpe_ratio(pnl[(days >= combine.EVAL_FIRST) & active[:, j], j]) for j in (0, 1)
    ]
    assert found == pytest.approx(expected)


def test_recover_sharpe_variance_from_saved_summaries():
    found = _script("dsr_breakeven_run")
    sr, n, skew, kurt, var_sr, trials = 0.345, 303, 0.4, 9.0, 0.013, 216
    saved_psr = io.psr(sr, 0.0, n, skew, kurt)
    saved_dsr = io.dsr(sr, trials, var_sr, n, skew, kurt)
    spread = found.spread_from_psr(sr, saved_psr, n)
    assert spread == pytest.approx(1 - skew * sr + (kurt - 1) / 4 * sr**2, rel=0.01)
    assert found.var_sr_from_dsr(sr, saved_dsr, n, spread, trials) == pytest.approx(
        var_sr, rel=0.01
    )
    days = io.min_track_record_length(sr, 0.0, skew, kurt)
    assert found.spread_from_track(sr, days) == pytest.approx(
        1 - skew * sr + (kurt - 1) / 4 * sr**2
    )
    count = found.breakeven(sr, var_sr, n, spread)
    assert count == pytest.approx(io.dsr_breakeven_trials(sr, var_sr, n, skew, kurt), rel=0.05)


def test_saved_psr_of_one_cannot_be_inverted():
    found = _script("dsr_breakeven_run")
    assert found.spread_from_psr(0.38, 1.0, 303) is None


def test_combine_all_load_skips_combined_results(tmp_path):
    combine = _script("combine_all")
    (tmp_path / "a.csv").write_text("day,stream,pnl_bp,trades\n19600,x,1.5,1\n", encoding="utf-8")
    # 統合の結果は流れの列ではないので、材料に入れない
    (tmp_path / "integration_daily.csv").write_text("day,A,B\n19600,1.0,2.0\n", encoding="utf-8")
    names, *_ = combine.load(tmp_path)
    assert names == ["a:x"]


def test_combine_all_load_skips_unrealistic_assumption_files(tmp_path):
    combine = _script("combine_all")
    body = "day,stream,pnl_bp,trades\n19600,x,1.5,1\n"
    # 手数料0の現物などの、実際には取れない仮定の流れは材料にしない
    for tag in ("real", "ll25_spot_fee0", "crypto_leadlag_multi_fee0", "newB_basis"):
        (tmp_path / f"{tag}.csv").write_text(body, encoding="utf-8")
    (tmp_path / "newB_basis2.csv").write_text(body, encoding="utf-8")
    names, *_ = combine.load(tmp_path)
    assert names == ["newB_basis2:x", "real:x"]


def test_yen_summary_uses_fixed_notional_over_all_days():
    earn = _script("combine_earnings_run")
    # 365日のうち、1日だけ+100bp、翌日に-50bp
    value = np.zeros(365)
    value[10], value[11] = 100.0, -50.0
    found = earn.yen_summary(value, capital=100_000)
    assert found["yen_per_year"] == pytest.approx(500.0)
    assert found["max_drawdown_yen"] == pytest.approx(500.0)
    assert found["worst_day_yen"] == pytest.approx(-500.0)
    assert found["half_loss_probability"] == 0.0


def test_combine_all_stream_sharpes_need_two_streams():
    combine = _script("combine_all")
    days = np.arange(combine.EVAL_FIRST, combine.EVAL_FIRST + 200)
    pnl = np.random.default_rng(2).normal(1.0, 10.0, (200, 1))
    # 1本では試行間の分散が決まらないので、黙ってNaNにしない
    with pytest.raises(ValueError):
        combine.stream_sharpes(days, pnl, np.ones((200, 1), bool))


def test_earnings_run_rejects_zero_draws(monkeypatch):
    earn = _script("combine_earnings_run")
    monkeypatch.setattr("sys.argv", ["combine_earnings_run.py", "--draws", "0"])
    with pytest.raises(SystemExit):
        earn.main()
