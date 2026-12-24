# {
#   "責務": {"テスト": "測定スクリプトが未来を読まず、事前登録の合否を正しく付けることを確かめる"},
#   "補足": [
#     "合成データだけを使い、実データ（2026-08-29以降を含む価格）は読みません",
#     "乱数は種を固定して、結果を再現できるようにします"
#   ]
# }
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "trend_duration_run.py"
_s = importlib.util.spec_from_file_location("trend_duration_run", _p)
tr = importlib.util.module_from_spec(_s)
_s.loader.exec_module(tr)

CFG_FILE = Path(__file__).resolve().parents[2] / "config" / "trend_duration.toml"


# {
#   "責務": {"_hourly": "テスト用の1時間足の終値の Series を作る"},
#   "引数": {"start": "開始時刻", "values": "終値の配列"},
#   "戻り値": {"s": "1時間ごとの時刻を index にした Series"}
# }
def _hourly(start: str, values) -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq="h")
    return pd.Series(np.asarray(values, dtype=float), index=idx)


# {
#   "責務": {"_closes": "テスト用の、雑音のある価格の配列を作る（種を固定）"},
#   "引数": {"n": "本数", "seed": "乱数の種", "drift": "1本あたりの対数の増分"},
#   "戻り値": {"closes": "価格の配列（先頭は100）"}
# }
def _closes(n: int, seed: int, drift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = drift + 0.01 * rng.standard_normal(n)
    return 100.0 * np.exp(np.cumsum(steps))


def test_to_daily_takes_last_close_per_utc_day():
    # 2日分の1時間足。各日の最後の足の終値が日足になる
    s = _hourly("2024-01-01 00:00", np.arange(48, dtype=float))
    d = tr.to_daily(s)
    assert list(d.values) == [23.0, 47.0]
    assert [str(x.date()) for x in d.index] == ["2024-01-01", "2024-01-02"]


def test_cut_before_excludes_end_day_and_later():
    # end（この日を含まない）より後の価格は読まない
    s = _hourly("2026-08-27 00:00", np.arange(100, dtype=float))
    kept = tr.cut_before(s, "2026-08-29")
    assert kept.index.max() < pd.Timestamp("2026-08-29")
    assert len(kept) == 48


def test_fxcm_mid_reads_only_before_end(tmp_path):
    # キャッシュの未来の足（end 以降）は中値にも入らない
    t = pd.date_range("2026-08-27", periods=72, freq="h").astype("int64") // 10**6
    bid = np.arange(72, dtype=float) + 1
    ask = bid + 0.002
    np.savez(tmp_path / "fxcm_USD_JPY_bid_1h.npz", t=t, c=bid, o=bid, h=bid, l=bid)
    np.savez(tmp_path / "fxcm_USD_JPY_ask_1h.npz", t=t, c=ask, o=ask, h=ask, l=ask)
    mid = tr.hourly_fxcm_mid("USD_JPY", "2026-08-29", cache=tmp_path)
    assert mid.index.max() < pd.Timestamp("2026-08-29")
    assert np.allclose(mid.values, bid[: len(mid)] + 0.001)


def test_align_keeps_common_times_without_nan():
    a = pd.Series([1.0, 2.0, np.nan, 4.0], index=pd.date_range("2024-01-01", periods=4, freq="h"))
    b = pd.Series([5.0, 6.0, 7.0], index=pd.date_range("2024-01-01 01:00", periods=3, freq="h"))
    idx, closes = tr.align([a, b])
    # 共通の時刻は 01:00〜03:00。aの02:00はNaNなので落とし、残りは 01:00 と 03:00
    assert len(idx) == 2
    assert [len(c) for c in closes] == [2, 2]
    assert closes[0].tolist() == [2.0, 4.0]
    assert closes[1].tolist() == [5.0, 7.0]


def test_block_interval_positive_mean_has_positive_lower_bound():
    rng = np.random.default_rng(1)
    diff = 1.0 + 0.1 * rng.standard_normal(400)
    block = np.repeat(np.arange(40), 10)
    st = tr.block_interval(diff, block, n=2000, seed=20261224, alpha=0.05)
    assert st["lower"] > 0
    assert st["upper"] > st["mean"] > st["lower"]


def test_block_interval_is_reproducible_and_zero_mean_covers_zero():
    rng = np.random.default_rng(2)
    diff = rng.standard_normal(400)
    block = np.repeat(np.arange(40), 10)
    a = tr.block_interval(diff, block, n=500, seed=7, alpha=0.05)
    b = tr.block_interval(diff, block, n=500, seed=7, alpha=0.05)
    assert a == b
    assert a["lower"] < 0 < a["upper"]


def test_verdict_insufficient_then_pass_or_fail():
    ok = {"mean": 0.5, "lower": 0.1, "upper": 0.9}
    bad = {"mean": -0.5, "lower": -0.9, "upper": -0.1}
    assert tr.verdict(ok, n=10, blocks=3, min_n=200, min_blocks=20) == "件数不足"
    assert tr.verdict(ok, n=500, blocks=30, min_n=200, min_blocks=20) == "合格"
    assert tr.verdict(bad, n=500, blocks=30, min_n=200, min_blocks=20) == "不合格"


def test_bootstrap_settings_uses_bonferroni_k():
    conf = tr.load_config(CFG_FILE)
    boot = tr.bootstrap_settings(conf, k=12)
    assert boot["k"] == 12 and boot["n"] == 2000 and boot["seed"] == 20261224


def test_config_is_pre_registered_and_stops_before_holdout():
    conf = tr.load_config(CFG_FILE)
    assert conf["end"] == "2026-08-29"
    assert conf["timeframes"]["h1"]["step"] >= 1
    assert set(conf["markets"]) == {"fx", "crypto", "jp", "us"}
    # 版2: 多重性は区画数×3指標（A・B・経過の長さ版C）
    assert conf["version"] == 2 and conf["indicators"] == 3


def test_measure_cell_runs_on_synthetic_closes():
    # 合成の価格(4銘柄・雑音あり)で、区画の測定が最後まで走り、判定の文字を返す
    closes = [_closes(600, seed, drift=0.0) for seed in (11, 12, 13, 14)]
    cfg = tr.config_for(tr.load_config(CFG_FILE)["timeframes"]["d1"])
    boot = {"n": 200, "seed": 20261224, "alpha": 0.05, "min_n": 10, "min_blocks": 2, "k": 2}
    cell = tr.measure_cell(closes, cfg, step=5, block_bars=20, k=3, boot=boot)
    assert cell["rem"]["verdict"] in {"合格", "不合格", "件数不足"}
    assert cell["hold"]["verdict"] in {"合格", "不合格", "件数不足"}
    assert cell["rem_age"]["verdict"] in {"合格", "不合格", "件数不足"}
    assert set(cell["summary"]) >= {"n", "censored", "no_estimate", "mae_model", "mae_baseline"}
