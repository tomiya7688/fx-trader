import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_spec = importlib.util.spec_from_file_location(
    "confidence_calibration",
    Path(__file__).parents[2] / "scripts" / "research" / "confidence_calibration.py",
)
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

HOUR = 3_600_000


# {
#   "責務": {"_synthetic": "表示pが過信の合成の予想を作る(真の当たる確率は0.5+(p-0.5)/4)"},
#   "処理": ["1時間ごとの行。一部の行は結果が分かるのが数日後になる"],
#   "引数": {"n": "行数", "seed": "乱数の種"},
#   "戻り値": ["時刻", "表示の確率", "当たり(1/0)", "結果が分かる時刻"]
# }
def _synthetic(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.int64) * HOUR
    p = rng.uniform(0.5, 0.9, n)
    hit = (rng.random(n) < 0.5 + (p - 0.5) / 4).astype(np.int8)
    known = t + HOUR
    known[::7] += 100 * HOUR
    return t, p, hit, known


# {
#   "責務": {
#     "test_unsettled_and_future_results_do_not_change_values":
#       "未決済の行と後の行の結果を変えても較正値は変わらない"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_unsettled_and_future_results_do_not_change_values():
    t, p, hit, known = _synthetic()
    base = cc.walk_forward(t, p, hit, known)
    cut = 2000
    changed = hit.copy()
    # 行cutの時点で未決済の行(過去の行を含む)の結果を全部ひっくり返す
    unsettled = known > t[cut]
    assert unsettled[:cut].any()
    changed[unsettled] = 1 - changed[unsettled]
    other = cc.walk_forward(t, p, changed, known)
    for name in ("platt", "iso", "rate"):
        assert np.array_equal(base[name][: cut + 1], other[name][: cut + 1], equal_nan=True)
    assert not np.array_equal(base["rate"], other["rate"], equal_nan=True)


# {
#   "責務": {
#     "test_warmup_needs_min_settled_rows":
#       "結果の分かった行がMIN_SETTLED未満の間は値を出さない"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_warmup_needs_min_settled_rows():
    t, p, hit, known = _synthetic()
    out = cc.walk_forward(t, p, hit, known)
    ready = np.flatnonzero(np.isfinite(out["iso"]))
    assert ready[0] >= cc.MIN_SETTLED
    assert np.sum(known <= t[ready[0]]) >= cc.MIN_SETTLED
    assert np.isnan(out["platt"][: cc.MIN_SETTLED]).all()


# {
#   "責務": {
#     "test_zero_moves_are_not_used_for_fit":
#       "値動き0の行は当てはめに使わない"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_zero_moves_are_not_used_for_fit():
    t, p, hit, known = _synthetic()
    zero = hit.copy()
    zero[::3] = -1
    flipped = cc.walk_forward(t, p, zero, known)["rate"]
    used = (zero >= 0) & (known <= t[-1] // cc.DAY_MS * cc.DAY_MS)
    assert flipped[-1] == pytest.approx(zero[used].mean())


# {
#   "責務": {
#     "test_calibrators_recover_true_rate":
#       "過信の合成データで2案が真の当たる確率に近づく"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_calibrators_recover_true_rate():
    t, p, hit, known = _synthetic(n=60_000)
    out = cc.walk_forward(t, p, hit, known)
    truth = 0.5 + (p - 0.5) / 4
    late = slice(40_000, None)
    for name in ("platt", "iso"):
        assert np.mean(np.abs(out[name][late] - truth[late])) < 0.02
    assert np.mean(np.abs(p[late] - truth[late])) > 0.1


# {
#   "責務": {
#     "test_fits_match_sklearn_on_weighted_bins":
#       "単調回帰とPlattがscikit-learnの重みつきの結果と一致する"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_fits_match_sklearn_on_weighted_bins():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0.5, 0.95, 80))
    w = rng.integers(1, 50, 80).astype(float)
    y = rng.binomial(w.astype(int), 0.3 + 0.5 * x) / w
    iso = IsotonicRegression().fit_transform(x, y, sample_weight=w)
    assert np.allclose(cc.pava(y, w), iso, atol=1e-9)
    z = np.log(x / (1 - x))
    model = LogisticRegression(C=1e8, tol=1e-10, max_iter=1000).fit(
        np.r_[z, z][:, None],
        np.r_[np.ones(80), np.zeros(80)],
        sample_weight=np.r_[w * y, w - w * y],
    )
    a, b = cc.platt(z, w, w * y)
    assert a == pytest.approx(model.coef_[0, 0], abs=1e-4)
    assert b == pytest.approx(model.intercept_[0], abs=1e-4)


# {
#   "責務": {
#     "test_move_forecast_uses_only_settled_rows":
#       "値幅の見込みは結果の分かった行だけを使う"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_move_forecast_uses_only_settled_rows():
    t, _, _, known = _synthetic(n=300)
    move = np.arange(300, dtype=float)
    m = cc.move_forecast(t, move, known)
    changed = move.copy()
    changed[known > t[200]] += 1000
    assert np.array_equal(m[:201], cc.move_forecast(t, changed, known)[:201], equal_nan=True)
    last = np.flatnonzero(known <= t[200])
    order = last[np.argsort(known[last], kind="stable")]
    assert m[200] == pytest.approx(move[order][-cc.FORECAST_ROWS :].mean())


# {
#   "責務": {
#     "test_prepare_rows_drops_boundary":
#       "決済が期間の終わりと一致する行、またぐ行、最後の行を使わない"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_prepare_rows_drops_boundary():
    t = np.arange(10, dtype=np.int64) * HOUR
    keep, known = cc.prepare_rows(t, HOUR, int(t[6]))
    # 終わりは含まないので、次の行の時刻が終わりより前の行だけが残る
    assert keep == 5
    assert np.array_equal(known, t[1:6])


# {
#   "責務": {
#     "test_prepare_rows_drops_holdout":
#       "t+足が保留の始め以降になる行を使わない"
#   },
#   "引数": {"monkeypatch": "保留の始めを差し替える"},
#   "戻り値": []
# }
def test_prepare_rows_drops_holdout(monkeypatch):
    t = np.arange(10, dtype=np.int64) * HOUR
    monkeypatch.setattr(cc, "confirm_end_ms", lambda: int(t[4]))
    keep, _ = cc.prepare_rows(t, HOUR, int(t[9]) + HOUR)
    # t[3]+足は保留の始めと一致するので使わない
    assert keep == 3


# {
#   "責務": {"_daily_file": "1日足の合成の予想ファイルを作る"},
#   "引数": {"path": "出力先", "n": "行数"},
#   "戻り値": ["判断の時刻"]
# }
def _daily_file(path, n):
    t = np.arange(n, dtype=np.int64) * cc.DAY_MS + 15 * HOUR
    rng = np.random.default_rng(5)
    r = np.where(rng.random(n) < 0.8, 0.001, -0.001)
    np.savez(path, t=t, p=np.full(n, 0.8), d=np.ones(n, np.int8), r=r)
    return t


# {
#   "責務": {
#     "test_measure_file_books_yen_on_exit_day":
#       "損益と取引は決済が分かる日、行と採点は判断の日に数え、期間の終わりを含めない"
#   },
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "期間の終わりを差し替える"},
#   "戻り値": []
# }
def test_measure_file_books_yen_on_exit_day(tmp_path, monkeypatch):
    t = _daily_file(tmp_path / "a.npz", 200)
    monkeypatch.setattr(cc, "discovery_end_ms", lambda asset: int(t[150]))
    out = cc.measure_file(tmp_path / "a.npz", cc.DAY_MS, "fx", np.zeros(24), 0, 200)
    decided = np.flatnonzero(out["rows"])
    booked = np.flatnonzero(out["trades"][0])
    assert np.array_equal(booked, decided + 1)
    assert np.array_equal(np.flatnonzero(out["yen"][0]), booked)
    assert np.array_equal(np.flatnonzero(out["scored"]), decided)
    # 決済がt[150](終わり)になる行149は使わない
    assert decided[-1] == 148


# {
#   "責務": {
#     "test_summarize_keeps_calendar_days":
#       "行のない日も残して再標本化し、決済だけの日も落とさない"
#   },
#   "引数": {"monkeypatch": "再標本化に渡る配列の形を記録する"},
#   "戻り値": []
# }
def test_summarize_keeps_calendar_days(monkeypatch):
    days, arms = 100, len(cc.ARMS)
    one = {k: np.zeros((arms, days)) for k in ("yen", "trades", "brier")}
    one |= {"rows": np.zeros(days), "scored": np.zeros(days)}
    one["bins"] = np.zeros((arms, len(cc.EDGES) + 1, 3))
    one["fine"] = np.zeros((cc.BINS, 2 + arms))
    one["fine"][100] = 1.0
    for day in (10, 17, 24):
        one["rows"][day] = one["scored"][day] = 1
        one["yen"][:, day + 7] = 100.0
        one["trades"][:, day + 7] = 1
    seen = []
    real = cc.block_means
    monkeypatch.setattr(cc, "block_means", lambda x: seen.append(x.shape[1]) or real(x, reps=20))
    out = cc.summarize([one])
    # 最初の行の日(10)から最後の決済の日(31)まで
    assert seen == [22, 22]
    assert out["days"] == 22
    assert out["arms"]["raw"]["yen_per_year"] == pytest.approx(300 / (22 / 365.25))


# {
#   "責務": {
#     "test_frame_without_scored_rows_is_reported_as_unevaluated":
#       "評価できる行がない足は、例外にせず未評価と記録する"
#   },
#   "引数": {"tmp_path": "一時フォルダ", "n": "行数(0行と較正に足りない行数)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("n", [1, 80])
def test_frame_without_scored_rows_is_reported_as_unevaluated(tmp_path, n):
    _daily_file(tmp_path / "a.npz", n)
    out = cc.measure_file(tmp_path / "a.npz", cc.DAY_MS, "fx", np.zeros(24), 0, 100)
    assert cc.summarize([out]) == {"files": 1, "rows": 0, "evaluated": False}


# {
#   "責務": {
#     "test_block_means_constant_series":
#       "一定の系列の再標本化の平均は同じ値になる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_block_means_constant_series():
    x = np.full((2, 100), 3.0)
    out = cc.block_means(x, block=20, reps=50, seed=1)
    assert out.shape == (50, 2)
    assert np.allclose(out, 3.0)
