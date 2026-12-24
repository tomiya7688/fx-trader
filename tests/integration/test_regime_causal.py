# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
# 日の判定が、将来の日の欠けで過去の判定を変えないことを確かめるテスト。
# 欠けの閾値は、判断する日までの日だけの中央値で決まる必要がある。
import numpy as np

from fx_trader.integration.market_context import rough_context
from fx_trader.integration.regime import daily_features
from fx_trader.macro_context.targets import rough_target

T0 = 0
STEP = 300_000
DAY = 86_400_000
BARS_PER_DAY = 288
DAY_SHIFT = 2 * 3_600_000
SPARSE_FROM = 15  # この日以降は欠けを多くする(将来の日の欠け)
THIN_DAY = 5  # 過去の日のうち、欠けを入れる日(288本の日の中で100本しか残さない)
CHECK_DAYS = 15  # 比べる過去の日数(0〜14日)


# {
#   "責務": {"_masked_close": "5分足の終値を作り、指定の日以降を欠けにした系列を返す(欠けはNaN)"},
#   "引数": {"sparse_from": "この日以降は最初の10本だけ残す(Noneなら欠けなし)"},
#   "戻り値": {"close": "終値の配列(欠けはNaN)"}
# }
def _masked_close(sparse_from):
    rng = np.random.default_rng(1)
    n = 30 * BARS_PER_DAY
    idx = np.arange(n)
    day = (T0 + STEP * idx + DAY_SHIFT) // DAY
    first = np.searchsorted(day, day, side="left")
    pos = idx - first  # 日の中の位置
    keep = np.ones(n, dtype=bool)
    keep &= ~((day == THIN_DAY) & (pos >= 100))
    if sparse_from is not None:
        keep &= ~((day >= sparse_from) & (pos >= 10))
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, n)))
    close[~keep] = np.nan
    return close


# {
#   "責務": {"test_daily_features_past_days_ignore_thin_future_days": "将来の日を欠けさせても、過去の日の実現変動が変わらないことを確かめる"},
#   "処理": ["欠けなしの系列と、将来の日を欠けさせた系列を作る", "既定の呼出し(引数なし)で過去の日の実現変動を比べる"],
#   "引数": [], "戻り値": []
# }
def test_daily_features_past_days_ignore_thin_future_days():
    full = _masked_close(None)
    thin = _masked_close(SPARSE_FROM)
    days_a, rv_a, _, _ = daily_features(T0, STEP, full)
    days_b, rv_b, _, _ = daily_features(T0, STEP, thin)
    assert np.array_equal(days_a[:CHECK_DAYS], days_b[:CHECK_DAYS])
    np.testing.assert_array_equal(rv_a[:CHECK_DAYS], rv_b[:CHECK_DAYS])


# {
#   "責務": {"test_market_context_and_targets_ignore_thin_future_days": "市場側の場面と対象の荒さが、将来の日の欠けで過去の日だけ変わらないことを確かめる"},
#   "処理": ["欠けなし・将来欠けの2系列で rough_context と rough_target を求める", "過去の日の場面・印を比べる"],
#   "引数": [], "戻り値": []
# }
def test_market_context_and_targets_ignore_thin_future_days():
    full = _masked_close(None)
    thin = _masked_close(SPARSE_FROM)
    _, level_a, label_a = rough_context(T0, STEP, full)
    _, level_b, label_b = rough_context(T0, STEP, thin)
    np.testing.assert_array_equal(level_a[:CHECK_DAYS], level_b[:CHECK_DAYS])
    np.testing.assert_array_equal(label_a[:CHECK_DAYS], label_b[:CHECK_DAYS])
    _, lrv_a, lev_a = rough_target(T0, STEP, full)
    _, lrv_b, lev_b = rough_target(T0, STEP, thin)
    np.testing.assert_array_equal(lrv_a[:CHECK_DAYS], lrv_b[:CHECK_DAYS])
    np.testing.assert_array_equal(lev_a[:CHECK_DAYS], lev_b[:CHECK_DAYS])


# {
#   "責務": {"test_daily_features_leading_empty_days_are_nan": "有効な収益が0件の先頭の日は、実現変動をNaNにすることを確かめる"},
#   "処理": ["先頭3日分(288本×3)の終値をNaNにした系列を作る", "daily_features の先頭3日の実現変動がNaNであることを確かめる"],
#   "引数": [], "戻り値": []
# }
def test_daily_features_leading_empty_days_are_nan():
    close = _masked_close(None)
    close[: 3 * BARS_PER_DAY] = np.nan
    _, rv, _, _ = daily_features(T0, STEP, close)
    assert np.all(np.isnan(rv[:3]))
