import numpy as np
import pytest

from fx_trader.models import MINUTE_MS
from fx_trader.predict import rating
from fx_trader.predict.rating import (
    MA_NAMES,
    OSCILLATOR_NAMES,
    bucket_bars,
    ma_votes,
    oscillator_votes,
    rating_values,
)
from fx_trader.predict.series import Series

# 2024-01-02の0時(UTC)。5分、15分、60分の区切りの始まり
START = 1_704_153_600_000
NAN = float("nan")


# {
#   "責務": {"make_series": "終値の列から、合成の1分足を作る"},
#   "処理": ["高値と安値を終値の上下0.01にする"],
#   "引数": {"close": "終値の列", "start_ms": "最初の足の開始"},
#   "戻り値": {"series": "途中に抜けのない1分足"}
# }
def make_series(close, start_ms=START):
    close = np.asarray(close, dtype=np.float64)
    ts = start_ms + np.arange(len(close), dtype=np.int64) * MINUTE_MS
    return Series(ts, close.copy(), close + 0.01, close - 0.01, close, np.full(len(close), 0.002))


# {
#   "責務": {"random_series": "乱数の値動きの1分足を作る"},
#   "処理": ["対数の変化を積み上げる"],
#   "引数": {"count": "足の数", "seed": "乱数の種"},
#   "戻り値": {"series": "1分足"}
# }
def random_series(count, seed=1):
    steps = np.random.default_rng(seed).normal(0, 3e-4, count)
    return make_series(100 * np.exp(np.cumsum(steps)))


# {
#   "責務": {"end_of": "指定の数の区切りが終わる時刻を返す"},
#   "処理": ["区切りの長さを掛けて最初の時刻に足す"],
#   "引数": {"count": "区切りの数", "minutes": "区切りの分"},
#   "戻り値": {"ms": "エポックミリ秒の1要素の配列"}
# }
def end_of(count, minutes=5):
    return np.array([START + count * minutes * MINUTE_MS])


# {
#   "責務": {
#     "test_bucket_bars_uses_buckets_with_any_bar":
#       "足がある区切りだけを作ることを確認する"
#   },
#   "処理": ["抜けのある足をまとめて、値と区切りの開始を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_bucket_bars_uses_buckets_with_any_bar():
    full = make_series([1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 10.0, 11.0])
    # 2つ目の区切り(5分から9分)の足を全部抜き、1つ目は1本抜く
    keep = np.array([0, 1, 3, 4, 10])
    series = Series(*(getattr(full, name)[keep] for name in full.__dataclass_fields__))
    bars = bucket_bars(series, 5)
    assert bars.ts_ms.tolist() == [START, START + 10 * MINUTE_MS]
    assert bars.open.tolist() == [1.0, 11.0]
    assert bars.high.tolist() == [5.01, 11.01]
    assert bars.low.tolist() == [0.99, 10.99]
    assert bars.close.tolist() == [4.0, 11.0]
    assert len(bucket_bars(make_series([]), 5).ts_ms) == 0


# {
#   "責務": {
#     "test_rating_is_positive_in_a_steady_rise":
#       "上がり続ける価格で値が正になることを確認する"
#   },
#   "処理": ["加速して上がる価格で、移動平均の票と値を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_rating_is_positive_in_a_steady_rise():
    series = make_series(100 * 1.0005 ** np.arange(260 * 5))
    votes = ma_votes(bucket_bars(series, 5))
    assert votes.shape == (260, len(MA_NAMES))
    assert votes[-1].tolist() == [1.0] * len(MA_NAMES)
    assert rating_values(series, end_of(260), 5)[0] > 0


# {
#   "責務": {
#     "test_rating_is_negative_in_a_steady_fall":
#       "下がり続ける価格で値が負になることを確認する"
#   },
#   "処理": ["加速して下がる価格で、移動平均の票と値を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_rating_is_negative_in_a_steady_fall():
    series = make_series(200 - 100 * 1.0005 ** np.arange(260 * 5))
    votes = ma_votes(bucket_bars(series, 5))
    assert votes[-1].tolist() == [-1.0] * len(MA_NAMES)
    assert rating_values(series, end_of(260), 5)[0] < 0


# {
#   "責務": {"test_flat_prices_are_neutral": "値動きがなければ全部の票が中立になることを確認する"},
#   "処理": ["一定の価格の票と値を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_flat_prices_are_neutral():
    series = make_series(np.full(260 * 5, 151.237))
    bars = bucket_bars(series, 5)
    assert ma_votes(bars)[-1].tolist() == [0.0] * len(MA_NAMES)
    assert oscillator_votes(bars)[-1].tolist() == [0.0] * len(OSCILLATOR_NAMES)
    assert rating_values(series, end_of(260), 5)[0] == 0


# {
#   "責務": {"test_indicator_names": "指標の組の中身を確認する"},
#   "処理": ["列の名前の一覧を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_indicator_names():
    averages = [f"{kind}{n}" for kind in ("sma", "ema") for n in (10, 20, 30, 50, 100, 200)]
    assert MA_NAMES == (*averages, "hma9", "ichimoku")
    assert OSCILLATOR_NAMES == (
        "rsi",
        "stochastic",
        "cci",
        "adx",
        "awesome",
        "momentum",
        "macd",
        "stochastic_rsi",
        "williams",
        "bull_bear",
        "ultimate",
    )


# {
#   "責務": {
#     "test_votes_without_values_are_nan":
#       "指標の値が作れない行の票がnanになることを確認する"
#   },
#   "処理": ["短い足の票を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_votes_without_values_are_nan():
    bars = bucket_bars(random_series(60 * 5), 5)
    averages, oscillators = ma_votes(bars), oscillator_votes(bars)
    assert np.isnan(averages[0]).all() and np.isnan(oscillators[0]).all()
    assert np.isnan(averages[:, MA_NAMES.index("sma200")]).all()
    # 10本の平均は10本目から
    column = averages[:, MA_NAMES.index("sma10")]
    assert np.isnan(column[:9]).all() and np.isfinite(column[9:]).all()
    # 一目均衡表の先行スパンは、52本の値を26本後に使う
    cloud = averages[:, MA_NAMES.index("ichimoku")]
    assert np.isnan(cloud[:77]).all() and np.isfinite(cloud[77:]).all()
    assert len(ma_votes(bucket_bars(make_series([]), 5))) == 0
    assert oscillator_votes(bucket_bars(make_series([]), 5)).shape == (0, len(OSCILLATOR_NAMES))


# {
#   "責務": {"test_votes_do_not_use_later_bars": "後の足がない場合と同じ票になることを確認する"},
#   "処理": ["途中までの足の票と、全部の足の票の先頭を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_votes_do_not_use_later_bars():
    bars = bucket_bars(random_series(400 * 5), 5)
    head = Series(*(getattr(bars, name)[:300] for name in bars.__dataclass_fields__))
    for votes in (ma_votes, oscillator_votes):
        np.testing.assert_array_equal(votes(head), votes(bars)[:300])


# {
#   "責務": {"patched_votes": "指標の値を差し替えて、1つの指標の最後の票を返す"},
#   "処理": ["値を作る関数を、指定の列を返す関数にする", "票の最後の行の指定の列を取り出す"],
#   "引数": {
#     "monkeypatch": "pytestの差し替え", "name": "指標の列の名前",
#     "values": "関数の名前と、返す列か列の組"
#   },
#   "戻り値": {"vote": "最後の行の票"}
# }
def patched_votes(monkeypatch, name, values):
    length = 4

    # {
    #   "責務": {"pad": "短い列を、最初の値で前へ伸ばす"},
    #   "処理": ["足の数の長さにする"],
    #   "引数": {"column": "末尾の値の列"},
    #   "戻り値": {"array": "足の数の長さの列"}
    # }
    def pad(column):
        return np.array([column[0]] * (length - len(column)) + list(column), dtype=np.float64)

    for function, result in values.items():
        if isinstance(result, tuple):
            fixed = tuple(pad(column) for column in result)
        else:
            fixed = pad(result)
        monkeypatch.setattr(rating, function, lambda *args, fixed=fixed: fixed)
    bars = make_series([100.0] * length)
    return oscillator_votes(bars)[-1, OSCILLATOR_NAMES.index(name)]


# {
#   "責務": {"test_oscillator_rules": "指標ごとの条件の境目で票が決まることを確認する"},
#   "処理": ["指標の値を差し替えて、最後の票を調べる"],
#   "引数": {
#     "monkeypatch": "pytestの差し替え", "name": "指標", "values": "差し替える値",
#     "vote": "期待する票"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("name", "values", "vote"),
    [
        ("rsi", {"rsi": [25, 29]}, 1),
        ("rsi", {"rsi": [25, 30]}, 0),
        ("rsi", {"rsi": [29, 25]}, 0),
        ("rsi", {"rsi": [75, 71]}, -1),
        ("rsi", {"rsi": [75, 70]}, 0),
        ("rsi", {"rsi": [71, 75]}, 0),
        ("rsi", {"rsi": [NAN, 25]}, NAN),
        ("stochastic", {"_stochastic": ([19], [10])}, 1),
        ("stochastic", {"_stochastic": ([20], [10])}, 0),
        ("stochastic", {"_stochastic": ([10], [10])}, 0),
        ("stochastic", {"_stochastic": ([81], [90])}, -1),
        ("stochastic", {"_stochastic": ([80], [90])}, 0),
        ("stochastic", {"_stochastic": ([90], [81])}, 0),
        ("cci", {"_cci": [-150, -101]}, 1),
        ("cci", {"_cci": [-150, -100]}, 0),
        ("cci", {"_cci": [-101, -150]}, 0),
        ("cci", {"_cci": [150, 101]}, -1),
        ("cci", {"_cci": [150, 100]}, 0),
        ("cci", {"_cci": [101, 150]}, 0),
        ("adx", {"_directional": ([19, 21], [30], [10])}, 1),
        ("adx", {"_directional": ([19, 21], [10], [30])}, -1),
        ("adx", {"_directional": ([19, 20], [30], [10])}, 0),
        ("adx", {"_directional": ([22, 21], [30], [10])}, 0),
        ("adx", {"_directional": ([19, 21], [20], [20])}, 0),
        # 0を上に交差
        ("awesome", {"_awesome": [-1, -0.5, 0.5]}, 1),
        ("awesome", {"_awesome": [-1, 0, 0.5]}, 1),
        # 0より上で、下がった後に上がる
        ("awesome", {"_awesome": [1, 0.5, 0.8]}, 1),
        ("awesome", {"_awesome": [0.5, 0.8, 0.9]}, 0),
        ("awesome", {"_awesome": [1, 0.5, 0.3]}, 0),
        # 0を下に交差
        ("awesome", {"_awesome": [1, 0.5, -0.5]}, -1),
        # 0より下で、上がった後に下がる
        ("awesome", {"_awesome": [-1, -0.5, -0.8]}, -1),
        ("awesome", {"_awesome": [-0.9, -0.8, -0.5]}, 0),
        ("awesome", {"_awesome": [-0.5, -0.8, -0.9]}, 0),
        ("awesome", {"_awesome": [NAN, -0.5, 0.5]}, NAN),
        ("momentum", {"_momentum": [1, 2]}, 1),
        ("momentum", {"_momentum": [2, 1]}, -1),
        ("momentum", {"_momentum": [1, 1]}, 0),
        ("macd", {"macd": ([2], [1], [1])}, 1),
        ("macd", {"macd": ([1], [2], [-1])}, -1),
        ("macd", {"macd": ([1], [1], [0])}, 0),
        # 終値は100。流れの線が上なら下降の流れ
        ("stochastic_rsi", {"_trend_line": [101], "_stochastic_rsi": ([10], [5])}, 1),
        ("stochastic_rsi", {"_trend_line": [99], "_stochastic_rsi": ([10], [5])}, 0),
        ("stochastic_rsi", {"_trend_line": [101], "_stochastic_rsi": ([20], [5])}, 0),
        ("stochastic_rsi", {"_trend_line": [101], "_stochastic_rsi": ([5], [10])}, 0),
        ("stochastic_rsi", {"_trend_line": [99], "_stochastic_rsi": ([90], [95])}, -1),
        ("stochastic_rsi", {"_trend_line": [101], "_stochastic_rsi": ([90], [95])}, 0),
        ("stochastic_rsi", {"_trend_line": [99], "_stochastic_rsi": ([80], [95])}, 0),
        ("stochastic_rsi", {"_trend_line": [NAN], "_stochastic_rsi": ([10], [5])}, NAN),
        ("williams", {"_williams": [-90, -81]}, 1),
        ("williams", {"_williams": [-90, -80]}, 0),
        ("williams", {"_williams": [-81, -90]}, 0),
        ("williams", {"_williams": [-10, -19]}, -1),
        ("williams", {"_williams": [-10, -20]}, 0),
        ("williams", {"_williams": [-19, -10]}, 0),
        ("bull_bear", {"_trend_line": [99], "_bull_bear": ([1, 1], [-2, -1])}, 1),
        ("bull_bear", {"_trend_line": [99], "_bull_bear": ([1, 1], [-1, -2])}, 0),
        ("bull_bear", {"_trend_line": [99], "_bull_bear": ([1, 1], [-1, 0])}, 0),
        ("bull_bear", {"_trend_line": [101], "_bull_bear": ([1, 1], [-2, -1])}, 0),
        ("bull_bear", {"_trend_line": [101], "_bull_bear": ([2, 1], [-1, -1])}, -1),
        ("bull_bear", {"_trend_line": [101], "_bull_bear": ([1, 2], [-1, -1])}, 0),
        ("bull_bear", {"_trend_line": [101], "_bull_bear": ([1, 0], [-1, -1])}, 0),
        ("bull_bear", {"_trend_line": [99], "_bull_bear": ([2, 1], [-1, -1])}, 0),
        ("ultimate", {"_ultimate": [71]}, 1),
        ("ultimate", {"_ultimate": [70]}, 0),
        ("ultimate", {"_ultimate": [29]}, -1),
        ("ultimate", {"_ultimate": [30]}, 0),
    ],
)
def test_oscillator_rules(monkeypatch, name, values, vote):
    np.testing.assert_equal(patched_votes(monkeypatch, name, values), float(vote))


# {
#   "責務": {"test_moving_average_rule": "価格が移動平均より上なら買い、下なら売りを確認する"},
#   "処理": ["最後の足だけを動かして、全部の単純移動平均の票を調べる"],
#   "引数": {"last": "最後の終値", "vote": "期待する票"},
#   "戻り値": []
# }
@pytest.mark.parametrize(("last", "vote"), [(101.0, 1.0), (99.0, -1.0), (100.0, 0.0)])
def test_moving_average_rule(last, vote):
    votes = ma_votes(make_series([100.0] * 220 + [last]))
    assert votes[-1, : MA_NAMES.index("hma9")].tolist() == [vote] * 12


# {
#   "責務": {"test_ichimoku_rule": "一目均衡表の4つの条件がそろう時だけ票が出ることを確認する"},
#   "処理": ["線の値を差し替えて、1つずつ条件を外す"],
#   "引数": {
#     "monkeypatch": "pytestの差し替え", "lines": "転換線、基準線、先行スパン1、2",
#     "vote": "期待する票"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("lines", "vote"),
    [
        # 終値は100
        ((99, 98, 97, 96), 1),
        ((99, 98, 97, 97), 0),
        ((99, 98, 98, 96), 0),
        ((98, 98, 97, 96), 0),
        ((100, 98, 97, 96), 0),
        ((101, 102, 103, 104), -1),
        ((101, 102, 103, 103), 0),
        ((101, 102, 102, 104), 0),
        ((102, 102, 103, 104), 0),
        ((100, 102, 103, 104), 0),
    ],
)
def test_ichimoku_rule(monkeypatch, lines, vote):
    fixed = tuple(np.full(3, value, dtype=np.float64) for value in lines)
    monkeypatch.setattr(rating, "_ichimoku", lambda *args: fixed)
    assert ma_votes(make_series([100.0] * 3))[-1, MA_NAMES.index("ichimoku")] == vote


# {
#   "責務": {
#     "test_formulas_match_plain_definitions":
#       "指標の式が定義どおりの値になることを確認する"
#   },
#   "処理": ["乱数の足の最後の位置で、1本ずつ計算した値と比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_formulas_match_plain_definitions():
    bars = random_series(200)
    high, low, close = bars.high, bars.low, bars.close

    # {
    #   "責務": {"weighted": "指定の位置で終わる加重移動平均を返す"},
    #   "処理": ["新しい値ほど大きい重みで平均する"],
    #   "引数": {"values": "値の列", "n": "本数", "end": "最後の位置"},
    #   "戻り値": {"mean": "平均"}
    # }
    def weighted(values, n, end):
        return sum((k + 1) * values[end - n + 1 + k] for k in range(n)) / (n * (n + 1) / 2)

    last = len(close) - 1
    raw = {end: 2 * weighted(close, 4, end) - weighted(close, 9, end) for end in range(190, 200)}
    assert rating._hull(close, 9)[last] == pytest.approx(weighted(raw, 3, last), rel=1e-12)

    typical = (high + low + close) / 3
    window = typical[-20:]
    expected = (window[-1] - window.mean()) / (0.015 * np.abs(window - window.mean()).mean())
    assert rating._cci(high, low, close)[last] == pytest.approx(expected, rel=1e-9)

    median = (high + low) / 2
    expected = median[-5:].mean() - median[-34:].mean()
    assert rating._awesome(high, low)[last] == pytest.approx(expected, abs=1e-12)

    assert rating._momentum(close)[last] == close[last] - close[last - 10]

    average = {}
    for n in (7, 14, 28):
        rows = range(last - n + 1, last + 1)
        pressure = sum(close[i] - min(low[i], close[i - 1]) for i in rows)
        reach = sum(max(high[i], close[i - 1]) - min(low[i], close[i - 1]) for i in rows)
        average[n] = pressure / reach
    expected = 100 * (4 * average[7] + 2 * average[14] + average[28]) / 7
    assert rating._ultimate(high, low, close)[last] == pytest.approx(expected, rel=1e-9)

    top, bottom = high[-14:].max(), low[-14:].min()
    expected = -100 * (top - close[last]) / (top - bottom)
    assert rating._williams(high, low, close)[last] == pytest.approx(expected, rel=1e-9)

    # {
    #   "責務": {"middle": "指定の位置で終わる区間の、高値と安値の中間を返す"},
    #   "処理": ["最大の高値と最小の安値を平均する"],
    #   "引数": {"n": "本数", "end": "最後の位置"},
    #   "戻り値": {"price": "中間の価格"}
    # }
    def middle(n, end):
        return (high[end - n + 1 : end + 1].max() + low[end - n + 1 : end + 1].min()) / 2

    conversion, base, lead_a, lead_b = rating._ichimoku(high, low)
    assert conversion[last] == pytest.approx(middle(9, last))
    assert base[last] == pytest.approx(middle(26, last))
    assert lead_a[last] == pytest.approx((middle(9, last - 26) + middle(26, last - 26)) / 2)
    assert lead_b[last] == pytest.approx(middle(52, last - 26))

    k_values = [
        100
        * (close[i] - low[i - 13 : i + 1].min())
        / (high[i - 13 : i + 1].max() - low[i - 13 : i + 1].min())
        for i in range(last - 4, last + 1)
    ]
    smooth = [np.mean(k_values[i : i + 3]) for i in range(3)]
    k, d = rating._stochastic(high, low, close)
    assert k[last] == pytest.approx(smooth[-1])
    assert d[last] == pytest.approx(np.mean(smooth))


# {
#   "責務": {
#     "test_rating_averages_the_two_groups":
#       "値が組の平均の平均で、値なしを除くことを確認する"
#   },
#   "処理": ["票を差し替えて値を調べる", "片方の組に値がない場合を調べる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_rating_averages_the_two_groups(monkeypatch):
    series = random_series(210 * 5)
    averages = np.tile([1.0, 1.0, NAN, 0.0], (210, 1))
    oscillators = np.tile([-1.0, 0.0, NAN], (210, 1))
    monkeypatch.setattr(rating, "ma_votes", lambda bars: averages)
    monkeypatch.setattr(rating, "oscillator_votes", lambda bars: oscillators)
    assert rating_values(series, end_of(210), 5)[0] == pytest.approx((2 / 3 - 0.5) / 2)
    monkeypatch.setattr(rating, "oscillator_votes", lambda bars: np.full((210, 3), NAN))
    assert np.isnan(rating_values(series, end_of(210), 5)[0])


# {
#   "責務": {"test_rating_needs_200_bars": "区切りが200本に満たない時刻はnanになることを確認する"},
#   "処理": ["199本と200本の区切りの前後の時刻を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_rating_needs_200_bars():
    series = random_series(260 * 5)
    full = end_of(200)[0]
    ts = np.array([START - MINUTE_MS, START, full - MINUTE_MS, full, full + MINUTE_MS])
    values = rating_values(series, ts, 5)
    assert np.isnan(values[:3]).all()
    assert np.isfinite(values[3:]).all()
    assert (np.abs(values[3:]) <= 1).all()
    assert np.isnan(rating_values(make_series([]), ts, 5)).all()
    assert rating_values(series, np.array([], dtype=np.int64), 5).shape == (0,)


# {
#   "責務": {
#     "test_rating_ignores_later_bars":
#       "予測の時刻より後の足で値が変わらないことを確認する"
#   },
#   "処理": ["後の足を大きく変える", "時刻以前の値が同じで、後の値が変わることを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_rating_ignores_later_bars():
    series = random_series(300 * 5)
    cut = 1200
    close = series.close.copy()
    close[cut:] = close[cut:] * np.linspace(1.01, 1.2, len(close) - cut)
    changed = make_series(close)
    ts = START + np.arange(5, 1501, 5) * MINUTE_MS
    before, after = rating_values(series, ts, 5), rating_values(changed, ts, 5)
    known = ts <= START + cut * MINUTE_MS
    np.testing.assert_array_equal(before[known], after[known])
    assert not np.array_equal(before[~known], after[~known])
    # 後の足がない場合も同じ
    head = make_series(series.close[:cut])
    np.testing.assert_array_equal(rating_values(head, ts[known], 5), before[known])


# {
#   "責務": {"test_rating_ignores_unfinished_bucket": "区切りの途中の足を使わないことを確認する"},
#   "処理": [
#     "区切りの途中の足を大きく変えて、途中の時刻の値が直前の区切りの値と同じことを調べる",
#     "区切りが終わる時刻には、変えた足が使われることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_rating_ignores_unfinished_bucket():
    series = random_series(260 * 15)
    first = 250 * 15
    close = series.close.copy()
    close[first : first + 15] *= 1.2
    changed = make_series(close)
    inside = START + (first + np.arange(0, 15)) * MINUTE_MS
    before, after = rating_values(series, inside, 15), rating_values(changed, inside, 15)
    np.testing.assert_array_equal(before, after)
    assert (after == rating_values(series, end_of(250, 15), 15)[0]).all()
    end = end_of(251, 15)
    assert rating_values(series, end, 15)[0] != rating_values(changed, end, 15)[0]


# {
#   "責務": {
#     "test_flat_stretch_after_movement_keeps_rsi_neutral":
#       "動いた後の横ばいで、RSIとストキャスティクスRSIが丸め誤差で票を出さないことを確認する"
#   },
#   "処理": [
#     "下がる値動きの後に同じ終値を続ける",
#     "横ばいの位置のRSIの票と、ストキャスティクスRSIの票が全部0であることを調べる"
#   ],
#   "引数": {"seed": "乱数の種"},
#   "戻り値": []
# }
@pytest.mark.parametrize("seed", range(5))
def test_flat_stretch_after_movement_keeps_rsi_neutral(seed):
    steps = np.random.default_rng(seed).normal(-2e-4, 3e-4, 120)
    close = np.concatenate([100 * np.exp(np.cumsum(steps)), np.zeros(80)])
    close[120:] = close[119]
    votes = oscillator_votes(make_series(close))
    for name in ("rsi", "stochastic_rsi"):
        column = votes[125:, OSCILLATOR_NAMES.index(name)]
        assert not np.isnan(column).any()
        assert (column == 0).all(), name
