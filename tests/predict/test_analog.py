import numpy as np
import pytest

from fx_trader.models import MINUTE_MS
from fx_trader.predict import analog
from fx_trader.predict.analog import Library, analog_values, build_library
from fx_trader.predict.series import Series

# 2024-01-02(火)の0時(UTC)
START = 1_704_153_600_000
DAY_MS = 86_400_000
HOUR_MS = 3_600_000


# {
#   "責務": {"make_series": "終値の列から、途中に抜けのない合成の1分足を作る"},
#   "処理": ["高値と安値を終値の上下にする"],
#   "引数": {"close": "終値の列", "start_ms": "最初の足の開始"},
#   "戻り値": {"series": "1分足"}
# }
def make_series(close, start_ms=START):
    close = np.asarray(close, dtype=np.float64)
    ts = start_ms + np.arange(len(close), dtype=np.int64) * MINUTE_MS
    return Series(ts, close.copy(), close + 0.01, close - 0.01, close, np.full(len(close), 0.002))


# {
#   "責務": {"random_series": "乱数の値動きの1分足を作る"},
#   "処理": ["対数の変化を積み上げる"],
#   "引数": {"count": "足の数", "seed": "乱数の種", "start_ms": "最初の足の開始"},
#   "戻り値": {"series": "1分足"}
# }
def random_series(count, seed=1, start_ms=START):
    steps = np.random.default_rng(seed).normal(0, 3e-4, count)
    return make_series(100 * np.exp(np.cumsum(steps)), start_ms)


# {
#   "責務": {"shape_of": "指定の時刻の形を、1行ずつの定義どおりに作る"},
#   "処理": [
#     "時刻までに終わった区切りの終値を集める",
#     "直近の対数の変化の平均を0、長さを1にする"
#   ],
#   "引数": {"series": "1分足", "ts": "予測の時刻", "step_min": "区切りの分", "window": "形の本数"},
#   "戻り値": ["長さ1の形", "1本の変化の標準偏差"]
# }
def shape_of(series, ts, step_min, window):
    width = step_min * MINUTE_MS
    closes = {}
    for start, close in zip(series.ts_ms.tolist(), series.close.tolist(), strict=True):
        bucket = start // width
        if (bucket + 1) * width <= ts:
            closes[bucket] = close
    values = np.array([closes[key] for key in sorted(closes)][-window - 1 :])
    assert len(values) == window + 1
    changes = np.diff(np.log(values))
    centered = changes - changes.mean()
    return centered / np.linalg.norm(centered), changes.std()


# {
#   "責務": {"random_library": "乱数の形と結果の、過去の形の一覧を作る"},
#   "処理": ["平均0、長さ1の形と、昇順の確定の時刻を作る"],
#   "引数": {
#     "rows": "行の数", "window": "形の本数", "first_ms": "最初の確定の時刻",
#     "last_ms": "最後の確定の時刻", "seed": "乱数の種"
#   },
#   "戻り値": {"library": "過去の形"}
# }
def random_library(rows, window, first_ms, last_ms, seed=3):
    generator = np.random.default_rng(seed)
    shapes = generator.normal(size=(rows, window))
    shapes -= shapes.mean(axis=1, keepdims=True)
    shapes /= np.linalg.norm(shapes, axis=1, keepdims=True)
    outcome = generator.normal(size=rows).astype(np.float32)
    label_ms = np.linspace(first_ms, last_ms, rows).astype(np.int64)
    return Library(shapes.astype(np.float32), outcome, label_ms)


# {
#   "責務": {"plain_values": "1行ずつの探し方で、近い形の結果の平均を作る"},
#   "処理": [
#     "作り直しの時刻までに確定した行の内積を求める",
#     "大きい順の行の結果を平均する"
#   ],
#   "引数": {
#     "library": "過去の形", "series": "1分足", "ts": "予測の時刻の列", "step_min": "区切りの分",
#     "window": "形の本数", "neighbors": "近い形の数", "refit_days": "作り直しの間隔"
#   },
#   "戻り値": {"values": "時刻ごとの値"}
# }
def plain_values(library, series, ts, step_min, window, neighbors, refit_days):
    period = refit_days * DAY_MS
    values = []
    for stamp in ts.tolist():
        known = library.label_ms <= stamp // period * period
        if known.sum() < neighbors:
            values.append(np.nan)
            continue
        query = shape_of(series, stamp, step_min, window)[0].astype(np.float32)
        scores = library.shapes[known] @ query
        best = np.argsort(-scores, kind="stable")[:neighbors]
        values.append(library.outcome[known][best].astype(np.float64).mean())
    return np.array(values)


# {
#   "責務": {"search_case": "探し方を確かめる、合成の価格と過去の形と時刻を作る"},
#   "処理": ["3日分の価格と、期間にまたがる過去の形を作る"],
#   "引数": {},
#   "戻り値": ["過去の形", "1分足", "予測の時刻の列"]
# }
def search_case():
    series = random_series(3 * 1440)
    library = random_library(600, 8, START - DAY_MS, START + 3 * DAY_MS)
    ts = START + np.arange(100, 3 * 1440, 17, dtype=np.int64) * MINUTE_MS
    return library, series, ts


# {
#   "責務": {"test_library_rows_are_sorted_and_finished": "過去の形の順、型、正解の確定を確認する"},
#   "処理": [
#     "乱数の価格から作り、型と形の平均と長さを調べる",
#     "行が間隔の時刻で、正解が価格の終わりまでに確定することを調べる",
#     "1行の形と結果を、定義どおりの計算と比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_library_rows_are_sorted_and_finished():
    series = random_series(2 * 1440)
    library = build_library(series, 60, 5, market="fx", window=12, library_step_min=30)
    assert library.shapes.dtype == np.float32 and library.outcome.dtype == np.float32
    assert library.label_ms.dtype == np.int64
    assert library.shapes.shape == (len(library.label_ms), 12)
    assert len(library.outcome) == len(library.label_ms)
    assert (np.diff(library.label_ms) >= 0).all()
    assert library.label_ms[-1] <= series.ts_ms[-1] + MINUTE_MS
    ts = library.label_ms - HOUR_MS
    assert (ts % (30 * MINUTE_MS) == 0).all()
    # 形に13本の区切りが必要なので65分から。30分ごとの最初は90分。最後は終わりの60分前
    assert ts.tolist() == list(
        range(START + 90 * MINUTE_MS, series.ts_ms[-1] - HOUR_MS + 2 * MINUTE_MS, 30 * MINUTE_MS)
    )
    np.testing.assert_allclose(library.shapes.mean(axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(library.shapes, axis=1), 1, rtol=1e-6)
    row = 7
    shape, spread = shape_of(series, ts[row], 5, 12)
    np.testing.assert_allclose(library.shapes[row], shape, atol=1e-6)
    now = (ts[row] - START) // MINUTE_MS - 1
    change = np.log(series.close[now + 60] / series.close[now])
    assert library.outcome[row] == pytest.approx(change / spread, rel=1e-5)


# {
#   "責務": {
#     "test_library_rows_end_with_a_finished_bucket":
#       "過去の形の行が、形の最後の区切りの終わりと同じ時刻だけになることを確認する"
#   },
#   "処理": ["予測の間隔60分、過去の形の間隔30分で作り、行の時刻が毎時0分だけと調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_library_rows_end_with_a_finished_bucket():
    series = random_series(2 * 1440)
    library = build_library(series, 60, 60, market="fx", window=6, library_step_min=30)
    ts = library.label_ms - HOUR_MS
    # 30分の時刻の行は、形の終わりと正解の始まりが30分ずれるので使わない
    assert len(ts) and (ts % HOUR_MS == 0).all()
    assert (np.diff(ts) == HOUR_MS).all()


# {
#   "責務": {"test_library_skips_rows_without_answer": "正解が作れない行を除くことを確認する"},
#   "処理": ["途中の足を1本抜いて、その足を含む正解の行がないことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_library_skips_rows_without_answer():
    full = random_series(1440)
    keep = np.arange(1440) != 700
    series = Series(*(getattr(full, name)[keep] for name in full.__dataclass_fields__))
    library = build_library(series, 60, 5, market="fx", window=6, library_step_min=30)
    ts = library.label_ms - HOUR_MS
    missing = START + 700 * MINUTE_MS
    assert not ((ts - MINUTE_MS <= missing) & (library.label_ms > missing)).any()
    assert (ts < missing - HOUR_MS).any() and (ts > missing + MINUTE_MS).any()


# {
#   "責務": {
#     "test_library_follows_prediction_window":
#       "長い時間幅は予想する時刻の行だけにすることを確認する"
#   },
#   "処理": ["当日の終わりまでの過去の形が、予想の窓の中で昇順なことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_library_follows_prediction_window():
    series = random_series(4 * 1440)
    library = build_library(series, 1440, 60, market="fx", window=6, library_step_min=30)
    # 全決済は日本時間の3時30分(UTCの18時30分)
    assert len(library.label_ms) and (library.label_ms % DAY_MS == 18.5 * HOUR_MS).all()
    assert (np.diff(library.label_ms) >= 0).all()
    day = build_library(series, 11440, 60, market="fx", window=6, library_step_min=30)
    assert len(day.label_ms) and (np.diff(day.label_ms) >= 0).all()


# {
#   "責務": {"test_library_without_shapes_is_empty": "形が作れない価格では空になることを確認する"},
#   "処理": ["空の価格、短い価格、一定の価格を調べる"],
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.parametrize("close", [[], [100.0] * 20, [100.0] * 600])
def test_library_without_shapes_is_empty(close):
    library = build_library(make_series(close), 60, 5, market="fx", window=12, library_step_min=30)
    assert library.shapes.shape == (0, 12)
    assert len(library.outcome) == 0 and len(library.label_ms) == 0


# {
#   "責務": {
#     "test_analog_finds_the_repeated_pattern":
#       "同じ形の後の変化が値の向きになることを確認する"
#   },
#   "処理": ["周期のある価格で、上がる前と下がる前の時刻の値の向きを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_analog_finds_the_repeated_pattern():
    minutes = np.arange(3 * 1440)
    series = make_series(100 + np.sin(2 * np.pi * minutes / 60))
    library = build_library(series, 10, 1, market="fx", window=20, library_step_min=1)
    # 3日目の時刻。直前の足の位相が50の後は上がり、20の後は下がる
    rising = START + (2 * 1440 + 51 + 60 * np.arange(5)) * MINUTE_MS
    falling = rising + 30 * MINUTE_MS
    settings = {"window": 20, "neighbors": 20, "refit_days": 1}
    assert (analog_values(library, series, rising, 1, **settings) > 0).all()
    assert (analog_values(library, series, falling, 1, **settings) < 0).all()


# {
#   "責務": {
#     "test_analog_matches_plain_search":
#       "まとめた計算が1行ずつの探し方と同じことを確認する"
#   },
#   "処理": ["まとめる大きさを小さくして、複数の組と複数回の計算にする"],
#   "引数": {"monkeypatch": "pytestの差し替え", "cells": "まとめる内積の数の上限"},
#   "戻り値": []
# }
@pytest.mark.parametrize("cells", [1, 1500, 2**26])
def test_analog_matches_plain_search(monkeypatch, cells):
    monkeypatch.setattr(analog, "_BATCH_CELLS", cells)
    library, series, ts = search_case()
    # 順がばらばらの時刻でも、時刻と同じ順で返す
    ts = np.random.default_rng(5).permutation(ts)
    found = analog_values(
        library, series, ts, 5, window=8, neighbors=15, refit_days=1, device="cpu"
    )
    expected = plain_values(library, series, ts, 5, 8, 15, 1)
    assert np.isfinite(expected).any()
    np.testing.assert_allclose(found, expected, atol=1e-6)


# {
#   "責務": {
#     "test_analog_uses_only_rows_confirmed_by_refit":
#       "作り直しの後に確定する行を使わないことを確認する"
#   },
#   "処理": [
#     "作り直しの時刻以前の行の結果を1、後で時刻より前の行の結果を-100にする",
#     "後の行は今の形と同じにして、使えば必ず選ばれるようにする"
#   ],
#   "引数": {"refit_days": "作り直しの間隔"},
#   "戻り値": []
# }
@pytest.mark.parametrize("refit_days", [1, 7])
def test_analog_uses_only_rows_confirmed_by_refit(refit_days):
    period = refit_days * DAY_MS
    boundary = (START // period + 1) * period
    stamp = boundary + 50 * MINUTE_MS
    series = random_series(150, start_ms=boundary - 100 * MINUTE_MS)
    same = shape_of(series, stamp, 1, 5)[0].astype(np.float32)
    early = random_library(10, 5, boundary - DAY_MS, boundary)
    shapes = np.concatenate([early.shapes, np.tile(same, (10, 1))])
    outcome = np.concatenate([np.ones(10), np.full(10, -100.0)]).astype(np.float32)
    later = np.linspace(boundary + 1, stamp, 10).astype(np.int64)
    library = Library(shapes, outcome, np.concatenate([early.label_ms, later]))
    assert library.label_ms[9] == boundary
    ts = np.array([stamp])
    values = analog_values(library, series, ts, 1, window=5, neighbors=10, refit_days=refit_days)
    assert values.tolist() == [1.0]
    # 境目ちょうどの行がなければ、件数が足りない
    values = analog_values(library, series, ts, 1, window=5, neighbors=11, refit_days=refit_days)
    assert np.isnan(values).all()


# {
#   "責務": {
#     "test_analog_ignores_later_bars":
#       "予測の時刻より後の足で値が変わらないことを確認する"
#   },
#   "処理": [
#     "後の足を変えた価格で、過去の形も作り直す",
#     "時刻以前の値が同じで、後の値が変わることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_analog_ignores_later_bars():
    series = random_series(4 * 1440)
    cut = 3 * 1440 + 300
    close = series.close.copy()
    close[cut:] = close[cut:] * np.exp(
        np.cumsum(np.random.default_rng(9).normal(0, 2e-3, len(close) - cut))
    )
    changed = make_series(close)
    ts = START + np.arange(1440, 4 * 1440, 15, dtype=np.int64) * MINUTE_MS
    results = []
    for prices in (series, changed):
        library = build_library(prices, 60, 15, market="fx", window=8, library_step_min=30)
        results.append(analog_values(library, prices, ts, 15, window=8, neighbors=10, refit_days=1))
    known = ts <= START + cut * MINUTE_MS
    assert np.isfinite(results[0][known]).any()
    np.testing.assert_array_equal(results[0][known], results[1][known])
    assert not np.array_equal(results[0][~known], results[1][~known])


# {
#   "責務": {
#     "test_analog_ignores_unfinished_bucket":
#       "区切りの途中の足を形に使わないことを確認する"
#   },
#   "処理": [
#     "区切りの途中の足を変えて、途中の時刻の値が同じことを調べる",
#     "区切りが終わる時刻の値は、変えた足を使うことを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_analog_ignores_unfinished_bucket():
    series = random_series(1440)
    library = random_library(300, 8, START - DAY_MS, START)
    first = 900
    close = series.close.copy()
    close[first : first + 15] *= np.linspace(1.0, 1.1, 15) ** 2
    changed = make_series(close)
    settings = {"window": 8, "neighbors": 5, "refit_days": 1}
    inside = START + (first + np.arange(15)) * MINUTE_MS
    before = analog_values(library, series, inside, 15, **settings)
    np.testing.assert_array_equal(before, analog_values(library, changed, inside, 15, **settings))
    end = np.array([START + (first + 15) * MINUTE_MS])
    assert analog_values(library, series, end, 15, **settings) != analog_values(
        library, changed, end, 15, **settings
    )


# {
#   "責務": {
#     "test_analog_not_enough_rows_is_nan":
#       "行の不足と形が作れない時刻がnanになることを確認する"
#   },
#   "処理": ["行の不足、足の不足、値動きのない形、空の一覧を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_analog_not_enough_rows_is_nan():
    library, series, ts = search_case()
    settings = {"window": 8, "refit_days": 1}
    assert np.isnan(analog_values(library, series, ts, 5, neighbors=601, **settings)).all()
    # 区切りが9本そろう前は形がない
    early = START + np.array([0, 44, 45]) * MINUTE_MS + DAY_MS
    short = random_series(300, start_ms=START + DAY_MS)
    values = analog_values(library, short, early, 5, neighbors=5, **settings)
    assert np.isnan(values[:2]).all() and np.isfinite(values[2])
    flat = make_series(np.full(2000, 100.0))
    assert np.isnan(analog_values(library, flat, ts[:20], 5, neighbors=5, **settings)).all()
    empty = Library(np.empty((0, 8), np.float32), np.empty(0, np.float32), np.empty(0, np.int64))
    assert np.isnan(analog_values(empty, series, ts, 5, neighbors=1, **settings)).all()
    none = np.array([], dtype=np.int64)
    assert analog_values(library, series, none, 5, neighbors=5, **settings).shape == (0,)


# {
#   "責務": {"test_analog_rejects_bad_library": "順か形の本数が違う過去の形を断ることを確認する"},
#   "処理": ["確定の時刻が降順の一覧と、本数の違う指定を渡す"],
#   "引数": {},
#   "戻り値": []
# }
def test_analog_rejects_bad_library():
    library, series, ts = search_case()
    reverse = Library(library.shapes, library.outcome, library.label_ms[::-1])
    with pytest.raises(ValueError):
        analog_values(reverse, series, ts, 5, window=8, neighbors=5, refit_days=1)
    with pytest.raises(ValueError):
        analog_values(library, series, ts, 5, window=9, neighbors=5, refit_days=1)


# {
#   "責務": {"fake_gpu": "GPUがない環境で、cudaの指定をCPUの計算にしてメモリ不足を起こす"},
#   "処理": [
#     "装置への転送は常にCPUにする",
#     "cudaの指定で条件に合う場合に、メモリ不足の例外を出す"
#   ],
#   "引数": {
#     "monkeypatch": "pytestの差し替え", "fails": "まとめた行の数から、失敗するかを返す関数"
#   },
#   "戻り値": {"seen": "計算の呼び出しごとの装置と行の数。呼び出しで増える"}
# }
def fake_gpu(monkeypatch, fails):
    torch = analog._require_torch()
    upload, mean = analog._upload, analog._batch_mean
    seen = []

    # {
    #   "責務": {"batch": "呼び出しを記録して、条件に合えばメモリ不足にする"},
    #   "処理": ["装置と行の数を残してから、CPUで計算する"],
    #   "引数": {
    #     "module": "torch", "stored": "過去の形のtensor", "queries": "今の形",
    #     "count": "使う行の数", "neighbors": "近い形の数", "device": "装置"
    #   },
    #   "戻り値": {"values": "行ごとの値"},
    #   "エラー": {"OutOfMemoryError": "cudaで条件に合う"}
    # }
    def batch(module, stored, queries, count, neighbors, device):
        seen.append((device, len(queries)))
        if device.startswith("cuda") and fails(len(queries)):
            raise torch.cuda.OutOfMemoryError("mock")
        return mean(module, stored, queries, count, neighbors, "cpu")

    monkeypatch.setattr(
        analog, "_upload", lambda module, array, device: upload(module, array, "cpu")
    )
    monkeypatch.setattr(analog, "_batch_mean", batch)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return seen


# {
#   "責務": {
#     "test_analog_halves_the_batch_on_gpu_memory_error":
#       "GPUのメモリ不足で半分にすることを確認する"
#   },
#   "処理": ["2行を超えると失敗するGPUで、小さくした後も同じ値になることを調べる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_analog_halves_the_batch_on_gpu_memory_error(monkeypatch):
    monkeypatch.setattr(analog, "_BATCH_ROWS", 16)
    seen = fake_gpu(monkeypatch, lambda rows: rows > 2)
    library, series, ts = search_case()
    found = analog_values(
        library, series, ts, 5, window=8, neighbors=15, refit_days=7, device="cuda"
    )
    np.testing.assert_allclose(found, plain_values(library, series, ts, 5, 8, 15, 7), atol=1e-6)
    assert [rows for _, rows in seen[:4]] == [16, 8, 4, 2]
    assert {device for device, _ in seen} == {"cuda"}
    assert max(rows for _, rows in seen[3:]) == 2


# {
#   "責務": {"test_analog_falls_back_to_cpu": "1行でも足りなければCPUにすることを確認する"},
#   "処理": ["常に失敗するGPUで、1行まで減らした後にCPUで同じ値になることを調べる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_analog_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(analog, "_BATCH_ROWS", 8)
    seen = fake_gpu(monkeypatch, lambda rows: True)
    library, series, ts = search_case()
    found = analog_values(
        library, series, ts, 5, window=8, neighbors=15, refit_days=1, device="cuda"
    )
    np.testing.assert_allclose(found, plain_values(library, series, ts, 5, 8, 15, 1), atol=1e-6)
    assert seen[:5] == [("cuda", 8), ("cuda", 4), ("cuda", 2), ("cuda", 1), ("cpu", 8)]
    assert {device for device, _ in seen[4:]} == {"cpu"}


# {
#   "責務": {
#     "test_analog_uses_cpu_when_library_does_not_fit":
#       "過去の形がGPUに載らなければCPUにすることを確認する"
#   },
#   "処理": ["cudaへの転送だけを失敗させる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_analog_uses_cpu_when_library_does_not_fit(monkeypatch):
    torch = analog._require_torch()
    upload = analog._upload

    # {
    #   "責務": {"failing": "cudaへの転送をメモリ不足にする"},
    #   "処理": ["他の装置はそのまま送る"],
    #   "引数": {"module": "torch", "array": "配列", "device": "装置"},
    #   "戻り値": {"tensor": "tensor"},
    #   "エラー": {"OutOfMemoryError": "cudaを指定した"}
    # }
    def failing(module, array, device):
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("mock")
        return upload(module, array, device)

    monkeypatch.setattr(analog, "_upload", failing)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    library, series, ts = search_case()
    found = analog_values(
        library, series, ts, 5, window=8, neighbors=15, refit_days=1, device="cuda"
    )
    np.testing.assert_allclose(found, plain_values(library, series, ts, 5, 8, 15, 1), atol=1e-6)


# {
#   "責務": {
#     "test_analog_cpu_memory_error_is_raised":
#       "CPUのメモリ不足は繰り返さないことを確認する"
#   },
#   "処理": ["CPUの計算を失敗させて、例外が伝わることを調べる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_analog_cpu_memory_error_is_raised(monkeypatch):
    torch = analog._require_torch()

    # {
    #   "責務": {"failing": "常にメモリ不足にする"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "計算の引数"},
    #   "戻り値": [],
    #   "エラー": {"OutOfMemoryError": "常に"}
    # }
    def failing(*args):
        raise torch.cuda.OutOfMemoryError("mock")

    monkeypatch.setattr(analog, "_batch_mean", failing)
    library, series, ts = search_case()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        analog_values(library, series, ts, 5, window=8, neighbors=15, refit_days=1, device="cpu")


# {
#   "責務": {"test_analog_gpu_matches_cpu": "GPUとCPUの値が許容差の中で同じことを確認する"},
#   "処理": ["小さい合成の過去の形で、両方の装置の値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_analog_gpu_matches_cpu():
    torch = analog._require_torch()
    if not torch.cuda.is_available():
        pytest.skip("CUDAがありません")
    library, series, ts = search_case()
    settings = {"window": 8, "neighbors": 15, "refit_days": 1}
    cpu = analog_values(library, series, ts, 5, device="cpu", **settings)
    gpu = analog_values(library, series, ts, 5, device="cuda", **settings)
    chosen = analog_values(library, series, ts, 5, **settings)
    np.testing.assert_allclose(gpu, cpu, atol=1e-5)
    np.testing.assert_array_equal(chosen, gpu)


# {
#   "責務": {
#     "test_analog_numbered_cuda_falls_back_to_cpu":
#       "番号付きのcudaの指定でも、半分にしてCPUにすることを確認する"
#   },
#   "処理": ["常に失敗するcuda:0で、1行まで減らした後にCPUで同じ値になることを調べる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_analog_numbered_cuda_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(analog, "_BATCH_ROWS", 8)
    seen = fake_gpu(monkeypatch, lambda rows: True)
    library, series, ts = search_case()
    found = analog_values(
        library, series, ts, 5, window=8, neighbors=15, refit_days=1, device="cuda:0"
    )
    np.testing.assert_allclose(found, plain_values(library, series, ts, 5, 8, 15, 1), atol=1e-6)
    assert seen[:5] == [("cuda:0", 8), ("cuda:0", 4), ("cuda:0", 2), ("cuda:0", 1), ("cpu", 8)]


# {
#   "責務": {
#     "test_shape_needs_half_nonzero_changes":
#       "変化の半分以上が0でない形だけを使うことを確認する"
#   },
#   "処理": [
#     "40本の変化のうち39本が0で1本だけ動く価格は、形も過去の形も作らないことを調べる",
#     "20本が動く価格は形を作り、19本では作らないことを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_shape_needs_half_nonzero_changes():
    window, step = 40, 5
    ts = np.array([START + (window + 1) * step * MINUTE_MS])

    # {
    #   "責務": {"bucket_closes": "区切りの終値の列から、1分足を作る"},
    #   "処理": ["区切りの中の5本を同じ終値にする"],
    #   "引数": {"closes": "区切りごとの終値"},
    #   "戻り値": {"series": "1分足"}
    # }
    def bucket_closes(closes):
        return make_series(np.repeat(np.asarray(closes, dtype=np.float64), step))

    one_tick = np.full(window + 1, 100.0)
    one_tick[-1] = 100.01
    _, _, valid = analog._shapes(bucket_closes(one_tick), ts, step, window)
    assert not valid[0]
    flat = bucket_closes(np.tile(one_tick, 30))
    library = build_library(flat, 60, step, market="fx", window=window, library_step_min=30)
    assert len(library.label_ms) == 0
    for moving, expected in ((20, True), (19, False)):
        closes = np.full(window + 1, 100.0)
        closes[-moving:] = 100.0 + 0.01 * np.arange(1, moving + 1)
        _, _, valid = analog._shapes(bucket_closes(closes), ts, step, window)
        assert valid[0] == expected, moving


# {
#   "責務": {
#     "test_analog_checks_time_between_count_groups":
#       "使う行の数の組の間で、時間の上限を調べる関数を呼ぶことを確認する"
#   },
#   "処理": [
#     "呼び出しを数え、組の数と同じだけ呼ばれることを調べる",
#     "関数の例外がそのまま伝わることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_analog_checks_time_between_count_groups():
    library, series, ts = search_case()
    steps = []
    found = analog_values(
        library, series, ts, 5, window=8, neighbors=15, refit_days=1, check=steps.append
    )
    period = DAY_MS
    counts = np.searchsorted(library.label_ms, ts // period * period, side="right")
    groups = len(np.unique(counts[np.isfinite(found)]))
    assert len(steps) == groups > 1
    assert all("analog" in step for step in steps)

    # {
    #   "責務": {"late": "時間切れにする"},
    #   "処理": ["例外を出す"],
    #   "引数": {"step": "区切りの名前"},
    #   "戻り値": [],
    #   "エラー": {"TimeoutError": "常に"}
    # }
    def late(step):
        raise TimeoutError(step)

    with pytest.raises(TimeoutError):
        analog_values(library, series, ts, 5, window=8, neighbors=15, refit_days=1, check=late)
