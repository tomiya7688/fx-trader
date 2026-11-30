# {
#   "責務": {"test_diagnose_new_methods": "diagnoseの新手法を、合成データで検査する"},
#   "補足": ["data/とネットワークは使いません。合成データで、改善、未来の漏れ、偽陽性を確認します"]
# }
from dataclasses import replace

import numpy as np
import pytest
from diagnose_data import FAST, FIRST_MS, NAMES, walk, year_start_ms

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs
from fx_trader.predict.diagnose import diagnose
from fx_trader.predict.diagnose_extra import (
    calendar_columns,
    lag_columns,
    range_change_column,
)
from fx_trader.predict.diagnose_frame import Frame, build_frame
from fx_trader.predict.diagnose_methods import (
    DEFAULT_METHODS,
    NEW_METHODS,
    default_registry,
    resolve_names,
)

DAY = 86_400_000


# {
#   "責務": {"_trend_frame": "トレンド日(反転が負ける)と穏やかな日(反転が勝つ)を混ぜた行を作る"},
#   "処理": [
#     "トレンド日の行は、値動きと方向の強さが大きく、ret_5、ret_15、ret_60が同じ向きで揃う",
#     "結果は、トレンド日は直前の動きの向きに続き、穏やかな日は逆に戻る"
#   ],
#   "引数": {"seed": "乱数の種", "years": "年数", "per_year": "年の行数", "trend_share": "割合"},
#   "戻り値": {"frame": "Frame(結果の確定は予測の時刻+時間幅)"}
# }
def _trend_frame(seed=0, years=6, per_year=2500, trend_share=0.25, signal=True):
    rng = np.random.default_rng(seed)
    parts = []
    for number in range(years):
        start = year_start_ms(2016 + number)
        end = year_start_ms(2017 + number)
        parts.append(start + (np.arange(per_year) * ((end - start) // per_year)).astype(np.int64))
    ts = np.concatenate(parts)
    size = len(ts)
    matrix = rng.standard_normal((size, len(NAMES)))
    index = {name: NAMES.index(name) for name in NAMES}
    trend = rng.uniform(size=size) < trend_share
    move = rng.standard_normal(size)
    for name in ("ret_5", "ret_15", "ret_60"):
        matrix[trend, index[name]] = move[trend] * 1.5
    matrix[:, index["atr_rate"]] = np.exp(rng.standard_normal(size) * 0.2 + trend * 1.0)
    matrix[:, index["vol_ratio"]] = np.exp(rng.standard_normal(size) * 0.2 + trend * 0.8)
    matrix[:, index["adx"]] = rng.uniform(10, 30, size) + trend * 25
    ret = rng.standard_normal(size) * 10.0
    if signal:
        avg = (matrix[:, 1] + matrix[:, 2] + matrix[:, 3]) / 3
        ret = ret + np.where(trend, 5.0 * avg, -1.5 * avg)
    avail = ts + 60 * MINUTE_MS
    return Frame.make(
        ts, NAMES, matrix, ret, np.full(size, 0.8), avail,
        horizon_min=60, step_min=60, spread_bp=np.full(size, 0.5),
    )  # fmt: skip


# {
#   "責務": {"_directed_top": "予測の絶対値が上位の行を、予測の向きに建てた先リターンの平均を返す"},
#   "引数": {"frame": "行", "score": "予測", "rows": "検証の行", "share": "上位の割合"},
#   "戻り値": {"mean": "平均(bp)"}
# }
def _directed_top(frame, score, rows, share=0.2):
    value = score[rows]
    keep = np.abs(value) >= np.quantile(np.abs(value), 1.0 - share)
    keep &= value != 0
    return float((np.sign(value[keep]) * frame.ret_bp[rows][keep]).mean())


def _split(frame):
    rows = np.arange(len(frame.ts_ms))
    half = len(rows) // 2
    return rows[:half], rows[half:]


# {"責務": {"test_registry": "新手法は登録され、--methodsで指定できる。既定の5手法は変えない"}}
def test_new_methods_are_registered_but_not_default():
    assert NEW_METHODS == (
        "calm_reversal", "reversal_tail", "pooled_ridge", "ridge_lags", "ridge_crypto",
    )  # fmt: skip
    assert set(NEW_METHODS) <= set(default_registry().names())
    assert not set(NEW_METHODS) & set(DEFAULT_METHODS)
    assert resolve_names(("calm_reversal", "ridge_crypto")) == ["calm_reversal", "ridge_crypto"]


# {"責務": {"test_calm": "トレンド日を避けると、反転より両端の平均が改善する"}}
def test_calm_reversal_avoids_trend_days_and_improves_the_mean():
    frame = _trend_frame(seed=1)
    train, test = _split(frame)
    used, skipped = default_registry().build(frame, ["reversal", "calm_reversal"])
    assert not skipped
    plain = used["reversal"](frame, train)(np.arange(len(frame.ts_ms)))
    calm = used["calm_reversal"](frame, train)(np.arange(len(frame.ts_ms)))
    plain_mean = _directed_top(frame, plain, test, 0.3)
    calm_mean = _directed_top(frame, calm, test, 0.3)
    assert plain_mean < 0 < calm_mean
    assert calm_mean > plain_mean + 1.0
    # トレンド日らしい行は見送る(予測が0)
    trend_like = frame.column("adx")[test] > 40
    assert (calm[test][trend_like] == 0).mean() > 0.9


# {"責務": {"test_tail": "尾の罰を織り込む反転は、トレンド日の区画を見送り、穏やかな日で勝つ"}}
def test_reversal_tail_skips_trend_cells():
    frame = _trend_frame(seed=2)
    train, test = _split(frame)
    used, _ = default_registry().build(frame, ["reversal_tail"])
    score = used["reversal_tail"](frame, train)(np.arange(len(frame.ts_ms)))
    trend_like = frame.column("adx")[test] > 40
    assert (score[test][trend_like] == 0).mean() > 0.9
    assert (score[test][~trend_like] != 0).mean() > 0.2
    assert _directed_top(frame, score, test, 0.3) > 0


# {"責務": {"test_train_only": "閾値と区画は学習の行だけで決まる"}}
@pytest.mark.parametrize("name", ["calm_reversal", "reversal_tail"])
def test_threshold_uses_only_training_rows(name):
    frame = _trend_frame(seed=3)
    train, test = _split(frame)
    changed = replace(frame, ret_bp=np.concatenate([frame.ret_bp[train], frame.ret_bp[test] * -50]))
    rows = np.arange(len(frame.ts_ms))
    first = default_registry().build(frame, [name])[0][name](frame, train)(rows)
    second = default_registry().build(changed, [name])[0][name](changed, train)(rows)
    assert np.array_equal(first, second)


# {"責務": {"test_missing": "必要な列がなければ、新手法は理由つきで飛ばす"}}
def test_new_methods_are_skipped_without_their_inputs():
    frame = _trend_frame(seed=4)
    keep = [i for i, name in enumerate(NAMES) if name not in ("adx", "vol_ratio")]
    narrow = replace(frame, names=tuple(NAMES[i] for i in keep), matrix=frame.matrix[:, keep])
    used, skipped = default_registry().build(narrow, list(NEW_METHODS))
    assert not {"calm_reversal", "reversal_tail"} & set(used)
    # 足がない行では、足から作る列を使う手法と、他の銘柄がいる手法は使えない
    assert {"calm_reversal", "reversal_tail", "pooled_ridge", "ridge_lags", "ridge_crypto"} <= set(
        skipped
    )


# {"責務": {"test_pool_peers": "プールの学習は、確定した他の銘柄の行だけを使う"}}
def test_pooled_ridge_uses_only_settled_peer_rows():
    target = _trend_frame(seed=5, per_year=1500)
    peer = _trend_frame(seed=6, per_year=1500)
    train = np.flatnonzero(target.year <= 2019)
    train = train[target.avail_ms[train] <= year_start_ms(2020)]
    cut = target.avail_ms[train].max()
    late = peer.avail_ms > cut
    poisoned = replace(peer, ret_bp=np.where(late, 1e6, peer.ret_bp))
    atr = np.full(len(target.ts_ms), 10.0)
    base = replace(target, atr_bp=atr, peers={"AAA": replace(peer, atr_bp=atr)})
    bad = replace(target, atr_bp=atr, peers={"AAA": replace(poisoned, atr_bp=atr)})
    rows = np.arange(len(target.ts_ms))
    first = default_registry().build(base, ["pooled_ridge"])[0]["pooled_ridge"](base, train)(rows)
    second = default_registry().build(bad, ["pooled_ridge"])[0]["pooled_ridge"](bad, train)(rows)
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()
    # 確定済みの行の結果を変えると、予測は変わる(他の銘柄を実際に使っている)
    early = replace(peer, ret_bp=np.where(late, peer.ret_bp, peer.ret_bp * -3 + 40))
    other = replace(target, atr_bp=atr, peers={"AAA": replace(early, atr_bp=atr)})
    third = default_registry().build(other, ["pooled_ridge"])[0]["pooled_ridge"](other, train)(rows)
    assert not np.array_equal(first, third)


# {"責務": {"test_pool_signal": "プールの学習は、共通の反転を銘柄をまたいで学ぶ"}}
def test_pooled_ridge_learns_a_shared_signal():
    frames = [_trend_frame(seed=seed, per_year=1500, trend_share=0.0) for seed in (7, 8, 9)]
    atr = np.full(len(frames[0].ts_ms), 10.0)
    target = replace(
        frames[0],
        atr_bp=atr,
        peers={"B": replace(frames[1], atr_bp=atr), "C": replace(frames[2], atr_bp=atr)},
    )
    train, test = _split(target)
    train = train[target.avail_ms[train] <= target.ts_ms[test[0]]]
    score = default_registry().build(target, ["pooled_ridge"])[0]["pooled_ridge"](target, train)(
        test
    )
    assert np.corrcoef(score, -target.column("ret_15")[test])[0, 1] > 0.3


# {"責務": {"test_extra_columns": "lags、時間帯、曜日、値動きの変化は、後の足で変わらない"}}
def test_extra_columns_ignore_later_bars():
    series = walk(60, seed=4)
    cut = 45 * 1440
    changed = replace(
        series,
        close=np.concatenate([series.close[:cut], series.close[cut:] * 1.3]),
        high=np.concatenate([series.high[:cut], series.high[cut:] * 1.3]),
        low=np.concatenate([series.low[:cut], series.low[cut:] * 1.3]),
    )
    cut_ms = FIRST_MS + cut * MINUTE_MS
    outputs = []
    for item in (series, changed):
        frame = build_frame(
            item, horizon_min=60, step_min=15, costs=Costs(0.0, 1.0), groups=("trend",)
        )
        keep = frame.ts_ms < cut_ms
        names, lags = lag_columns(frame)
        _, calendar = calendar_columns(frame)
        outputs.append((names, lags[keep], calendar[keep], range_change_column(frame)[keep]))
    assert outputs[0][0] == (
        "lag_5", "lag_15", "lag_60", "lag_240", "lag_1440",
    )  # fmt: skip
    assert len(outputs[0][1]) > 100
    for first, second in zip(outputs[0][1:], outputs[1][1:], strict=True):
        assert np.array_equal(first, second)
    assert np.isfinite(outputs[0][1]).all()


# {"責務": {"test_calendar": "日本時間の時と曜日は、1つだけ1になる"}}
def test_calendar_columns_are_one_hot_in_japan_time():
    frame = build_frame(
        walk(10, seed=2), horizon_min=60, step_min=15, costs=Costs(0.0, 1.0), groups=("trend",)
    )
    names, matrix = calendar_columns(frame)
    assert names[:2] == ("hour_00", "hour_01") and names[24] == "dow_0" and len(names) == 31
    assert (matrix[:, :24].sum(axis=1) == 1).all() and (matrix[:, 24:].sum(axis=1) == 1).all()
    hour = matrix[:, :24].argmax(axis=1)
    assert (hour == frame.hour).all()


# {"責務": {"test_ridge_extra": "lagsと暗号資産の特徴のRidgeは、足のある行で学習と予測ができる"}}
def test_extra_ridge_methods_fit_and_predict_from_bars():
    series = walk(60, seed=7)
    frame = build_frame(
        series, horizon_min=60, step_min=15, costs=Costs(0.0, 1.0), groups=("trend", "levels")
    )
    train = np.flatnonzero(np.isfinite(frame.ret_bp) & (frame.ts_ms < frame.ts_ms[0] + 30 * DAY))
    rows = np.arange(len(frame.ts_ms))
    used, skipped = default_registry().build(frame, ["ridge_lags", "ridge_crypto", "ridge_few"])
    assert not skipped
    for name, fit in used.items():
        score = fit(frame, train)(rows)
        assert score.shape == rows.shape and np.isfinite(score).all(), name


# {"責務": {"test_noise": "乱数の系列では、新手法を含めても優位なしと出る(偽陽性の確認)"}}
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_new_methods_find_no_edge_in_noise(seed):
    target = _trend_frame(seed=seed, per_year=1800, signal=False)
    atr = np.full(len(target.ts_ms), 10.0)
    peers = {
        "B": replace(_trend_frame(seed=seed + 100, per_year=1800, signal=False), atr_bp=atr),
        "C": replace(_trend_frame(seed=seed + 200, per_year=1800, signal=False), atr_bp=atr),
    }
    frame = replace(target, atr_bp=atr, peers=peers)
    methods = ("calm_reversal", "reversal_tail", "pooled_ridge", "reversal")
    result = diagnose(frame, methods=methods, stages=("decile", "scene", "adaptive"), options=FAST)
    assert result["methods"]["used"] == list(methods)
    assert result["verdict"]["any_edge"] is False
    assert result["decile"]["methods"]["calm_reversal"]["edges"]
