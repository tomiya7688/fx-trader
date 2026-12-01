import math
import pickle
import warnings
from dataclasses import fields

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from fx_trader.predict.models import (
    BASE_METHODS,
    METHODS,
    DirectionModel,
    EnsembleDirection,
    EnsembleMove,
    MoveModel,
    NotEnoughData,
    Prediction,
    RangeModel,
    combine,
    range_confidence,
)

KINDS = ("logistic", "boosting")


# {
#   "責務": {"rule_data": "1つ目の特徴の符号で方向が決まる合成データを作る"},
#   "処理": ["正規乱数の特徴を作る", "1つ目の特徴の符号を方向にする"],
#   "引数": {"count": "行の数", "seed": "乱数の種"},
#   "戻り値": ["float32の特徴", "int8の方向"]
# }
def rule_data(count, seed):
    x = np.random.default_rng(seed).normal(size=(count, 3)).astype(np.float32)
    return x, np.where(x[:, 0] > 0, 1, -1).astype(np.int8)


# {
#   "責務": {"noisy_change": "特徴で中心と幅が変わる、値の変化の合成データを作る"},
#   "処理": ["特徴を作る", "1つ目の特徴を中心に、2つ目の特徴で幅が変わる雑音を足す"],
#   "引数": {"count": "行の数", "seed": "乱数の種"},
#   "戻り値": ["float32の特徴", "値の変化"]
# }
def noisy_change(count, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, 3)).astype(np.float32)
    return x, x[:, 0] + rng.normal(size=count) * (0.2 + np.abs(x[:, 1]))


# {
#   "責務": {"fitted": "合成データで学習した方向の模型を返す"},
#   "処理": ["学習と補正のデータを作る", "学習する"],
#   "引数": {"kind": "模型の種類", "seed": "模型の種"},
#   "戻り値": {"model": "学習済みの模型"}
# }
def fitted(kind, seed=0):
    model = DirectionModel(kind, seed=seed)
    model.fit(*rule_data(600, 1), *rule_data(300, 2))
    return model


# {
#   "責務": {"test_learns_a_clear_rule": "はっきりした規則を学習できることを確認する"},
#   "処理": ["学習する", "未使用のデータの正解率と確率の範囲を調べる"],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", KINDS)
def test_learns_a_clear_rule(kind):
    x, direction = rule_data(500, 3)
    probability = fitted(kind).probability_up(x)
    assert probability.shape == (500,)
    assert ((probability >= 0) & (probability <= 1)).all()
    assert (np.where(probability >= 0.5, 1, -1) == direction).mean() > 0.9


# {
#   "責務": {"test_probability_is_calibrated": "確率が補正の期間の割合に合うことを確認する"},
#   "処理": ["補正の期間だけ、方向の3割を逆にする", "正の側と負の側の確率の平均を調べる"],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", KINDS)
def test_probability_is_calibrated(kind):
    x_calibrate, direction_calibrate = rule_data(2000, 2)
    flipped = np.random.default_rng(4).random(2000) < 0.3
    direction_calibrate = np.where(flipped, -direction_calibrate, direction_calibrate)
    model = DirectionModel(kind)
    model.fit(*rule_data(600, 1), x_calibrate, direction_calibrate)
    x, _ = rule_data(1000, 3)
    probability = model.probability_up(x)
    # 既定のPlattは、等張回帰より端を丸めるので、許容を0.09にする(等張回帰は下のテストで0.06)
    assert probability[x[:, 0] > 0].mean() == pytest.approx(0.7, abs=0.09)
    assert probability[x[:, 0] < 0].mean() == pytest.approx(0.3, abs=0.09)


@pytest.mark.parametrize("kind", KINDS)
def test_isotonic_option_keeps_the_old_calibration(kind):
    x_calibrate, direction_calibrate = rule_data(2000, 2)
    flipped = np.random.default_rng(4).random(2000) < 0.3
    direction_calibrate = np.where(flipped, -direction_calibrate, direction_calibrate)
    model = DirectionModel(kind, calibration="isotonic")
    model.fit(*rule_data(600, 1), x_calibrate, direction_calibrate)
    x, _ = rule_data(1000, 3)
    probability = model.probability_up(x)
    assert probability[x[:, 0] > 0].mean() == pytest.approx(0.7, abs=0.06)
    assert probability[x[:, 0] < 0].mean() == pytest.approx(0.3, abs=0.06)


# {
#   "責務": {"test_flat_rows_are_not_trained": "変化なしの行が結果に影響しないことを確認する"},
#   "処理": [
#     "学習と補正のデータに、離れた特徴を持つ変化なしの行を混ぜる",
#     "混ぜない場合と同じ確率になることを調べる"
#   ],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", KINDS)
def test_flat_rows_are_not_trained(kind):
    parts = []
    for count, seed in ((600, 1), (300, 2)):
        x, direction = rule_data(count, seed)
        places = np.arange(0, count, 2)
        parts.append(np.insert(x, places, 25.0, axis=0))
        parts.append(np.insert(direction, places, 0))
    model = DirectionModel(kind)
    model.fit(*parts)
    x, _ = rule_data(200, 3)
    x[:20] = 25.0
    assert np.array_equal(model.probability_up(x), fitted(kind).probability_up(x))


# {
#   "責務": {"test_one_class_only": "学習か補正に片側の方向しかないと失敗することを確認する"},
#   "処理": ["片方の部分の方向を置き換える", "NotEnoughDataになることを調べる"],
#   "引数": {"kind": "模型の種類", "part": "置き換える部分", "value": "残す方向"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("part", ["train", "calibrate"])
@pytest.mark.parametrize("value", [1, -1, 0])
def test_one_class_only(kind, part, value):
    x, direction = rule_data(200, 1)
    x_calibrate, direction_calibrate = rule_data(100, 2)
    # 残りの行は変化なしにする。変化なしは片方の方向の代わりにならない
    if part == "train":
        direction = np.where(np.arange(200) % 2 == 0, value, 0)
    else:
        direction_calibrate = np.where(np.arange(100) % 2 == 0, value, 0)
    with pytest.raises(NotEnoughData):
        DirectionModel(kind).fit(x, direction, x_calibrate, direction_calibrate)


# {
#   "責務": {"test_unknown_kind": "知らない模型の種類を拒否することを確認する"},
#   "処理": ["ValueErrorになることを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_unknown_kind():
    # 平均の組み合わせは、学習済みの部品から作るので、単体の模型の種類にはない
    for kind in ("forest", "ensemble"):
        with pytest.raises(ValueError):
            DirectionModel(kind)
        with pytest.raises(ValueError):
            MoveModel(kind)


# {
#   "責務": {"test_quantiles_are_ordered": "全行で下側、中央、上側の順になることを確認する"},
#   "処理": [
#     "少ないデータで学習し、分位点の順が崩れやすくする",
#     "範囲の外を含む特徴で予測する",
#     "順序と、中央が値の傾向に合うことを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_quantiles_are_ordered():
    model = RangeModel()
    model.fit(*noisy_change(60, 1))
    x = np.random.default_rng(5).normal(scale=2.0, size=(3000, 3)).astype(np.float32)
    low, mid, high = model.predict(x)
    assert low.shape == mid.shape == high.shape == (3000,)
    assert (low <= mid).all()
    assert (mid <= high).all()
    assert (low < high).any()
    assert mid[x[:, 0] > 1].mean() > mid[x[:, 0] < -1].mean()


# {
#   "責務": {"test_range_covers_the_data": "下側と上側が、およそ指定の分位点になることを確認する"},
#   "処理": ["学習する", "未使用のデータで下側より下と上側より上の割合を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_range_covers_the_data():
    model = RangeModel()
    # 行が少ないと既定の設定では範囲が狭くなるので、多めの行で学習する
    model.fit(*noisy_change(20_000, 1))
    x, change = noisy_change(5000, 2)
    low, mid, high = model.predict(x)
    assert (change < low).mean() == pytest.approx(0.1, abs=0.04)
    assert (change < mid).mean() == pytest.approx(0.5, abs=0.04)
    assert (change > high).mean() == pytest.approx(0.1, abs=0.04)


# {
#   "責務": {"test_range_confidence": "残差が予想の中央の半分以下の割合になることを確認する"},
#   "処理": ["残差が0、0.5、-0.5、2の補正の値で、中央ごとの割合を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_range_confidence():
    median_calibrate = np.array([1.0, 1.0, -1.0, 0.0])
    change_calibrate = np.array([1.0, 1.5, -1.5, 2.0])
    confidence = range_confidence(
        np.array([1.0, -1.0, 4.0, 0.5, 0.0]), change_calibrate, median_calibrate
    )
    assert confidence.tolist() == [0.75, 0.75, 1.0, 0.25, 0.0]


# {
#   "責務": {"test_range_confidence_without_data": "補正の値がないと失敗することを確認する"},
#   "処理": ["NotEnoughDataになることを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_range_confidence_without_data():
    with pytest.raises(NotEnoughData):
        range_confidence(np.array([1.0]), np.array([]), np.array([]))


# {
#   "責務": {"test_combine": "確率から方向と自信が決まり、値幅がそのまま入ることを確認する"},
#   "処理": ["3行をまとめる", "方向、自信、値、型を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_combine():
    out = combine(
        np.array([1000, 2000, 3000], dtype=np.int64),
        np.array([0.54, 0.63, 0.40]),
        np.array([-1.0, -2.0, -3.0]),
        np.array([0.1, 0.2, 0.3]),
        np.array([1.0, 2.0, 3.0]),
        np.array([0.25, 0.5, 0.75]),
    )
    assert [p.ts_ms for p in out] == [1000, 2000, 3000]
    assert [p.direction for p in out] == [0, 1, -1]
    assert [p.confidence for p in out] == pytest.approx([0.54, 0.63, 0.60])
    assert [p.expected for p in out] == [0.1, 0.2, 0.3]
    assert [p.low for p in out] == [-1.0, -2.0, -3.0]
    assert [p.high for p in out] == [1.0, 2.0, 3.0]
    assert [p.range_confidence for p in out] == [0.25, 0.5, 0.75]
    # 保存できるように、Pythonの型にする
    types = [type(getattr(out[0], field.name)) for field in fields(Prediction)]
    assert types == [
        int,
        int,
        float,
        float,
        float,
        float,
        float,
        str,
        float,
        float,
        float,
        int,
        float,
    ]
    # 建てる判定の項目は、予測のコマンドが埋める。まとめただけでは未設定
    assert (out[0].decision, out[0].entry) == ("", 0)
    assert all(math.isnan(value) for value in (out[0].ev_change, out[0].cost))


# {
#   "責務": {"test_combine_threshold": "指定の下限以上で方向が出ることを確認する"},
#   "処理": ["下限を変えて、境界とその手前の確率の方向を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_combine_threshold():
    zeros = np.zeros(4)
    prob_up = np.array([0.75, 0.25, 0.74, 0.26])
    out = combine(np.arange(4), prob_up, zeros, zeros, zeros, zeros, threshold=0.75)
    assert [p.direction for p in out] == [1, -1, 0, 0]


# {
#   "責務": {"test_deterministic": "同じ入力と種で同じ予測になることを確認する"},
#   "処理": ["別々に2回学習する", "確率と値幅が完全に一致することを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_deterministic():
    x, _ = rule_data(300, 3)
    for kind in KINDS:
        first, second = fitted(kind, seed=7), fitted(kind, seed=7)
        assert np.array_equal(first.probability_up(x), second.probability_up(x))
    ranges = []
    for _attempt in range(2):
        model = RangeModel(seed=7)
        model.fit(*noisy_change(200, 1))
        ranges.append(model.predict(x))
    assert all(np.array_equal(a, b) for a, b in zip(*ranges, strict=True))


# {
#   "責務": {"test_boosting_is_deterministic_on_many_rows": "行が多くても検証用の抜き出しをしない"},
#   "処理": [
#     "早期終了が自動で有効になる行数を超えるデータで、種を変えて学習する",
#     "種が違っても同じ確率になることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_boosting_is_deterministic_on_many_rows():
    x, direction = rule_data(10_500, 1)
    calibrate = rule_data(300, 2)
    probabilities = []
    for seed in (1, 2):
        model = DirectionModel("boosting", seed=seed)
        model.fit(x, direction, *calibrate)
        probabilities.append(model.probability_up(calibrate[0]))
    assert np.array_equal(*probabilities)


# {
#   "責務": {"scaled_change": "2つ目の特徴の符号で、値の変化の大きさが変わる合成データを作る"},
#   "処理": ["特徴を作る", "2つ目の特徴が正の行は幅を大きく、他は小さくした乱数を変化にする"],
#   "引数": {"count": "行の数", "seed": "乱数の種"},
#   "戻り値": ["float32の特徴", "値の変化"]
# }
def scaled_change(count, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, 3)).astype(np.float32)
    return x, rng.normal(size=count) * np.where(x[:, 1] > 0, 3.0, 0.1)


# {
#   "責務": {"fitted_move": "合成データで学習した大きさと変化の模型を返す"},
#   "処理": ["データを作る", "学習する"],
#   "引数": {"kind": "模型の種類", "seed": "模型の種"},
#   "戻り値": {"model": "学習済みの模型"}
# }
def fitted_move(kind, seed=0):
    model = MoveModel(kind, seed=seed)
    model.fit(*noisy_change(600, 1))
    return model


# {
#   "責務": {"test_method_names": "手法の名前と順序を確認する"},
#   "処理": ["単体の手法と、平均の組み合わせと時系列の手法を含む一覧を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_method_names():
    assert BASE_METHODS == ("logistic", "boosting", "random_forest", "extra_trees", "mlp")
    assert METHODS == (*BASE_METHODS, "ensemble", "tcn")


# {
#   "責務": {"test_each_method_fits_and_predicts": "全部の手法で学習と予測ができることを確認する"},
#   "処理": [
#     "向きの模型で、上がる行の確率が下がる行より高いことを調べる",
#     "大きさと変化の模型で、大きさが0以上で、変化が値の傾向に合うことを調べる",
#     "同じ種で学習し直した模型と、繰り返した予測が、同じ値になることを調べる"
#   ],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", BASE_METHODS)
def test_each_method_fits_and_predicts(kind):
    x, direction = rule_data(500, 3)
    model = fitted(kind, seed=7)
    probability = model.probability_up(x)
    assert model.kind == kind
    assert probability.shape == (500,)
    assert ((probability >= 0) & (probability <= 1)).all()
    assert probability[direction == 1].mean() > probability[direction == -1].mean()
    assert np.array_equal(fitted(kind, seed=7).probability_up(x), probability)

    move = fitted_move(kind, seed=7)
    size, change = move.predict(x)
    assert move.kind == kind
    assert size.shape == change.shape == (500,)
    assert size.dtype == change.dtype == np.float64
    assert np.isfinite(size).all() and np.isfinite(change).all()
    assert (size >= 0).all()
    assert change[x[:, 0] > 1].mean() > change[x[:, 0] < -1].mean()
    again = fitted_move(kind, seed=7)
    # 並列の足し算は順序で端の桁が変わるので、繰り返しても完全に同じか調べる
    for _attempt in range(5):
        assert np.array_equal(model.probability_up(x), probability)
        for after, before in zip(again.predict(x), (size, change), strict=True):
            assert np.array_equal(after, before)


# {
#   "責務": {"test_seed_is_used": "種を変えると乱数を使う模型の予測が変わることを確認する"},
#   "処理": ["2つの種で学習して、予測が違うことを調べる"],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", ["random_forest", "extra_trees", "mlp"])
def test_seed_is_used(kind):
    x, _ = rule_data(200, 3)
    first, second = fitted_move(kind, seed=1), fitted_move(kind, seed=2)
    assert not np.array_equal(first.predict(x)[1], second.predict(x)[1])


# {
#   "責務": {"test_mlp_hides_convergence_warning": "mlpの収束の警告を表示しないことを確認する"},
#   "処理": ["警告を記録しながら、反復の上限で終わる学習をする", "収束の警告がないことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_mlp_hides_convergence_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted("mlp")
        fitted_move("mlp")
    assert not [item for item in caught if issubclass(item.category, ConvergenceWarning)]


# {
#   "責務": {"test_mlp_with_few_rows": "行が少なくても、まとめる行数の警告が出ないことを確認する"},
#   "処理": ["警告を失敗にして、512より少ない行で学習する"],
#   "引数": {},
#   "戻り値": []
# }
def test_mlp_with_few_rows():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DirectionModel("mlp").fit(*rule_data(40, 1), *rule_data(40, 2))
        MoveModel("mlp").fit(*noisy_change(40, 1))


# {
#   "責務": {"test_move_model_separates_large_and_small_moves": "大きさの違いを学ぶことを確認する"},
#   "処理": ["学習する", "未使用のデータで、変化が大きい特徴の行の大きさが大きいことを調べる"],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", KINDS)
def test_move_model_separates_large_and_small_moves(kind):
    model = MoveModel(kind)
    model.fit(*scaled_change(2000, 1))
    x, _ = scaled_change(1000, 2)
    size, _ = model.predict(x)
    assert size[x[:, 1] > 0].mean() > size[x[:, 1] <= 0].mean()


# {
#   "責務": {"test_move_size_is_never_negative": "回帰が負になる行でも大きさが0以上と確認する"},
#   "処理": [
#     "大きさが特徴に比例して0まで下がるデータで学習する",
#     "学習の範囲より下の特徴で、大きさが0になることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_move_size_is_never_negative():
    x = np.linspace(0.0, 1.0, 500, dtype=np.float32).reshape(-1, 1)
    model = MoveModel("logistic")
    model.fit(x, 10.0 * x[:, 0])
    size, change = model.predict(np.array([[-5.0]], dtype=np.float32))
    assert size.tolist() == [0.0]
    # 変化は符号を持つので、切らない
    assert change[0] < 0


# {
#   "責務": {"test_move_targets_are_clipped": "学習の目標の極端な値を分位点で切ることを確認する"},
#   "処理": [
#     "定数の特徴と、極端な値を1件含む変化で学習する",
#     "大きさと変化の予測が、それぞれの目標の上下0.5%点の範囲に収まることを調べる",
#     "呼ぶ側の配列を変えないことを調べる"
#   ],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", BASE_METHODS)
def test_move_targets_are_clipped(kind):
    x = np.ones((1000, 3), dtype=np.float32)
    values = np.random.default_rng(1).uniform(-1.0, 1.0, 1000)
    values[0] = 1e6
    original = values.copy()
    model = MoveModel(kind)
    model.fit(x, values)
    assert np.array_equal(values, original)
    predicted = model.predict(x[:5])
    for result, target in zip(predicted, (np.abs(values), values), strict=True):
        low, high = np.quantile(target, (0.005, 0.995))
        assert ((result >= low) & (result <= high)).all()


# {
#   "責務": {"test_move_model_without_rows": "学習の行がないと失敗することを確認する"},
#   "処理": ["NotEnoughDataになることを調べる"],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": []
# }
@pytest.mark.parametrize("kind", BASE_METHODS)
def test_move_model_without_rows(kind):
    with pytest.raises(NotEnoughData):
        MoveModel(kind).fit(np.empty((0, 3), dtype=np.float32), np.empty(0))


# {
#   "責務": {"test_ensemble_is_mean_of_members": "組み合わせが部品の平均になることを確認する"},
#   "処理": [
#     "違う手法の部品を学習して組み合わせる",
#     "確率、大きさ、変化が、部品の平均と一致することを調べる",
#     "版に保存できるように、バイト列にして戻しても同じ値になることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_ensemble_is_mean_of_members():
    x, _ = rule_data(200, 3)
    directions = tuple(fitted(kind) for kind in BASE_METHODS)
    moves = tuple(fitted_move(kind) for kind in BASE_METHODS)
    direction, move = EnsembleDirection(directions), EnsembleMove(moves)
    assert direction.kind == "ensemble"
    probability = direction.probability_up(x)
    expected = np.mean([member.probability_up(x) for member in directions], axis=0)
    assert probability == pytest.approx(expected)
    size, change = move.predict(x)
    parts = [member.predict(x) for member in moves]
    assert size == pytest.approx(np.mean([part[0] for part in parts], axis=0))
    assert change == pytest.approx(np.mean([part[1] for part in parts], axis=0))
    assert (size >= 0).all()

    # この場で作ったバイト列だけを読み出す
    loaded_direction, loaded_move = pickle.loads(pickle.dumps((direction, move)))
    assert np.array_equal(loaded_direction.probability_up(x), probability)
    for after, before in zip(loaded_move.predict(x), (size, change), strict=True):
        assert np.array_equal(after, before)


# {
#   "責務": {"test_ensemble_without_members": "部品がない組み合わせを拒否することを確認する"},
#   "処理": ["ValueErrorになることを調べる"],
#   "引数": {"ensemble": "組み合わせのクラス"},
#   "戻り値": []
# }
@pytest.mark.parametrize("ensemble", [EnsembleDirection, EnsembleMove])
def test_ensemble_without_members(ensemble):
    with pytest.raises(ValueError):
        ensemble(())
