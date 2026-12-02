import json
import pickle
import shutil
import subprocess
import sys
import weakref

import numpy as np
import pytest
from pipeline_data import END_MS, small_config
from predict_helpers import light_models

from fx_trader.models import MINUTE_MS
from fx_trader.predict import evaluate, sequence
from fx_trader.predict.decision import DECISIONS
from fx_trader.predict.evaluate import final_check, train
from fx_trader.predict.models import METHODS, NotEnoughData
from fx_trader.predict.registry import (
    ModelMismatch,
    load_model,
    load_signals,
    predict_latest,
)
from fx_trader.predict.sequence import (
    SEQUENCE_LENGTH,
    SequenceDirection,
    SequenceInput,
    TorchMissing,
    build_bars,
    fit_sequence,
    windows,
)
from fx_trader.predict.series import Series
from fx_trader.storage import Store

START_MS = 1_700_000_000_000 // MINUTE_MS * MINUTE_MS


# {
#   "責務": {"make_series": "乱歩の価格の、欠けのない1分足を作る"},
#   "処理": ["種から終値を作り、始値、高値、安値、スプレッドを終値の周りに置く"],
#   "引数": {"count": "足の数", "seed": "乱数の種", "minutes": "足の開始の分。Noneは連続"},
#   "戻り値": {"series": "1分足"}
# }
def make_series(count, seed=0, minutes=None):
    rng = np.random.default_rng(seed)
    minutes = np.arange(count) if minutes is None else np.asarray(minutes)
    close = 150.0 + np.cumsum(rng.normal(0.0, 0.02, len(minutes)))
    open_ = close + rng.normal(0.0, 0.01, len(minutes))
    high = np.maximum(open_, close) + 0.01
    low = np.minimum(open_, close) - 0.01
    spread = rng.uniform(0.001, 0.003, len(minutes))
    return Series(START_MS + minutes * MINUTE_MS, open_, high, low, close, spread)


# {
#   "責務": {"make_input": "乱数の足の値と表の特徴から、時系列の模型の入力を作る"},
#   "処理": ["指定の位置の行を持つ入力を作る"],
#   "引数": {"bars": "足ごとの値", "table": "全部の位置の表の特徴", "positions": "行の足の位置"},
#   "戻り値": {"inputs": "入力"}
# }
def make_input(bars, table, positions):
    return SequenceInput(bars, positions, table[positions], "cpu")


# {
#   "責務": {"pattern_data": "直前の足の変化率の向きで、次の変化の向きが決まる合成データを作る"},
#   "処理": ["足の値を乱数にし、最初の列の符号を変化の向きにする"],
#   "引数": {"count": "足の数"},
#   "戻り値": ["足の値", "表の特徴", "全部の位置の変化"]
# }
def pattern_data(count=2000):
    rng = np.random.default_rng(1)
    bars = rng.normal(0.0, 0.001, (count, 6)).astype(np.float32)
    table = rng.normal(0.0, 1.0, (count, 3)).astype(np.float32)
    change = np.sign(bars[:, 0]) * rng.uniform(0.5, 1.5, count) * 0.05
    return bars, table, change


# {
#   "責務": {"quick": "テストの間だけ、時系列の模型の学習を小さい設定にする"},
#   "処理": ["周回、1回の行の数、模型の幅を置き換える"],
#   "引数": {"monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 1)
    monkeypatch.setitem(sequence._SETTINGS, "batch_rows", 64)
    monkeypatch.setitem(sequence._SETTINGS, "width", 8)


# {
#   "責務": {"fitted_pair": "小さい合成データで、時系列の模型を学習する"},
#   "処理": ["前半を学習の行、後半を補正の行にして学習する"],
#   "引数": {"bars": "足の値", "table": "表の特徴", "change": "全部の位置の変化"},
#   "戻り値": ["向きの模型", "大きさと変化の模型"]
# }
def fitted_pair(bars, table, change):
    first, second = np.arange(200, 400), np.arange(400, 500)
    return fit_sequence(
        make_input(bars, table, first),
        change[first],
        make_input(bars, table, second),
        change[second],
    )


def test_settings_match_the_design():
    assert SEQUENCE_LENGTH == 128
    assert METHODS[-1] == "tcn"
    assert sequence._SETTINGS == {
        "epochs": 8,
        "batch_rows": 512,
        "learning_rate": 0.001,
        "width": 32,
    }
    assert sequence._DILATIONS == (1, 2, 4, 8, 16, 32)


def test_bar_values():
    series = make_series(0, minutes=[0, 1, 5])
    other = make_series(0, seed=2, minutes=[0, 1, 5])
    bars = build_bars(series, {"EUR_JPY": other})
    assert bars.dtype == np.float32
    assert bars.shape == (3, 6)
    last = [
        series.close[2] / series.close[1] - 1,
        (series.high[2] - series.low[2]) / series.close[2],
        series.spread[2] / series.close[2],
        series.close[2] / series.open[2] - 1,
        np.log1p(4),
        other.close[2] / other.close[1] - 1,
    ]
    assert bars[2] == pytest.approx(last, rel=1e-5)
    # 前の足がない最初の足の、変化率と間隔は0
    assert bars[0, [0, 4, 5]].tolist() == [0.0, 0.0, 0.0]


def test_windows_use_only_past_bars():
    series, other = make_series(400), make_series(400, seed=2)
    position = 300
    positions = np.array([200, position])
    before = windows(build_bars(series, {"EUR_JPY": other}), positions)
    changed = []
    for source in (series, other):
        columns = [source.ts_ms]
        for values in (source.open, source.high, source.low, source.close, source.spread):
            values = values.copy()
            values[position + 1 :] *= 1.5
            columns.append(values)
        changed.append(Series(*columns))
    after_bars = build_bars(changed[0], {"EUR_JPY": changed[1]})
    assert np.array_equal(windows(after_bars, positions), before)
    # 後ろの足の変化は、その足を含む窓には現れる
    assert not np.array_equal(
        windows(after_bars, np.array([position + 1])),
        windows(build_bars(series, {"EUR_JPY": other}), np.array([position + 1])),
    )
    # 窓の最後は予測で使う最後の足
    assert np.array_equal(before[1, -1], build_bars(series, {"EUR_JPY": other})[position])


def test_short_history_is_padded():
    bars = build_bars(make_series(200), {})
    result = windows(bars, np.array([2, 127, 199]))
    assert result.shape == (3, SEQUENCE_LENGTH, 5)
    assert not result[0, : SEQUENCE_LENGTH - 3].any()
    assert np.array_equal(result[0, -3:], bars[:3])
    assert np.array_equal(result[1], bars[:128])
    assert np.array_equal(result[2], bars[72:200])


def test_missing_other_symbol_is_zero():
    series = make_series(8)
    other = make_series(0, seed=2, minutes=[0, 1, 2, 5, 6])
    bars = build_bars(series, {"GBP_JPY": other, "AUD_JPY": make_series(0, minutes=[])})
    assert bars.shape == (8, 7)
    # 列は銘柄の名前の順。足がない銘柄の列は全部0
    assert not bars[:, 5].any()
    assert bars[[3, 4, 7], 6].tolist() == [0.0, 0.0, 0.0]
    assert bars[2, 6] == pytest.approx(other.close[2] / other.close[1] - 1, rel=1e-5)
    # 欠けの後の足は、その銘柄の前の足からの変化
    assert bars[5, 6] == pytest.approx(other.close[3] / other.close[2] - 1, rel=1e-5)


def test_scaling_uses_training_period_only(quick):
    bars, table, change = pattern_data(600)
    direction, move = fitted_pair(bars, table, change)
    model = direction.model
    assert move.model is model
    # 学習の行は200から399。窓が読む足は73から399
    used = bars[200 - SEQUENCE_LENGTH + 1 : 400].astype(np.float64)
    assert model.bar_mean == pytest.approx(used.mean(axis=0), rel=1e-5, abs=1e-9)
    assert model.bar_std == pytest.approx(used.std(axis=0), rel=1e-5)
    assert model.table_mean == pytest.approx(table[200:400].mean(axis=0), rel=1e-5, abs=1e-7)
    altered_bars, altered_table = bars.copy(), table.copy()
    altered_bars[400:] += 100
    altered_bars[: 200 - SEQUENCE_LENGTH + 1] += 100
    altered_table[400:] += 100
    other = fitted_pair(altered_bars, altered_table, change)[0].model
    for name in ("bar_mean", "bar_std", "table_mean", "table_std"):
        assert np.array_equal(getattr(other, name), getattr(model, name))


def test_constant_values_do_not_divide_by_zero(quick):
    bars, table, change = pattern_data(600)
    bars[:, 2] = 0.5
    table[:, 1] = 3.0
    direction, move = fitted_pair(bars, table, change)
    inputs = make_input(bars, table, np.arange(500, 520))
    assert np.isfinite(direction.probability_up(inputs)).all()
    assert all(np.isfinite(values).all() for values in move.predict(inputs))


def test_model_is_causal():
    torch = sequence.require_torch()
    torch.manual_seed(0)
    network = sequence._network(torch, channels=3, table_columns=2, width=32)
    network.eval()
    window = torch.randn(1, SEQUENCE_LENGTH, 3)
    later = window.clone()
    later[:, 100:] += 1.0
    oldest = window.clone()
    oldest[:, 0] += 10.0
    with torch.no_grad():
        base = network.stack(window)
        changed = network.stack(later)
        far = network.stack(oldest)
    assert base.shape == (1, 32, SEQUENCE_LENGTH)
    assert torch.equal(changed[:, :, :100], base[:, :, :100])
    assert not torch.equal(changed[:, :, 100:], base[:, :, 100:])
    # 一番古い足も、最後の出力に届く
    assert not torch.equal(far[:, :, -1], base[:, :, -1])


# {
#   "責務": {
#     "test_inputs_are_limited_but_targets_are_not":
#       "標準化した入力だけが学習と予測の両方で上限に切られ、目標は切られないことを確かめる"
#   },
#   "処理": [
#     "間隔の列と表の特徴の1列がほぼ一定の学習の期間と、極端な値がある予測の行を作る",
#     "まれに大きい変化を学習の行に置いて、標準化した目標が上限を超えるようにする",
#     "学習と予測で模型に渡る値を残して調べる"
#   ],
#   "引数": {"quick": "小さい学習の設定", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_inputs_are_limited_but_targets_are_not(quick, monkeypatch):
    bars, table, _ = pattern_data(1700)
    bars[:, 4], table[:, 1] = 0.7, 0.5
    # 学習の期間の1点と、予測の行の窓だけの値
    bars[500, 4], table[500, 1] = 2.0, 1.0
    bars[1600, 4], table[1600, 1] = np.log1p(2880), 1000.0
    change = np.where(np.arange(1700) % 2 == 0, 0.001, -0.001)
    change[200:207] = 1.0
    trained, predicted = [], []
    real_train, real_forward = sequence._train_network, sequence._forward

    # {
    #   "責務": {"train_spy": "学習の模型に渡る足の値、表の特徴、目標を残して、元の関数を呼ぶ"},
    #   "処理": ["値を残す", "元の関数を呼ぶ"],
    #   "引数": {"args": "学習の引数"},
    #   "戻り値": {"weights": "学習した重み"}
    # }
    def train_spy(*args):
        trained.append((args[2], args[4], args[6]))
        return real_train(*args)

    # {
    #   "責務": {"forward_spy": "予測の模型に渡る足の値と表の特徴を残して、元の関数を呼ぶ"},
    #   "処理": ["値を残す", "元の関数を呼ぶ"],
    #   "引数": {"args": "予測の引数"},
    #   "戻り値": {"raw": "模型の出力"}
    # }
    def forward_spy(*args):
        predicted.append((args[3], args[5]))
        return real_forward(*args)

    monkeypatch.setattr(sequence, "_train_network", train_spy)
    monkeypatch.setattr(sequence, "_forward", forward_spy)
    train_rows, calibrate_rows = np.arange(200, 1200), np.arange(1200, 1400)
    direction, _ = fit_sequence(
        make_input(bars, table, train_rows),
        change[train_rows],
        make_input(bars, table, calibrate_rows),
        change[calibrate_rows],
    )
    direction.probability_up(make_input(bars, table, np.arange(1600, 1610)))
    [(train_bars, train_table, targets)] = trained
    for values in (train_bars, train_table, *predicted[-1]):
        assert np.abs(values).max() == 10.0
    assert np.abs(targets).max() > 10.0


def test_tcn_learns_simple_pattern(monkeypatch):
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 6)
    monkeypatch.setitem(sequence._SETTINGS, "batch_rows", 64)
    monkeypatch.setitem(sequence._SETTINGS, "learning_rate", 0.01)
    monkeypatch.setitem(sequence._SETTINGS, "width", 8)
    bars, table, change = pattern_data()
    train_rows, calibrate_rows = np.arange(200, 1200), np.arange(1200, 1600)
    direction, move = fit_sequence(
        make_input(bars, table, train_rows),
        change[train_rows],
        make_input(bars, table, calibrate_rows),
        change[calibrate_rows],
    )
    rows = np.arange(1600, 2000)
    inputs = make_input(bars, table, rows)
    probability = direction.probability_up(inputs)
    up = change[rows] > 0
    assert probability[up].mean() > 0.8
    assert probability[~up].mean() < 0.2
    size, predicted = move.predict(inputs)
    assert size.dtype == predicted.dtype == np.float64
    assert (size >= 0).all()
    assert size.mean() == pytest.approx(0.05, rel=0.5)
    assert predicted[up].mean() > 0 > predicted[~up].mean()


def test_same_seed_gives_same_model(quick):
    data = pattern_data(600)
    first, second = fitted_pair(*data), fitted_pair(*data)
    inputs = make_input(data[0], data[1], np.arange(500, 600))
    assert np.array_equal(first[0].probability_up(inputs), second[0].probability_up(inputs))
    assert np.array_equal(first[1].predict(inputs)[1], second[1].predict(inputs)[1])


def test_saved_weights_have_no_torch_objects(quick):
    bars, table, change = pattern_data(600)
    direction, move = fitted_pair(bars, table, change)
    assert direction.model.device == "cpu"
    assert all(isinstance(value, np.ndarray) for value in direction.model.weights.values())
    data = pickle.dumps((direction, move))
    # PyTorchの値を含まないので、GPUやPyTorchがなくても読み出せる
    assert b"torch" not in data
    # 直前にこのテストで作ったバイト列だけを読み戻す
    loaded = pickle.loads(data)
    inputs = make_input(bars, table, np.arange(500, 600))
    assert np.array_equal(loaded[0].probability_up(inputs), direction.probability_up(inputs))
    assert loaded[0].model is loaded[1].model


def test_one_sided_calibration_is_not_enough(quick):
    bars, table, change = pattern_data(600)
    change[400:500] = 1.0
    with pytest.raises(NotEnoughData, match="補正"):
        fitted_pair(bars, table, change)


def test_wrong_column_count_is_rejected(quick):
    bars, table, change = pattern_data(600)
    direction, _ = fitted_pair(bars, table, change)
    with pytest.raises(ValueError, match="列"):
        direction.probability_up(make_input(bars[:, :5], table, np.arange(500, 510)))


def test_devices(monkeypatch):
    torch = sequence.require_torch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert sequence.training_device() == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert sequence.training_device() == "cuda"


def test_torch_is_not_imported_by_other_commands():
    code = (
        "import sys\n"
        "from fx_trader.cli import build_parser\n"
        "import fx_trader.predict.evaluate, fx_trader.predict.registry\n"
        "build_parser().parse_args(['train', '--symbol', 'a', '--horizon', '1',"
        " '--source', 'b', '--method', 'all'])\n"
        "assert 'torch' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# {
#   "責務": {"tcn_once": "このファイルで1回だけ、合成の価格でlogisticとtcnを学習する"},
#   "処理": ["足の保存先を写す", "小さい設定で学習する"],
#   "引数": {"fx_template": "共有の保存先", "tmp_path_factory": "一時フォルダの作成"},
#   "戻り値": ["保存先のファイル", "模型の保存先", "試行の内容の一覧"]
# }
@pytest.fixture(scope="module")
def tcn_once(fx_template, tmp_path_factory):
    root = tmp_path_factory.mktemp("tcn")
    db, saved = root / "fx.sqlite3", root / "models"
    shutil.copy(fx_template, db)
    with light_models(), pytest.MonkeyPatch.context() as patch, Store(db) as store:
        patch.setitem(sequence._SETTINGS, "epochs", 1)
        patch.setitem(sequence._SETTINGS, "width", 8)
        records = train(
            store,
            small_config(),
            saved,
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic", "tcn"],
            now_ms=END_MS,
            progress=lambda message: None,
        )
    return db, saved, records


# {
#   "責務": {"tcn_trained": "学習の結果の、テストごとの写しを返す"},
#   "処理": ["保存先と模型を、テストの一時フォルダに写す"],
#   "引数": {"tcn_once": "共有の学習の結果", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": ["保存先のファイル", "模型の保存先", "試行の内容の一覧"]
# }
@pytest.fixture
def tcn_trained(tcn_once, tmp_path):
    db, saved, records = tcn_once
    copied_db, copied = tmp_path / "fx.sqlite3", tmp_path / "models"
    shutil.copy(db, copied_db)
    shutil.copytree(saved, copied)
    return copied_db, copied, records


def test_train_with_tcn_records_trials(tcn_trained):
    db, saved, records = tcn_trained
    assert [(item["method"], item["decision"]) for item in records] == [
        (method, decision) for method in ("logistic", "tcn") for decision in DECISIONS
    ]
    assert all(item["status"] == "ok" for item in records), records[0].get("reason")
    # 全部の手法が同じ行で比べられる
    assert len({item["results"]["rows"] for item in records}) == 1
    assert [item.get("device") for item in records] == [None] * 3 + ["cpu"] * 3
    with Store(db) as store:
        assert [item.get("device") for item in store.trials()] == [None] * 3 + ["cpu"] * 3
        for record in records[3:]:
            bundle, meta = load_model(saved, record["version"])
            assert bundle.direction.kind == bundle.move.kind == "tcn"
            assert meta["versions"]["torch"] == str(sequence.require_torch().__version__)
            prediction = predict_latest(store, saved, record["version"], END_MS)
            assert prediction.ts_ms == END_MS
            assert prediction.decision == record["decision"]
            assert 0.5 <= prediction.confidence <= 1.0
            assert np.isfinite([prediction.ev_direction_size, prediction.ev_change]).all()
    _, meta = load_model(saved, records[0]["version"])
    assert "torch" not in meta["versions"]


def test_save_and_load_gives_same_prediction(tcn_trained, monkeypatch):
    db, saved, records = tcn_trained
    version = records[3]["version"]
    with Store(db) as store:
        first = predict_latest(store, saved, version, END_MS)
        # GPUがない環境として読み込み直しても、同じ予測になる
        torch = sequence.require_torch()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert predict_latest(store, saved, version, END_MS) == first


def test_final_check_runs_with_tcn(tcn_trained):
    db, saved, records = tcn_trained
    with Store(db) as store:
        record = final_check(store, saved, records[3]["version"], now_ms=END_MS, fx_holidays=())
    assert record["status"] == "ok"
    assert record["method"] == "tcn"
    assert record["device"] == "cpu"
    assert record["results"]["rows"] > 0


def test_torch_version_difference_is_rejected(tcn_trained):
    _, saved, records = tcn_trained
    version = records[3]["version"]
    path = saved / version / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    for versions in (
        meta["versions"] | {"torch": "0.0.0"},
        {name: value for name, value in meta["versions"].items() if name != "torch"},
    ):
        path.write_text(json.dumps(meta | {"versions": versions}), encoding="utf-8")
        with pytest.raises(ModelMismatch, match="ライブラリ"):
            load_model(saved, version)


def test_missing_torch_is_reported(tcn_trained, tmp_path, monkeypatch):
    db, saved, records = tcn_trained
    # Noneを置くと、読み込みがImportErrorになる
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(TorchMissing, match="PyTorch"):
        sequence.require_torch()
    with pytest.raises(ModelMismatch, match="PyTorch"):
        load_model(saved, records[3]["version"])
    # 他の手法の版は、PyTorchがなくても読み込める
    load_model(saved, records[0]["version"])
    with Store(db) as store:
        [record] = train(
            store,
            small_config(),
            tmp_path / "new_models",
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic", "tcn"],
            now_ms=END_MS,
            progress=lambda message: None,
        )
    assert record["status"] == "failed"
    assert "TorchMissing" in record["reason"] and "PyTorch" in record["reason"]
    assert not (tmp_path / "new_models").exists()


# {
#   "責務": {"spy_devices": "学習と予測に指定された装置を残して、計算はCPUで行う"},
#   "処理": [
#     "GPUが使える環境に見せかける",
#     "学習と予測の関数を差し替えて、装置を残し、CPUを渡して元の関数を呼ぶ"
#   ],
#   "引数": {"monkeypatch": "差し替えの道具"},
#   "戻り値": ["学習に指定された装置の一覧", "予測に指定された装置の一覧"]
# }
def spy_devices(monkeypatch):
    torch = sequence.require_torch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    trained, predicted = [], []
    real_train, real_forward = sequence._train_network, sequence._forward

    # {
    #   "責務": {"train_spy": "学習の装置を残して、CPUで学習する"},
    #   "処理": ["装置を残す", "CPUを渡して元の関数を呼ぶ"],
    #   "引数": {"module": "torch", "device": "指定の装置", "args": "残りの引数"},
    #   "戻り値": {"weights": "学習した重み"}
    # }
    def train_spy(module, device, *args):
        trained.append(device)
        # 最適化の処理はGPUがあるとCUDAを調べるので、計算の間は見せかけを外す
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.cuda, "is_available", lambda: False)
            return real_train(module, "cpu", *args)

    # {
    #   "責務": {"forward_spy": "予測の装置を残して、CPUで予測する"},
    #   "処理": ["装置を残す", "CPUを渡して元の関数を呼ぶ"],
    #   "引数": {"module": "torch", "device": "指定の装置", "args": "残りの引数"},
    #   "戻り値": {"raw": "模型の出力"}
    # }
    def forward_spy(module, device, *args):
        predicted.append(device)
        return real_forward(module, "cpu", *args)

    monkeypatch.setattr(sequence, "_train_network", train_spy)
    monkeypatch.setattr(sequence, "_forward", forward_spy)
    return trained, predicted


def test_gpu_is_used_only_when_the_caller_asks(quick, monkeypatch):
    trained, predicted = spy_devices(monkeypatch)
    bars, table, change = pattern_data(600)
    direction, move = fitted_pair(bars, table, change)
    rows = np.arange(200, 600)
    assert len(rows) > sequence._SETTINGS["batch_rows"]
    direction.probability_up(make_input(bars, table, rows))
    move.predict(make_input(bars, table, rows))
    # 指定がなければ、GPUがあっても行数に関係なくCPUにする
    assert trained == ["cpu"]
    assert set(predicted) == {"cpu"}
    assert direction.model.device == "cpu"
    predicted.clear()
    direction.probability_up(SequenceInput(bars, rows, table[rows], device="cuda"))
    assert predicted == ["cuda"]


def test_training_asks_for_the_gpu(fx_db, tmp_path, monkeypatch, light_training):
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 1)
    monkeypatch.setitem(sequence._SETTINGS, "width", 8)
    trained, predicted = spy_devices(monkeypatch)
    with Store(fx_db) as store:
        records = run_tcn_train(store, tmp_path / "models", ["tcn"])
    assert [item["status"] for item in records] == ["ok"] * 3, records[0].get("reason")
    assert [item["device"] for item in records] == ["cuda"] * 3
    assert set(trained) == set(predicted) == {"cuda"}
    assert len(trained) == records[0]["folds"] + 1


def test_prediction_without_gpu_uses_cpu(tcn_trained, monkeypatch):
    db, saved, records = tcn_trained
    # 装置の指定がない予測は、GPUが使えない時だけCPUになる
    monkeypatch.setitem(sequence._SETTINGS, "batch_rows", 16)
    trained, predicted = spy_devices(monkeypatch)
    # spy_devicesがGPUありに見せかけるので、その後でGPUなしに戻す
    monkeypatch.setattr(sequence.require_torch().cuda, "is_available", lambda: False)
    version = records[3]["version"]
    with Store(db) as store:
        assert predict_latest(store, saved, version, END_MS) is not None
        record = final_check(store, saved, version, now_ms=END_MS, fx_holidays=())
    assert record["results"]["rows"] > 16
    assert record["device"] == "cpu"
    assert trained == []
    assert set(predicted) == {"cpu"}


# {
#   "責務": {
#     "test_final_check_records_the_device_used":
#       "最終確認が、予測に実際に使った装置を記録することを確かめる"
#   },
#   "処理": ["GPUがある環境に見せかけて最終確認を実行し、予測の装置と記録を比べる"],
#   "引数": {"tcn_trained": "学習の結果の写し", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_final_check_records_the_device_used(tcn_trained, monkeypatch):
    db, saved, records = tcn_trained
    _, predicted = spy_devices(monkeypatch)
    with Store(db) as store:
        record = final_check(store, saved, records[3]["version"], now_ms=END_MS, fx_holidays=())
    assert record["device"] == "cuda"
    assert set(predicted) == {"cuda"}


def test_diverged_loss_is_reported(quick, monkeypatch):
    monkeypatch.setitem(sequence._SETTINGS, "learning_rate", 1e30)
    with pytest.raises(sequence.TrainingDiverged, match="tcnの学習が発散"):
        fitted_pair(*pattern_data(600))


def test_diverged_weights_are_reported(quick, monkeypatch):
    torch = sequence.require_torch()
    # 1回だけ更新して、損失は有限のまま重みを壊す
    monkeypatch.setitem(sequence._SETTINGS, "batch_rows", 512)
    real = torch.optim.AdamW.step

    # {
    #   "責務": {"step": "更新の後に、重みの1つを非数にする"},
    #   "処理": ["元の更新を呼ぶ", "最初の重みを非数にする"],
    #   "引数": {"self": "最適化の対象", "args": "更新の引数", "kwargs": "更新の引数"},
    #   "戻り値": []
    # }
    def step(self, *args, **kwargs):
        real(self, *args, **kwargs)
        with torch.no_grad():
            self.param_groups[0]["params"][0].fill_(float("nan"))

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    with pytest.raises(sequence.TrainingDiverged, match="tcnの学習が発散"):
        fitted_pair(*pattern_data(600))


@pytest.mark.parametrize("fails", [False, True])
def test_cudnn_is_deterministic_only_during_training(quick, monkeypatch, fails):
    torch = sequence.require_torch()
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    seen = []
    real = torch.optim.AdamW.step

    # {
    #   "責務": {"step": "学習の中の設定を残して、指定があれば失敗する"},
    #   "処理": ["設定を残す", "失敗の指定があれば例外を出す", "元の更新を呼ぶ"],
    #   "引数": {"self": "最適化の対象", "args": "更新の引数", "kwargs": "更新の引数"},
    #   "戻り値": [],
    #   "エラー": {"RuntimeError": "失敗の指定がある"}
    # }
    def step(self, *args, **kwargs):
        seen.append(torch.backends.cudnn.deterministic)
        if fails:
            raise RuntimeError("テストの失敗")
        real(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    if fails:
        with pytest.raises(RuntimeError, match="テストの失敗"):
            fitted_pair(*pattern_data(600))
    else:
        fitted_pair(*pattern_data(600))
    assert seen and all(seen)
    assert torch.backends.cudnn.deterministic is False


# {
#   "責務": {"run_tcn_train": "指定の手法で、合成の価格を学習する"},
#   "処理": ["小さい設定で学習を呼ぶ"],
#   "引数": {
#     "store": "保存先", "root": "模型の保存先", "methods": "手法の並び",
#     "progress": "進み具合の文を受け取る関数"
#   },
#   "戻り値": {"records": "試行の内容の一覧"}
# }
def run_tcn_train(store, root, methods, progress=lambda message: None):
    return train(
        store,
        small_config(),
        root,
        symbol="USD_JPY",
        horizon_min=15,
        source="fxcm",
        methods=methods,
        now_ms=END_MS,
        progress=progress,
    )


# {
#   "責務": {"break_tcn": "指定の段階で、tcnの学習か予測を失敗させる"},
#   "処理": [
#     "進み具合の文から、今の分割か最終の学習かを覚える",
#     "指定の段階の、学習か予測で例外を出す"
#   ],
#   "引数": {
#     "monkeypatch": "差し替えの道具", "call": "fitかpredict",
#     "stage": "失敗させる段階の、進み具合の文の先頭", "error": "出す例外"
#   },
#   "戻り値": {"progress": "学習に渡す、進み具合の文を受け取る関数"}
# }
def break_tcn(monkeypatch, call, stage, error):
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 1)
    monkeypatch.setitem(sequence._SETTINGS, "width", 8)
    current = [""]
    targets = {"fit": (evaluate, "fit_sequence"), "predict": (SequenceDirection, "probability_up")}
    owner, name = targets[call]
    real = getattr(owner, name)

    # {
    #   "責務": {"broken": "指定の段階だけ失敗し、他は元の関数を呼ぶ"},
    #   "処理": ["段階が一致すれば例外を出す", "他は元の関数を呼ぶ"],
    #   "引数": {"args": "元の引数", "kwargs": "元の引数"},
    #   "戻り値": {"result": "元の関数の戻り値"},
    #   "エラー": {"BaseException": "指定の段階では、指定の例外"}
    # }
    def broken(*args, **kwargs):
        if current[0].startswith(stage):
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, broken)

    # {
    #   "責務": {"progress": "分割と最終の学習の始まりの文を覚える"},
    #   "処理": ["段階を表す文だけを覚える"],
    #   "引数": {"message": "進み具合の文"},
    #   "戻り値": []
    # }
    def progress(message):
        if message.startswith(("分割 ", "最終の模型")):
            current[0] = message

    return progress


@pytest.mark.parametrize(
    ("call", "stage", "place"),
    [
        ("fit", "分割 1/", "分割 1/"),
        ("fit", "分割 2/", "分割 2/"),
        ("predict", "分割 2/", "分割 2/"),
        ("fit", "最終の模型", "最終の学習"),
    ],
)
def test_failed_tcn_keeps_other_methods(
    fx_db, tmp_path, monkeypatch, light_training, call, stage, place
):
    with Store(fx_db) as store:
        alone = run_tcn_train(store, tmp_path / "alone", ["logistic"])
    progress = break_tcn(monkeypatch, call, stage, RuntimeError("テストの失敗"))
    with Store(fx_db) as store:
        records = run_tcn_train(store, tmp_path / "models", ["tcn", "logistic"], progress)
        saved = store.trials()[len(alone) :]
    expected_pairs = [("logistic", "ok")] * 3 + [("tcn", "failed")]
    assert [(item["method"], item["status"]) for item in records] == expected_pairs
    assert [item["status"] for item in saved] == ["ok"] * 3 + ["failed"]
    failed = records[-1]
    assert place in failed["reason"] and "RuntimeError: テストの失敗" in failed["reason"]
    assert "version" not in failed and "results" not in failed
    assert (saved[-1]["method"], saved[-1]["reason"]) == ("tcn", failed["reason"])
    # 他の手法は、最初の分割からの結果を保つ。失敗した分割の結果も残る
    for record, expected in zip(records[:3], alone, strict=True):
        # 関門は試行数に依るので、試行数が増えた2回目は同じ値にならない。それ以外は同じ
        for key in expected["results"].keys() - {"guard", "criteria"}:
            assert record["results"][key] == expected["results"][key]
        base = ("interval_low_positive", "win_days", "beats_baseline")
        for key in base:
            assert record["results"]["criteria"][key] == expected["results"]["criteria"][key]
        assert (
            record["results"]["guard"]["trial_count"] >= expected["results"]["guard"]["trial_count"]
        )
        assert record["folds_skipped"] == 0
    # 残った手法の版には、検証の全部の行の合図がある
    for record in records[:3]:
        signals = load_signals(tmp_path / "models", record["version"])
        assert len(signals["ts_ms"]) == record["results"]["rows"]
    # tcnの版は保存しない
    versions = sorted(path.name for path in (tmp_path / "models").iterdir())
    assert versions == sorted(item["version"] for item in records[:3])


@pytest.mark.parametrize("stage", ["分割 1/", "最終の模型"])
def test_failed_tcn_alone_is_a_failed_training(fx_db, tmp_path, monkeypatch, light_training, stage):
    progress = break_tcn(monkeypatch, "fit", stage, RuntimeError("テストの失敗"))
    with Store(fx_db) as store:
        [record] = run_tcn_train(store, tmp_path / "models", ["tcn"], progress)
    assert record["status"] == "failed"
    assert record["methods"] == ["tcn"]
    assert record["versions"] == []
    assert "テストの失敗" in record["reason"]
    assert not (tmp_path / "models").exists()


def test_tcn_not_enough_data_skips_the_fold_for_all_methods(
    fx_db, tmp_path, monkeypatch, light_training
):
    progress = break_tcn(monkeypatch, "fit", "分割 1/", NotEnoughData("テストの不足"))
    with Store(fx_db) as store:
        records = run_tcn_train(store, tmp_path / "models", ["logistic", "tcn"], progress)
    assert [item["status"] for item in records] == ["ok"] * 6, records[0].get("reason")
    assert {item["folds_skipped"] for item in records} == {1}


def test_interrupted_tcn_is_not_dropped(fx_db, tmp_path, monkeypatch, light_training):
    progress = break_tcn(monkeypatch, "fit", "分割 1/", KeyboardInterrupt())
    with Store(fx_db) as store:
        with pytest.raises(KeyboardInterrupt):
            run_tcn_train(store, tmp_path / "models", ["logistic", "tcn"], progress)
        [record] = store.trials()
    assert record["status"] == "failed"
    assert record["methods"] == ["logistic", "tcn"]


def test_tcn_reason_is_kept_when_the_training_fails_later(
    fx_db, tmp_path, monkeypatch, light_training
):
    progress = break_tcn(monkeypatch, "fit", "分割 1/", RuntimeError("テストの失敗"))

    # {
    #   "責務": {"fail": "版の保存を失敗させる"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "使わない"},
    #   "戻り値": [],
    #   "エラー": {"OSError": "常に"}
    # }
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(evaluate, "save_model", fail)
    with Store(fx_db) as store:
        records = run_tcn_train(store, tmp_path / "models", ["logistic", "tcn"], progress)
    assert [item["status"] for item in records] == ["failed", "failed"]
    assert "disk full" in records[0]["reason"]
    assert records[1]["method"] == "tcn" and "テストの失敗" in records[1]["reason"]


# {
#   "責務": {"test_auto_device": "装置の指定がautoなら、GPUの有無でcudaかcpuに決まる"},
#   "処理": [
#     "GPUなしをモックしてcpuになることを確かめる",
#     "GPUありをモックしてcudaになることを確かめる",
#     "明示の指定はそのまま返ることを確かめる"
#   ],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_auto_device(monkeypatch):
    torch = sequence.require_torch()
    assert SequenceInput(np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1))).device == "auto"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert sequence.resolve_device("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert sequence.resolve_device("auto") == "cuda"
    assert sequence.resolve_device("cpu") == "cpu"


# {
#   "責務": {"test_gpu_options": "fp16はcudaの時だけ有効で、既定はfp32であることを確かめる"},
#   "処理": [
#     "既定を確かめる",
#     "fp16指定でcudaだけ有効になることを確かめる",
#     "分割回数は環境変数と設定の大きい方になることを確かめる",
#     "不正な精度で失敗することを確かめる"
#   ],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_gpu_options(monkeypatch):
    monkeypatch.delenv("FX_TRADER_TCN_PRECISION", raising=False)
    monkeypatch.delenv("FX_TRADER_TCN_ACCUMULATION", raising=False)
    assert sequence._GPU_SETTINGS["precision"] == "fp32"
    assert sequence._gpu_options("cuda") == (False, 1, False)
    monkeypatch.setenv("FX_TRADER_TCN_PRECISION", "fp16")
    monkeypatch.setenv("FX_TRADER_TCN_ACCUMULATION", "4")
    assert sequence._gpu_options("cuda") == (True, 4, False)
    # CPUではfp16にしない
    assert sequence._gpu_options("cpu") == (False, 4, False)
    # 分割回数は、環境変数と設定の大きい方
    monkeypatch.setitem(sequence._GPU_SETTINGS, "accumulation_steps", 8)
    assert sequence._gpu_options("cuda") == (True, 8, False)
    monkeypatch.setenv("FX_TRADER_TCN_ACCUMULATION", "16")
    assert sequence._gpu_options("cuda") == (True, 16, False)
    monkeypatch.setenv("FX_TRADER_TCN_PRECISION", "bf16")
    with pytest.raises(ValueError, match="fp16"):
        sequence._gpu_options("cuda")


# {
#   "責務": {
#     "test_accumulation_and_default_reproducible": "分割なしの再現と、分割時の重みの近さ"
#   },
#   "処理": [
#     "既定で2回学習して同じ重みになることを確かめる",
#     "分割回数を2にして学習し、有限で近い重みになることを確かめる"
#   ],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_accumulation_and_default_reproducible(monkeypatch):
    monkeypatch.delenv("FX_TRADER_TCN_PRECISION", raising=False)
    monkeypatch.delenv("FX_TRADER_TCN_ACCUMULATION", raising=False)
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 1)
    monkeypatch.setitem(sequence._SETTINGS, "batch_rows", 64)
    monkeypatch.setitem(sequence._SETTINGS, "width", 8)
    bars, table, change = pattern_data(600)
    rows = np.arange(300, 500)
    bars_n = np.clip(bars, -10, 10)
    table_n = np.clip(table, -10, 10)
    direction = np.sign(change)[rows]
    targets = np.column_stack([np.abs(change), change])[rows].astype(np.float32)
    torch = sequence.require_torch()

    def train():
        return sequence._train_network(
            torch, "cpu", bars_n, rows, table_n[rows], direction, targets, 0
        )

    first, second = train(), train()
    for name in first:
        assert np.array_equal(first[name], second[name])
    monkeypatch.setitem(sequence._GPU_SETTINGS, "accumulation_steps", 2)
    split = train()
    for name in first:
        assert np.isfinite(split[name]).all()
        assert np.allclose(first[name], split[name], atol=5e-2)


# {
#   "責務": {
#     "test_out_of_memory_falls_back": "メモリ不足で、分割増、チェックポイント、CPUの順にやり直す"
#   },
#   "処理": [
#     "_train_networkを毎回メモリ不足にするモックにする",
#     "最後にCPUで成功し、設定が元に戻ることを確かめる"
#   ],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_out_of_memory_falls_back(monkeypatch):
    torch = sequence.require_torch()
    seen = []

    def fake(module, device, *args):
        seen.append(
            (
                device,
                sequence._GPU_SETTINGS["accumulation_steps"],
                sequence._GPU_SETTINGS["checkpoint"],
            )
        )
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("mock")
        return {"w": np.zeros(1)}

    monkeypatch.delenv("FX_TRADER_TCN_PRECISION", raising=False)
    monkeypatch.delenv("FX_TRADER_TCN_ACCUMULATION", raising=False)
    monkeypatch.setattr(sequence, "_train_network", fake)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    weights, device, precision = sequence._train_resilient(torch, "cuda")
    assert (device, precision) == ("cpu", "fp32")
    assert [item[1] for item in seen[:4]] == [1, 2, 4, 8]
    assert seen[4] == ("cuda", 8, True)
    assert seen[-1] == ("cpu", 8, True)
    assert sequence._GPU_SETTINGS["accumulation_steps"] == 1
    assert sequence._GPU_SETTINGS["checkpoint"] is False


# {
#   "責務": {
#     "test_out_of_memory_releases_before_the_next_step":
#       "メモリ不足の後は、失敗した学習の値を手放してからGPUの領域を返すことを確かめる"
#   },
#   "処理": [
#     "毎回、循環する参照を持つ値を作ってメモリ不足にするモックにする",
#     "GPUの領域を返す時に、直前の値が残っていないか調べる"
#   ],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_out_of_memory_releases_before_the_next_step(monkeypatch):
    torch = sequence.require_torch()
    held, alive = [], []

    # {
    #   "責務": {"Held": "失敗した学習が持つ値の代わり"},
    #   "フィールド": {"own": "自分への参照。参照の数だけでは解放されない"}
    # }
    class Held:
        pass

    # {
    #   "責務": {"fake": "値を持ったまま、GPUではメモリ不足にする"},
    #   "処理": ["値を作って弱い参照を残し、GPUなら例外を出す"],
    #   "引数": {"module": "torch", "device": "装置", "args": "使わない"},
    #   "戻り値": {"weights": "仮の重み"},
    #   "エラー": {"OutOfMemoryError": "装置がcuda"}
    # }
    def fake(module, device, *args):
        value = Held()
        value.own = value
        held.append(weakref.ref(value))
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("mock")
        return {"w": np.zeros(1)}

    monkeypatch.delenv("FX_TRADER_TCN_PRECISION", raising=False)
    monkeypatch.delenv("FX_TRADER_TCN_ACCUMULATION", raising=False)
    monkeypatch.setattr(sequence, "_train_network", fake)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: alive.append(held[-1]() is not None))
    sequence._train_resilient(torch, "cuda")
    assert alive == [False] * 5


# {
#   "責務": {
#     "test_out_of_memory_starts_from_the_larger_accumulation":
#       "環境変数の分割回数から倍にして、同じ回数のやり直しをしないことを確かめる"
#   },
#   "処理": ["実際に使う分割回数を残すモックでメモリ不足を繰り返し、段階の順を調べる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_out_of_memory_starts_from_the_larger_accumulation(monkeypatch):
    torch = sequence.require_torch()
    seen = []

    # {
    #   "責務": {"fake": "実際に使う分割回数を残して、GPUではメモリ不足にする"},
    #   "処理": ["装置、分割回数、チェックポイントを残し、GPUなら例外を出す"],
    #   "引数": {"module": "torch", "device": "装置", "args": "使わない"},
    #   "戻り値": {"weights": "仮の重み"},
    #   "エラー": {"OutOfMemoryError": "装置がcuda"}
    # }
    def fake(module, device, *args):
        _, steps, checkpoint = sequence._gpu_options(device)
        seen.append((device, steps, checkpoint))
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("mock")
        return {"w": np.zeros(1)}

    monkeypatch.delenv("FX_TRADER_TCN_PRECISION", raising=False)
    monkeypatch.setenv("FX_TRADER_TCN_ACCUMULATION", "3")
    monkeypatch.setattr(sequence, "_train_network", fake)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    sequence._train_resilient(torch, "cuda")
    # 同じ分割回数でのやり直しはせず、上限は超えない
    assert seen == [
        ("cuda", 3, False),
        ("cuda", 6, False),
        ("cuda", 8, False),
        ("cuda", 8, True),
        ("cpu", 8, True),
    ]


# {
#   "責務": {
#     "test_fp16_overflow_retries_once_in_fp32":
#       "fp16の発散はfp32で1回だけやり直し、それ以外の発散は失敗のままにすることを確かめる"
#   },
#   "処理": [
#     "指定の精度の時だけ発散するモックにする",
#     "呼ばれた精度の順、結果の精度、設定が元に戻ることを調べる"
#   ],
#   "引数": {
#     "monkeypatch": "pytestの差し替え", "requested": "環境変数で指定する精度",
#     "diverges": "発散する時のfp16かの一覧", "calls": "期待する呼び出しのfp16かの順",
#     "precision": "期待する結果の精度。Noneは発散の失敗"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("requested", "diverges", "calls", "precision"),
    [
        ("fp16", [True], [True, False], "fp32_retry"),
        ("fp16", [], [True], "fp16"),
        ("fp16", [True, False], [True, False], None),
        ("fp32", [False], [False], None),
    ],
)
def test_fp16_overflow_retries_once_in_fp32(monkeypatch, requested, diverges, calls, precision):
    torch = sequence.require_torch()
    seen = []

    # {
    #   "責務": {"fake": "fp16かを残して、指定の場合は発散にする"},
    #   "処理": ["fp16かを残し、指定に含まれれば例外を出す"],
    #   "引数": {"module": "torch", "device": "装置", "args": "使わない"},
    #   "戻り値": {"weights": "仮の重み"},
    #   "エラー": {"TrainingDiverged": "指定の精度"}
    # }
    def fake(module, device, *args):
        mixed = sequence._gpu_options(device)[0]
        seen.append(mixed)
        if mixed in diverges:
            raise sequence.TrainingDiverged("mock")
        return {"w": np.zeros(1)}

    monkeypatch.setenv("FX_TRADER_TCN_PRECISION", requested)
    monkeypatch.delenv("FX_TRADER_TCN_ACCUMULATION", raising=False)
    monkeypatch.setattr(sequence, "_train_network", fake)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    before = dict(sequence._GPU_SETTINGS)
    if precision is None:
        with pytest.raises(sequence.TrainingDiverged):
            sequence._train_resilient(torch, "cuda")
    else:
        _, device, used = sequence._train_resilient(torch, "cuda")
        assert (device, used) == ("cuda", precision)
    assert seen == calls
    assert sequence._GPU_SETTINGS == before


# {
#   "責務": {
#     "test_training_records_the_precision":
#       "学習の精度と、fp32でやり直した回数が試行に残ることを確かめる"
#   },
#   "処理": ["最初の学習だけやり直しがあった結果にして学習し、試行の内容を調べる"],
#   "引数": {
#     "fx_db": "合成のFXの足の保存先", "tmp_path": "一時フォルダ",
#     "monkeypatch": "pytestの差し替え", "light_training": "学習を軽くする"
#   },
#   "戻り値": []
# }
def test_training_records_the_precision(fx_db, tmp_path, monkeypatch, light_training):
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 1)
    monkeypatch.setitem(sequence._SETTINGS, "width", 8)
    monkeypatch.delenv("FX_TRADER_TCN_PRECISION", raising=False)
    real = sequence._train_resilient
    done = []

    # {
    #   "責務": {"retried": "最初の学習だけ、fp32のやり直しがあった結果にする"},
    #   "処理": ["元の関数を呼び、1回目は精度の記録を置き換える"],
    #   "引数": {"args": "元の引数"},
    #   "戻り値": ["重み", "装置", "精度"]
    # }
    def retried(*args):
        weights, device, precision = real(*args)
        done.append(precision)
        return weights, device, "fp32_retry" if len(done) == 1 else precision

    monkeypatch.setattr(sequence, "_train_resilient", retried)
    with Store(fx_db) as store:
        records = run_tcn_train(store, tmp_path / "models", ["tcn"])
        saved = store.trials()
    assert [item["status"] for item in records] == ["ok"] * 3, records[0].get("reason")
    for item in (*records, *saved):
        assert (item["precision"], item["fp32_retries"]) == ("fp32", 1)


# {
#   "責務": {
#     "test_fp16_matches_fp32_on_gpu": "GPUがある時だけ、fp16とfp32の重みが近いことを確かめる"
#   },
#   "処理": ["GPUがなければ飛ばす", "fp32とfp16で学習して重みの差を比べる"],
#   "引数": {"monkeypatch": "pytestの差し替え"},
#   "戻り値": []
# }
def test_fp16_matches_fp32_on_gpu(monkeypatch):
    torch = sequence.require_torch()
    if not torch.cuda.is_available():
        pytest.skip("GPUがありません")
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 1)
    monkeypatch.setitem(sequence._SETTINGS, "batch_rows", 64)
    monkeypatch.setitem(sequence._SETTINGS, "width", 8)
    bars, table, change = pattern_data(600)
    rows = np.arange(300, 500)
    args = (
        np.clip(bars, -10, 10),
        rows,
        np.clip(table, -10, 10)[rows],
        np.sign(change)[rows],
        np.column_stack([np.abs(change), change])[rows].astype(np.float32),
        0,
    )
    monkeypatch.setenv("FX_TRADER_TCN_PRECISION", "fp32")
    single = sequence._train_network(torch, "cuda", *args)
    monkeypatch.setenv("FX_TRADER_TCN_PRECISION", "fp16")
    half = sequence._train_network(torch, "cuda", *args)
    for name in single:
        assert np.isfinite(half[name]).all()
        assert np.allclose(single[name], half[name], atol=5e-2)


# {
#   "責務": {"_weights_after_fit": "小さい合成データで学習し、全部の重みを名前順の配列で返す"},
#   "処理": ["fitted_pairで学習し、向きの模型の重みを取り出す"],
#   "引数": {},
#   "戻り値": ["層の名前と重みの配列の辞書"]
# }
def _weights_after_fit():
    bars, table, change = pattern_data()
    direction, _ = fitted_pair(bars, table, change)
    return direction.model.weights


# {
#   "責務": {"test_preempt_resume": "保存して75で終了し、再開が一括実行と同じ重み"},
#   "処理": [
#     "3周の設定で、要求なしの一括実行の重みを求める",
#     "要求ファイルを置いて実行し、1周目の後に保存してSystemExit(75)になることを確かめる",
#     "要求を消してRESUME=1で再実行し、一括実行と同じ重みで、チェックポイントが消えることを確かめる"
#   ],
#   "引数": {"quick": "小さい設定", "monkeypatch": "差し替え", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_preempt_resume(quick, monkeypatch, tmp_path):
    monkeypatch.setitem(sequence._SETTINGS, "epochs", 3)
    monkeypatch.setenv("FX_TRADER_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    for name in ("SHARED_QUEUE_PREEMPT_FILE", "SHARED_QUEUE_RESUME"):
        monkeypatch.delenv(name, raising=False)
    expected = _weights_after_fit()
    assert not list((tmp_path / "ckpt").glob("*.pt"))
    request = tmp_path / "preempt.request"
    request.write_text("1", encoding="utf-8")
    monkeypatch.setenv("SHARED_QUEUE_PREEMPT_FILE", str(request))
    with pytest.raises(SystemExit) as stopped:
        _weights_after_fit()
    assert stopped.value.code == 75
    assert len(list((tmp_path / "ckpt").glob("*.pt"))) == 1
    request.unlink()
    monkeypatch.setenv("SHARED_QUEUE_RESUME", "1")
    resumed = _weights_after_fit()
    assert resumed.keys() == expected.keys()
    for name in expected:
        assert np.allclose(resumed[name], expected[name], atol=1e-6), name
    assert not list((tmp_path / "ckpt").glob("*.pt"))


# {
#   "責務": {"test_without_queue_env": "環境変数が無ければ保存も終了もしない"},
#   "処理": ["環境変数を消して学習し、チェックポイントが作られないことを確かめる"],
#   "引数": {"quick": "小さい設定", "monkeypatch": "差し替え", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_without_queue_env(quick, monkeypatch, tmp_path):
    monkeypatch.setenv("FX_TRADER_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    for name in ("SHARED_QUEUE_PREEMPT_FILE", "SHARED_QUEUE_RESUME"):
        monkeypatch.delenv(name, raising=False)
    _weights_after_fit()
    assert not (tmp_path / "ckpt").exists()
