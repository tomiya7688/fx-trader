# {
#   "責務": {"predict.sequence": "1分足の並びを読む手法(tcn)の、入力の値、模型、学習と予測を作る"},
#   "補足": [
#     "PyTorchは大きいので、tcnの学習、予測、版の読み込みの時だけ読み込みます",
#     "足ごとの値の行列は1つだけ作り、窓は使う分の行だけ、その都度取り出します",
#     "装置の指定がなければ、GPUが使えればGPU、使えなければCPUです",
#     "CPUはGPUが使えない時の代わりとして残します",
#     "fp16の混合精度は設定で選ぶ学習の任意機能で、既定はfp32です",
#     "fp16の学習が発散した場合は、fp32で1回だけやり直し、模型と試行に残します",
#     "学習した重みはnumpyの配列で持つので、版はGPUやPyTorchがなくても読み出せます"
#   ]
# }
import gc
import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
from sklearn.isotonic import IsotonicRegression

from fx_trader.models import MINUTE_MS
from fx_trader.predict import preempt
from fx_trader.predict.models import SEQUENCE_METHOD, _clipped, _moved_rows
from fx_trader.predict.series import Series

# 予測で使う最後の足を含む、1つの行が読む足の数
SEQUENCE_LENGTH = 128
# 対象の銘柄の、足ごとの値の数。他の銘柄がない場合の列の数
_OWN_COLUMNS = 5
# 学習の設定。batch_rowsは、学習と予測で一度に計算する行の数
_SETTINGS = {"epochs": 8, "batch_rows": 512, "learning_rate": 0.001, "width": 32}
# 残差の段ごとの、畳み込みの間隔
_DILATIONS = (1, 2, 4, 8, 16, 32)
_KERNEL = 3
# 入力を模型の幅に写す層の長さ。段の分と合わせて、128本の全部が最後の出力に届く
_INPUT_KERNEL = 2
# 標準化した入力を切る上限。学習の期間でほぼ一定の列の、まれな値が大きくなりすぎないようにする
_INPUT_LIMIT = 10.0


# {
#   "責務": {"TorchMissing": "tcnに必要なPyTorchを読み込めないことを表す"},
#   "フィールド": {}
# }
class TorchMissing(ValueError):
    pass


# {
#   "責務": {"TrainingDiverged": "tcnの学習で、損失か重みが有限でなくなったことを表す"},
#   "フィールド": {}
# }
class TrainingDiverged(RuntimeError):
    pass


# {
#   "責務": {"require_torch": "PyTorchを読み込んで返す"},
#   "処理": ["呼ばれた時に読み込む"],
#   "引数": {},
#   "戻り値": {"torch": "torchのモジュール"},
#   "エラー": {"TorchMissing": "PyTorchがないか、読み込めない"}
# }
def require_torch() -> ModuleType:
    try:
        import torch
        import torch.utils.checkpoint  # noqa: F401  勾配のチェックポイントで使う
    except (ImportError, OSError) as error:
        raise TorchMissing(
            f"{SEQUENCE_METHOD}にはPyTorchが必要です。追加の依存deepを入れてください: {error}"
        ) from error
    return torch


# GPU学習の設定。precisionはfp32(既定)かfp16、accumulation_stepsは1回の更新を分ける回数
# force_fp32は、fp16の発散の後のやり直しの間だけTrueにする
# 精度は環境変数FX_TRADER_TCN_PRECISIONがあれば、そちらを優先する
# 分割回数は環境変数FX_TRADER_TCN_ACCUMULATIONと設定の大きい方を使う
_GPU_SETTINGS = {
    "precision": "fp32",
    "accumulation_steps": 1,
    "checkpoint": False,
    "force_fp32": False,
}
# fp16の学習が発散して、fp32でやり直した模型の精度の記録
RETRIED_PRECISION = "fp32_retry"
# メモリ不足の時に、更新の分割回数を増やす上限
_MAX_ACCUMULATION = 8
# 自動判定を表す装置名。学習と予測の時にcudaかcpuへ決める
AUTO_DEVICE = "auto"


# {
#   "責務": {"training_device": "学習に使う装置を返す"},
#   "処理": ["GPUが使えればGPU、使えなければCPUにする"],
#   "引数": {},
#   "戻り値": {"device": "cudaかcpu"},
#   "エラー": {"TorchMissing": "PyTorchがない"}
# }
def training_device() -> str:
    return "cuda" if require_torch().cuda.is_available() else "cpu"


# {
#   "責務": {"resolve_device": "装置の指定を、実際に使うcudaかcpuへ決める"},
#   "処理": ["autoならGPUの有無で決める", "cpuやcudaはそのまま返す"],
#   "引数": {"device": "cpu、cuda、autoのどれか"},
#   "戻り値": {"device": "cudaかcpu"},
#   "補足": [
#     "CPUはGPUが使えない時の代わりとして残します",
#     "cudaと明示した指定は、使えなくてもそのまま返します"
#   ]
# }
def resolve_device(device: str) -> str:
    return training_device() if device == AUTO_DEVICE else device


# {
#   "責務": {"_gpu_options": "設定と環境変数から、学習の精度と更新の分割回数を決める"},
#   "処理": [
#     "精度は環境変数があれば設定より優先し、分割回数は環境変数と設定の大きい方を使う",
#     "fp16はcudaの時だけ使い、CPUとfp32のやり直しの間はfp32にする",
#     "分割回数は1以上にする"
#   ],
#   "引数": {"device": "学習の装置"},
#   "戻り値": ["fp16を使うか", "更新の分割回数", "勾配のチェックポイントを使うか"],
#   "エラー": {"ValueError": "精度がfp32かfp16でない、または分割回数が整数でない"}
# }
def _gpu_options(device: str) -> tuple[bool, int, bool]:
    precision = os.environ.get("FX_TRADER_TCN_PRECISION", _GPU_SETTINGS["precision"]).lower()
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"精度はfp32かfp16にしてください: {precision}")
    # メモリ不足の時に増やした設定が、環境変数に打ち消されないようにする
    steps = max(
        int(os.environ.get("FX_TRADER_TCN_ACCUMULATION", 1)),
        int(_GPU_SETTINGS["accumulation_steps"]),
    )
    return (
        precision == "fp16" and device == "cuda" and not _GPU_SETTINGS["force_fp32"],
        max(steps, 1),
        bool(_GPU_SETTINGS["checkpoint"]),
    )


# {
#   "責務": {"_to_device": "numpyの配列をtensorにして装置へ送る"},
#   "処理": ["cudaならpinしたメモリから非同期で送る", "それ以外は通常の転送にする"],
#   "引数": {"torch": "torchのモジュール", "array": "numpyの配列", "device": "装置"},
#   "戻り値": {"tensor": "装置の上のtensor"}
# }
def _to_device(torch: ModuleType, array: np.ndarray, device: str):
    tensor = torch.from_numpy(array)
    if device == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


# {
#   "責務": {"build_bars": "1分足の位置ごとに、時系列の模型が読む値の行列を作る"},
#   "処理": [
#     "終値の変化率、高値と安値の幅、スプレッドの割合、始値から終値の変化率を求める",
#     "前の足との間隔の分に1を足した対数を求める",
#     "他の銘柄は名前の順に、同じ時刻の足の、その銘柄の前の足からの終値の変化率を置く",
#     "前の足がない値、同じ時刻の足がない値、有限でない値は0にする"
#   ],
#   "引数": {
#     "series": "予測する銘柄の1分足", "others": "他の銘柄の名前と1分足。使うのは時刻と終値だけ"
#   },
#   "戻り値": {"bars": "行が足の位置、列が値のfloat32の行列"}
# }
def build_bars(series: Series, others: Mapping[str, Series]) -> np.ndarray:
    count = len(series.ts_ms)
    bars = np.zeros((count, _OWN_COLUMNS + len(others)), dtype=np.float32)
    close = series.close
    # 列を1つずつ埋めて、float64の列を同時に何本も持たない
    bars[1:, 0] = close[1:] / close[:-1] - 1
    bars[:, 1] = (series.high - series.low) / close
    bars[:, 2] = series.spread / close
    bars[:, 3] = close / series.open - 1
    bars[1:, 4] = np.log1p(np.diff(series.ts_ms) / MINUTE_MS)
    for column, name in enumerate(sorted(others), _OWN_COLUMNS):
        other = others[name]
        if len(other.ts_ms) < 2:
            continue
        change = other.close[1:] / other.close[:-1] - 1
        # 各時刻の足の、他の銘柄の中の位置。最初の足は前の足がないので除く
        found = np.minimum(np.searchsorted(other.ts_ms, series.ts_ms), len(other.ts_ms) - 1)
        same = (other.ts_ms[found] == series.ts_ms) & (found > 0)
        bars[same, column] = change[found[same] - 1]
    return np.nan_to_num(bars, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


# {
#   "責務": {"windows": "指定の足の位置で終わる、直近の足の値の窓を作る"},
#   "処理": [
#     "各位置を含む直近の位置を並べて取り出す",
#     "最初の足より前の部分は0で埋める"
#   ],
#   "引数": {"bars": "足ごとの値の行列", "positions": "予測で使う最後の足の位置"},
#   "戻り値": {"window": "行、時間(古い順)、値の順の配列。時間の長さはSEQUENCE_LENGTH"}
# }
def windows(bars: np.ndarray, positions: np.ndarray) -> np.ndarray:
    index = np.asarray(positions)[:, None] + np.arange(1 - SEQUENCE_LENGTH, 1)
    window = bars[np.maximum(index, 0)]
    window[index < 0] = 0
    return window


# {
#   "責務": {"SequenceInput": "時系列の模型に渡す、行ごとの入力を保持する"},
#   "フィールド": {
#     "bars": "足の位置ごとの値の行列(全部の行で共有する)",
#     "positions": "行ごとの、予測で使う最後の足の位置", "table": "行ごとの表の特徴",
#     "device": "この入力の学習か予測に使う装置。指定がなければauto(GPUが使えればcuda、なければcpu)"
#   }
# }
@dataclass(frozen=True, eq=False)
class SequenceInput:
    bars: np.ndarray
    positions: np.ndarray
    table: np.ndarray
    device: str = AUTO_DEVICE

    # {
    #   "責務": {"__len__": "行の数を返す"},
    #   "処理": ["位置の数を返す"],
    #   "引数": {},
    #   "戻り値": {"rows": "行の数"}
    # }
    def __len__(self) -> int:
        return len(self.positions)


# {
#   "責務": {"inputs_for": "模型の手法に合わせて、向きと大きさの模型の入力を作る"},
#   "処理": [
#     "tcnは、足の値、足の位置、表の特徴をまとめる",
#     "他の手法は、表の特徴だけを返す"
#   ],
#   "引数": {
#     "kind": "模型の手法", "table": "行ごとの表の特徴", "positions": "行ごとの足の位置",
#     "bars": "足ごとの値の行列。tcnでは必要",
#     "device": "tcnの予測に使う装置。指定がなければauto(GPUがあればcuda、なければcpu)",
#     "deviceの補足": "他の手法では使わない"
#   },
#   "戻り値": {"inputs": "表の特徴の行列か、SequenceInput"},
#   "エラー": {"ValueError": "tcnで足の値がない"}
# }
def inputs_for(
    kind: str,
    table: np.ndarray,
    positions: np.ndarray,
    bars: np.ndarray | None,
    device: str = AUTO_DEVICE,
) -> np.ndarray | SequenceInput:
    if kind != SEQUENCE_METHOD:
        return table
    if bars is None:
        raise ValueError(f"{SEQUENCE_METHOD}の予測には、足の値が必要です")
    return SequenceInput(bars, positions, table, device)


# {
#   "責務": {"SequenceModel": "学習した時系列の模型の重みと、値の標準化の値を保持する"},
#   "フィールド": {
#     "weights": "層の名前と重みのnumpyの配列", "width": "模型の幅",
#     "bar_mean": "足の値の平均", "bar_std": "足の値の標準偏差",
#     "table_mean": "表の特徴の平均", "table_std": "表の特徴の標準偏差",
#     "target_mean": "大きさと変化の目標の平均", "target_std": "大きさと変化の目標の標準偏差",
#     "device": "学習に使った装置",
#     "precision": "学習の精度。fp32かfp16。fp16の発散の後にfp32でやり直した場合はfp32_retry"
#   }
# }
@dataclass(frozen=True, eq=False)
class SequenceModel:
    weights: dict[str, np.ndarray]
    width: int
    bar_mean: np.ndarray
    bar_std: np.ndarray
    table_mean: np.ndarray
    table_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    device: str
    precision: str = "fp32"

    # {
    #   "責務": {"outputs": "行ごとの補正前の上がる確率、変化の大きさ、変化を返す"},
    #   "処理": [
    #     "入力の列の数が学習の時と同じか調べる",
    #     "行が読む範囲の足と表の特徴を標準化して、上限で切る",
    #     "入力が指定する装置で、重みから模型を作り直して計算し、模型とGPUのメモリを手放す",
    #     "大きさと変化は目標の標準化を戻し、負の大きさは0にする"
    #   ],
    #   "引数": {"inputs": "入力(1行以上)"},
    #   "戻り値": ["上がる確率", "変化の大きさ(0以上の価格差)", "変化(符号付きの価格差)"],
    #   "エラー": {"TorchMissing": "PyTorchがない", "ValueError": "列の数が違う"}
    # }
    def outputs(self, inputs: SequenceInput) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        columns = (inputs.bars.shape[1], inputs.table.shape[1])
        expected = (len(self.bar_mean), len(self.table_mean))
        if columns != expected:
            raise ValueError(f"入力の列の数が違います: {columns}、学習の時は{expected}")
        torch = require_torch()
        device = resolve_device(inputs.device)
        bars, positions = _read_range(inputs.bars, inputs.positions)
        bars = _model_input(bars, self.bar_mean, self.bar_std)
        table = _model_input(inputs.table, self.table_mean, self.table_std)
        try:
            raw = _forward(torch, device, self, bars, positions, table)
        finally:
            # 模型と値は_forwardの中だけで持つので、戻った後に領域を返せる
            _release(torch, device)
        # 大きい負の値で指数があふれないように、範囲を切ってから確率にする
        probability = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 0], -50.0, 50.0)))
        size, change = (raw[:, 1:] * self.target_std + self.target_mean).T
        return probability, np.maximum(size, 0.0), change.copy()


# {
#   "責務": {"_forward": "重みから模型を作り直して、行ごとの3つの出力を計算する"},
#   "処理": ["模型を装置に移し、決まった行の数ずつ窓を取り出して計算する"],
#   "引数": {
#     "torch": "torchのモジュール", "device": "装置", "model": "学習した時系列の模型",
#     "bars": "標準化した足の値", "positions": "行ごとの足の位置", "table": "標準化した表の特徴"
#   },
#   "戻り値": {"raw": "列が確率の元の値、標準化した大きさ、標準化した変化の順の値"}
# }
def _forward(
    torch: ModuleType,
    device: str,
    model: SequenceModel,
    bars: np.ndarray,
    positions: np.ndarray,
    table: np.ndarray,
) -> np.ndarray:
    network = _network(torch, bars.shape[1], table.shape[1], model.width)
    network.load_state_dict(
        {name: torch.from_numpy(value.copy()) for name, value in model.weights.items()}
    )
    network.to(device).eval()
    raw = np.empty((len(positions), 3))
    step = _SETTINGS["batch_rows"]
    with torch.no_grad():
        for first in range(0, len(positions), step):
            part = slice(first, first + step)
            window = _to_device(torch, windows(bars, positions[part]), device)
            raw[part] = network(window, _to_device(torch, table[part], device)).cpu().numpy()
    return raw


# {
#   "責務": {"SequenceDirection": "時系列の模型の上がる確率を、補正して返す"},
#   "フィールド": {
#     "kind": "常にtcn", "model": "学習した時系列の模型",
#     "calibrator": "模型の確率を補正する単調回帰"
#   }
# }
@dataclass(frozen=True, eq=False)
class SequenceDirection:
    model: SequenceModel
    calibrator: IsotonicRegression
    kind: str = SEQUENCE_METHOD

    # {
    #   "責務": {"probability_up": "変化なしでない場合に上がる確率を、補正して返す"},
    #   "処理": ["模型の確率を求める", "単調回帰で補正する", "0から1の範囲にする"],
    #   "引数": {"x": "入力(1行以上)"},
    #   "戻り値": {"probability": "行ごとの上がる確率"}
    # }
    def probability_up(self, x: SequenceInput) -> np.ndarray:
        return np.clip(self.calibrator.predict(self.model.outputs(x)[0]), 0.0, 1.0)


# {
#   "責務": {"SequenceMove": "時系列の模型の、変化の大きさと変化を返す"},
#   "フィールド": {"kind": "常にtcn", "model": "学習した時系列の模型。向きの模型と同じもの"}
# }
@dataclass(frozen=True, eq=False)
class SequenceMove:
    model: SequenceModel
    kind: str = SEQUENCE_METHOD

    # {
    #   "責務": {"predict": "行ごとの変化の大きさと変化を返す"},
    #   "処理": ["模型の出力から取り出す"],
    #   "引数": {"x": "入力(1行以上)"},
    #   "戻り値": ["変化の大きさ(0以上の価格差、float64)", "変化(符号付きの価格差、float64)"]
    # }
    def predict(self, x: SequenceInput) -> tuple[np.ndarray, np.ndarray]:
        return self.model.outputs(x)[1:]


# {
#   "責務": {"fit_sequence": "時系列の模型を学習し、補正の行で確率を補正する"},
#   "処理": [
#     "学習と補正の両方に、上と下の両方があることを調べる",
#     "足の値の標準化は学習の行の窓が読む足、表の特徴と目標の標準化は学習の行で求める",
#     "大きさと変化の目標は、他の手法と同じ分位点で切る",
#     "標準化した入力は上限で切る。標準化した目標は切らない",
#     "学習の入力が指定する装置で、決まった周回と行の数でAdamWの学習をする",
#     "損失は、変化がある行の交差エントロピーと、標準化した大きさと変化の二乗誤差の和",
#     "重みをnumpyの配列と、実際の装置と精度で受け取り、模型とGPUのメモリを手放す",
#     "補正の行の確率を補正の入力が指定する装置で求め、実績との単調回帰を作る"
#   ],
#   "引数": {
#     "train": "学習の行の入力", "change": "学習の行の値の変化。有限の値",
#     "calibrate": "補正の行の入力", "change_calibrate": "補正の行の値の変化",
#     "seed": "乱数の種"
#   },
#   "戻り値": ["向きの模型", "大きさと変化の模型。重みは向きの模型と共有する"],
#   "エラー": {
#     "NotEnoughData": "学習か補正に上と下の両方がない",
#     "TorchMissing": "PyTorchがない",
#     "TrainingDiverged": "学習の損失か重みが有限でない"
#   }
# }
def fit_sequence(
    train: SequenceInput,
    change: np.ndarray,
    calibrate: SequenceInput,
    change_calibrate: np.ndarray,
    seed: int = 0,
) -> tuple[SequenceDirection, SequenceMove]:
    change = np.asarray(change, dtype=np.float64)
    # 足りない場合は、時間のかかる学習の前に失敗する
    _moved_rows(change, np.sign(change), "学習")
    moved, up_calibrate = _moved_rows(np.arange(len(calibrate)), np.sign(change_calibrate), "補正")
    torch = require_torch()
    device = resolve_device(train.device)
    bars, positions = _read_range(train.bars, train.positions)
    bar_mean, bar_std = _scaling(bars)
    table_mean, table_std = _scaling(train.table)
    targets = np.column_stack([_clipped(np.abs(change)), _clipped(change)])
    target_mean, target_std = _scaling(targets)
    try:
        weights, device, precision = _train_resilient(
            torch,
            device,
            _model_input(bars, bar_mean, bar_std),
            positions,
            _model_input(train.table, table_mean, table_std),
            np.sign(change),
            _standardized(targets, target_mean, target_std),
            seed,
        )
    finally:
        # 模型と値は学習の関数の中だけで持つので、戻った後に領域を返せる
        _release(torch, device)
    model = SequenceModel(
        weights,
        _SETTINGS["width"],
        bar_mean,
        bar_std,
        table_mean,
        table_std,
        target_mean,
        target_std,
        device,
        precision,
    )
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(model.outputs(calibrate)[0][moved], up_calibrate)
    return SequenceDirection(model, calibrator), SequenceMove(model)


# {
#   "責務": {"_train_network": "標準化した値で模型を学習し、重みを返す"},
#   "処理": [
#     "種を固定して模型を作り、装置に移す",
#     "設定に応じてfp16の混合精度、更新の分割、勾配のチェックポイントを使う",
#     "学習の間だけcudnnを決定的な設定にして、終わったら元に戻す",
#     "周回ごとに行を並べ替え、決まった行の数ずつ窓を取り出して学習する",
#     "周回ごとに、損失の合計が有限か調べる",
#     "重みをCPUの配列に写し、有限か調べて返す"
#   ],
#   "引数": {
#     "torch": "torchのモジュール", "device": "装置", "bars": "標準化した足の値",
#     "positions": "行ごとの足の位置", "table": "標準化した表の特徴",
#     "direction": "行ごとの向き(1、-1、0)", "targets": "標準化した大きさと変化の目標",
#     "seed": "乱数の種"
#   },
#   "戻り値": {"weights": "層の名前と重みの配列"},
#   "エラー": {"TrainingDiverged": "損失か重みが有限でない"},
#   "補足": [
#     "既定は単精度です。設定でfp16を選ぶとcudaの時だけautocastとGradScalerを使います",
#     "更新の分割回数が2以上なら、損失を行の割合で重み付けして勾配を足します",
#     "分割した場合は、分割しない時と数値が近いだけで同じではありません",
#     "呼ぶ側の乱数の状態とcudnnの設定は変えません"
#   ]
# }
def _train_network(
    torch: ModuleType,
    device: str,
    bars: np.ndarray,
    positions: np.ndarray,
    table: np.ndarray,
    direction: np.ndarray,
    targets: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = _network(torch, bars.shape[1], table.shape[1], _SETTINGS["width"])
    network.to(device).train()
    optimizer = torch.optim.AdamW(network.parameters(), lr=_SETTINGS["learning_rate"])
    order = torch.Generator().manual_seed(seed)
    # 向きの目標は上が1、下が0。変化がない行は交差エントロピーに使わない
    up = (direction > 0).astype(np.float32)
    moved = direction != 0
    step = _SETTINGS["batch_rows"]
    cross_entropy = torch.nn.functional.binary_cross_entropy_with_logits
    mixed, accumulation, checkpoint = _gpu_options(device)
    # fp16は桁あふれを避けるため、損失を拡大して勾配を戻すGradScalerと使う
    scaler = torch.amp.GradScaler("cuda") if mixed else None
    deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    # 共通キューのプリエンプト後の再実行なら、最後のチェックポイントの次の周回から続ける
    checkpoint_path = _checkpoint_path(seed, bars, positions, table, targets)
    first_epoch = 1
    if preempt.is_resume():
        first_epoch = _load_checkpoint(torch, checkpoint_path, network, optimizer, scaler, order)
    try:
        for epoch in range(first_epoch, _SETTINGS["epochs"] + 1):
            shuffled = torch.randperm(len(positions), generator=order).numpy()
            # 回ごとにGPUを待たないように、損失は装置の上で足して、周の終わりに1回だけ調べる
            total = torch.zeros((), device=device)
            for first in range(0, len(shuffled), step):
                rows = shuffled[first : first + step]
                optimizer.zero_grad(set_to_none=True)
                # 更新の1回分を、分割回数ごとの小さな塊に分けて勾配を足す
                parts = np.array_split(rows, min(accumulation, len(rows)))
                for part in parts:
                    window = _to_device(torch, windows(bars, positions[part]), device)
                    table_part = _to_device(torch, table[part], device)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed):
                        if checkpoint:
                            values = torch.utils.checkpoint.checkpoint(
                                network, window, table_part, use_reentrant=False
                            )
                        else:
                            values = network(window, table_part)
                    # 損失は単精度で求める
                    values = values.float()
                    wanted = _to_device(torch, targets[part], device)
                    loss = ((values[:, 1:] - wanted) ** 2).mean(dim=0).sum()
                    if moved[part].any():
                        used = _to_device(torch, moved[part], device)
                        answers = _to_device(torch, up[part], device)
                        loss = loss + cross_entropy(values[used, 0], answers[used])
                    # 分割しない場合は従来と同じ計算になる
                    weight = len(part) / len(rows) if len(parts) > 1 else 1.0
                    scaled_loss = loss * weight if len(parts) > 1 else loss
                    if scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    total += loss.detach() * weight
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            if not torch.isfinite(total):
                raise TrainingDiverged(
                    f"{SEQUENCE_METHOD}の学習が発散しました: {epoch}周目の損失が有限ではありません"
                )
            # 周回の境界で、高優先の待機が来ていれば保存して終了コード75で終了する(協調のみ)
            if epoch < _SETTINGS["epochs"] and preempt.should_preempt():
                _save_checkpoint(torch, checkpoint_path, network, optimizer, scaler, order, epoch)
                preempt.exit_preempted()
    finally:
        torch.backends.cudnn.deterministic = deterministic
    weights = {name: value.cpu().numpy().copy() for name, value in network.state_dict().items()}
    # 最後の更新で壊れた重みは、損失には現れない
    if not all(np.isfinite(value).all() for value in weights.values()):
        raise TrainingDiverged(f"{SEQUENCE_METHOD}の学習が発散しました: 重みが有限ではありません")
    # 学習が最後まで終わったので、再開用のチェックポイントは不要になる
    checkpoint_path.unlink(missing_ok=True)
    return weights


# {
#   "責務": {"_checkpoint_path": "この学習に固有の再開用チェックポイントのパスを返す"},
#   "処理": [
#     "種、行数、列数、周回、幅、入力と目標の合計から指紋を作る",
#     "FX_TRADER_CHECKPOINT_DIRか、既定のdata/checkpointsの下に指紋のファイル名を置く"
#   ],
#   "引数": {
#     "seed": "乱数の種", "bars": "標準化した足の値", "positions": "行ごとの足の位置",
#     "table": "標準化した表の特徴", "targets": "標準化した目標"
#   },
#   "戻り値": {"path": "チェックポイントのパス。まだ存在しなくてよい"},
#   "補足": ["指紋が違う学習のチェックポイントは、同じ種でも読まない(別の学習の重みを混ぜない)"]
# }
def _checkpoint_path(seed, bars, positions, table, targets) -> Path:
    settings = [_SETTINGS["epochs"], _SETTINGS["batch_rows"], _SETTINGS["width"]]
    sums = [float(np.sum(bars, dtype=np.float64)), float(np.sum(table, dtype=np.float64))]
    sums.append(float(np.sum(targets, dtype=np.float64)))
    text = repr((seed, bars.shape, positions.shape, table.shape, settings, sums))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    folder = Path(os.environ.get("FX_TRADER_CHECKPOINT_DIR") or "data/checkpoints")
    return folder / f"sequence_{digest}.pt"


# {
#   "責務": {"_save_checkpoint": "模型・最適化・GradScaler・周回・乱数状態を原子的に保存する"},
#   "処理": [
#     "終えた周回、並べ替えの乱数、torchの乱数(あればcudaも)、各状態をまとめる",
#     "一時ファイルへ書いてから置き換え、途中で止まっても壊れたファイルを残さない"
#   ],
#   "引数": {
#     "torch": "torchのモジュール", "path": "保存先", "network": "模型", "optimizer": "最適化",
#     "scaler": "GradScalerかNone", "order": "並べ替えの乱数生成器", "epoch": "終えた周回"
#   },
#   "戻り値": [],
#   "副作用": {"ファイル": "保存先の親フォルダを作り、チェックポイントを書く"}
# }
def _save_checkpoint(torch, path, network, optimizer, scaler, order, epoch) -> None:
    state = {
        "epoch": epoch,
        "network": network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "order": order.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


# {
#   "責務": {"_load_checkpoint": "チェックポイントがあれば状態を戻し、次に学習する周回を返す"},
#   "処理": [
#     "ファイルが無ければ最初から(1周目)",
#     "模型・最適化・GradScaler・並べ替えの乱数・torchの乱数を戻す"
#   ],
#   "引数": {
#     "torch": "torchのモジュール", "path": "読み込み元", "network": "模型", "optimizer": "最適化",
#     "scaler": "GradScalerかNone", "order": "並べ替えの乱数生成器"
#   },
#   "戻り値": ["次に学習する周回(1始まり)。チェックポイントが無ければ1"],
#   "副作用": {"引数の各オブジェクト": "保存した状態へ書き換える"}
# }
def _load_checkpoint(torch, path, network, optimizer, scaler, order) -> int:
    if not path.exists():
        return 1
    state = torch.load(path, map_location="cpu", weights_only=False)
    network.load_state_dict(state["network"])
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state["scaler"] is not None:
        scaler.load_state_dict(state["scaler"])
    order.set_state(state["order"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return int(state["epoch"]) + 1


# {
#   "責務": {"_train_resilient": "GPUのメモリ不足とfp16の発散の時に、段階を変えて学習をやり直す"},
#   "処理": [
#     "まず設定のまま学習する",
#     "fp16の学習が発散したら、fp32で1回だけやり直す",
#     "cudaのメモリ不足なら、実際の分割回数を2倍にして上限まで繰り返す",
#     "それでも足りなければ勾配のチェックポイントを使う",
#     "それでも足りなければCPUで学習する",
#     "やり直しの前に、例外の処理を抜けて、失敗した学習の値とGPUの領域を手放す"
#   ],
#   "引数": {"torch": "torchのモジュール", "device": "装置", "args": "_train_networkの残りの引数"},
#   "戻り値": [
#     "層の名前と重みの配列", "実際に使った装置",
#     "実際の精度。fp32かfp16。fp32でやり直した場合はfp32_retry"
#   ],
#   "副作用": {"_GPU_SETTINGS": "やり直しの間だけ書き換え、終わったら元に戻す"},
#   "エラー": {
#     "TrainingDiverged": "fp32の学習か、fp32のやり直しで、損失か重みが有限でない",
#     "OutOfMemoryError": "cuda以外の装置のメモリ不足"
#   }
# }
def _train_resilient(torch: ModuleType, device: str, *args) -> tuple[dict, str, str]:
    saved = dict(_GPU_SETTINGS)
    try:
        while True:
            mixed = _gpu_options(device)[0]
            out_of_memory = False
            try:
                weights = _train_network(torch, device, *args)
                if _GPU_SETTINGS["force_fp32"]:
                    return weights, device, RETRIED_PRECISION
                return weights, device, "fp16" if mixed else "fp32"
            except torch.cuda.OutOfMemoryError:
                if device != "cuda":
                    raise
                out_of_memory = True
            except TrainingDiverged:
                # fp32でも発散する場合は、やり直さない
                if not mixed:
                    raise
            # exceptの中は失敗した学習の値が参照されたままなので、抜けた後で手放す
            gc.collect()
            _release(torch, device)
            if not out_of_memory:
                _GPU_SETTINGS["force_fp32"] = True
                continue
            steps = _gpu_options(device)[1]
            if steps < _MAX_ACCUMULATION:
                _GPU_SETTINGS["accumulation_steps"] = min(steps * 2, _MAX_ACCUMULATION)
            elif not _GPU_SETTINGS["checkpoint"]:
                _GPU_SETTINGS["checkpoint"] = True
            else:
                device = "cpu"
    finally:
        _GPU_SETTINGS.update(saved)


# {
#   "責務": {"_network": "後ろの値を見ない畳み込みの残差の段を重ねた模型を作る"},
#   "処理": [
#     "入力の値を模型の幅に写し、間隔を広げた畳み込みの残差の段を重ねる",
#     "予測の時刻の出力と表の特徴をつなぎ、確率の元の値、大きさ、変化の3つを出す"
#   ],
#   "引数": {
#     "torch": "torchのモジュール", "channels": "足の値の列の数",
#     "table_columns": "表の特徴の列の数", "width": "模型の幅"
#   },
#   "戻り値": {"network": "学習前の模型"}
# }
def _network(torch: ModuleType, channels: int, table_columns: int, width: int):
    nn = torch.nn

    # {
    #   "責務": {"Causal": "後ろの値を見ない1次元の畳み込み"},
    #   "フィールド": {"pad": "前側に足す長さ", "convolution": "畳み込みの層"}
    # }
    class Causal(nn.Module):
        # {
        #   "責務": {"__init__": "畳み込みの層を作る"},
        #   "処理": ["前側に足す長さを求めて、層を作る"],
        #   "引数": {
        #     "inputs": "入力の列の数", "kernel": "畳み込みの長さ", "dilation": "間隔"
        #   },
        #   "戻り値": []
        # }
        def __init__(self, inputs: int, kernel: int, dilation: int = 1) -> None:
            super().__init__()
            self.pad = (kernel - 1) * dilation
            self.convolution = nn.Conv1d(inputs, width, kernel, dilation=dilation)

        # {
        #   "責務": {"forward": "前側だけに0を足して畳み込む"},
        #   "処理": ["長さを変えずに、各時刻とそれより前の値だけから出力を作る"],
        #   "引数": {"values": "行、列、時間の順の値"},
        #   "戻り値": {"output": "行、模型の幅、時間の順の値"}
        # }
        def forward(self, values):
            return self.convolution(nn.functional.pad(values, (self.pad, 0)))

    # {
    #   "責務": {"Network": "畳み込みの段と、表の特徴を合わせる出力の層"},
    #   "フィールド": {
    #     "input": "入力を模型の幅に写す層", "blocks": "残差の段の畳み込み",
    #     "head": "3つの値を出す層"
    #   }
    # }
    class Network(nn.Module):
        # {
        #   "責務": {"__init__": "層を作る"},
        #   "処理": ["入力の層、残差の段、出力の層を作る"],
        #   "引数": {},
        #   "戻り値": []
        # }
        def __init__(self) -> None:
            super().__init__()
            self.input = Causal(channels, _INPUT_KERNEL)
            self.blocks = nn.ModuleList(Causal(width, _KERNEL, dilation) for dilation in _DILATIONS)
            self.head = nn.Sequential(
                nn.Linear(width + table_columns, width), nn.ReLU(), nn.Linear(width, 3)
            )

        # {
        #   "責務": {"stack": "時刻ごとの畳み込みの出力を返す"},
        #   "処理": ["入力の層の後に、段ごとの出力を足していく"],
        #   "引数": {"window": "行、時間、値の順の窓"},
        #   "戻り値": {"output": "行、模型の幅、時間の順の値"}
        # }
        def stack(self, window):
            values = self.input(window.transpose(1, 2))
            for block in self.blocks:
                values = values + nn.functional.relu(block(values))
            return values

        # {
        #   "責務": {"forward": "行ごとの3つの出力を返す"},
        #   "処理": ["最後の時刻の出力と表の特徴をつないで、出力の層に渡す"],
        #   "引数": {"window": "行、時間、値の順の窓", "table": "行ごとの表の特徴"},
        #   "戻り値": {"output": "列が確率の元の値、大きさ、変化の順の値"}
        # }
        def forward(self, window, table):
            last = self.stack(window)[:, :, -1]
            return self.head(torch.cat([last, table], dim=1))

    return Network()


# {
#   "責務": {"_read_range": "行の窓が読む範囲の足だけを、複写せずに取り出す"},
#   "処理": ["最初の窓の先頭から最後の行の足までを切り出し、位置をその中の位置にする"],
#   "引数": {"bars": "足ごとの値の行列", "positions": "行ごとの足の位置(1件以上)"},
#   "戻り値": ["範囲の足の値", "範囲の中の位置"]
# }
def _read_range(bars: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(positions)
    first = max(int(positions.min()) - SEQUENCE_LENGTH + 1, 0)
    return bars[first : int(positions.max()) + 1], positions - first


# {
#   "責務": {"_scaling": "列ごとの、標準化の平均と標準偏差を求める"},
#   "処理": ["float64で求め、値が動かない列の標準偏差は1にする"],
#   "引数": {"values": "行が標本の行列"},
#   "戻り値": ["平均", "標準偏差"],
#   "補足": ["同じ値が並ぶ列は、丸め誤差で標準偏差が0にならないので、最大と最小で調べます"]
# }
def _scaling(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0, dtype=np.float64)
    std = values.std(axis=0, dtype=np.float64)
    return mean, np.where(values.max(axis=0) > values.min(axis=0), std, 1.0)


# {
#   "責務": {"_standardized": "値を標準化して、単精度の新しい行列にする"},
#   "処理": ["平均を引いて標準偏差で割る"],
#   "引数": {"values": "行が標本の行列", "mean": "列の平均", "std": "列の標準偏差"},
#   "戻り値": {"scaled": "float32の行列"}
# }
def _standardized(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    scaled = values.astype(np.float32)
    scaled -= mean.astype(np.float32)
    scaled /= std.astype(np.float32)
    return scaled


# {
#   "責務": {"_model_input": "模型の入力にする値を標準化して、上限で切る"},
#   "処理": ["標準化する", "正と負の上限を超える値を、上限の値にする"],
#   "引数": {"values": "行が標本の行列", "mean": "列の平均", "std": "列の標準偏差"},
#   "戻り値": {"scaled": "上限の範囲のfloat32の行列"},
#   "補足": ["回帰の目標には使いません"]
# }
def _model_input(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    scaled = _standardized(values, mean, std)
    return np.clip(scaled, -_INPUT_LIMIT, _INPUT_LIMIT, out=scaled)


# {
#   "責務": {"_release": "GPUで使い終えたメモリを返す"},
#   "処理": ["装置がGPUなら、使っていない領域を返す"],
#   "引数": {"torch": "torchのモジュール", "device": "使った装置"},
#   "戻り値": [],
#   "副作用": {"GPU": "確保した領域を返す"}
# }
def _release(torch: ModuleType, device: str) -> None:
    if device == "cuda":
        torch.cuda.empty_cache()
