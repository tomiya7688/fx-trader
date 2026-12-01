# {
#   "責務": {"gpu_mlp": "小さなニューラルネットを、GPUで学ぶ。予想はNumPyで行う"},
#   "補足": [
#     "scikit-learnのMLPと同じ層、活性化(ReLU)、Adam、重みの罰、止め方です",
#     "違いは、まとめる行の数が大きいことです。GPUは小さいまとまりを何度も回すと遅くなります",
#     "重みの罰は、まとめる行が512の時と同じ強さにします",
#     "学んだ重みはNumPyで持つので、GPUやPyTorchがない環境でも予想できます",
#     "GPUのメモリが足りない場合は、CPUで学びます"
#   ]
# }
import os
import warnings
from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from fx_trader.predict.gpu_models import require_torch, torch_or_none

# 重みの罰の強さを合わせる、まとめる行の数
_PENALTY_ROWS = 512
# まとめる行の数の下限
_SMALL_BATCH = 128
# 行が少ない時に、1周で直す回数の下限
_STEPS = 32
# 学習の損失がこの幅より良くならない周回が続いたら止める
_TOLERANCE = 1e-4
_PATIENCE = 10


# {
#   "責務": {"production_device": "本番の模型をGPUで学ぶかを決める"},
#   "処理": [
#     "環境変数FX_TRADER_DEVICEがcpuなら使わない",
#     "auto(未指定)は、PyTorchがあってCUDAが使える時だけcuda",
#     "cudaは、使えない時もcudaを返し、学習の側で失敗にする"
#   ],
#   "引数": {},
#   "戻り値": {"device": "cudaかNone(これまでのscikit-learnを使う)"},
#   "エラー": {"ValueError": "知らない指定"}
# }
def production_device() -> str | None:
    setting = os.environ.get("FX_TRADER_DEVICE", "").strip().lower() or "auto"
    if setting not in ("auto", "cpu", "cuda"):
        raise ValueError(f"FX_TRADER_DEVICEはauto、cpu、cudaのどれかです: {setting}")
    if setting == "cpu":
        return None
    if setting == "cuda":
        return "cuda"
    torch = torch_or_none()
    return "cuda" if torch is not None and torch.cuda.is_available() else None


# {
#   "責務": {"_Network": "小さなニューラルネットの共通の学習と予想"},
#   "フィールド": {
#     "hidden_layer_sizes": "中の層の大きさ", "alpha": "重みの罰", "max_iter": "周回の上限",
#     "batch_size": "まとめる行の数の上限", "learning_rate_init": "学ぶ速さ",
#     "random_state": "乱数の種",
#     "device": "学ぶ装置。NoneはCUDAが使えればcuda"
#   }
# }
class _Network(BaseEstimator):
    # {
    #   "責務": {"__init__": "設定を保持する"},
    #   "引数": {
    #     "hidden_layer_sizes": "層", "alpha": "罰", "max_iter": "周回", "batch_size": "まとまり",
    #     "learning_rate_init": "速さ", "random_state": "種", "device": "装置"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        hidden_layer_sizes: tuple = (32, 16),
        alpha: float = 1e-3,
        max_iter: int = 50,
        batch_size: int = 2048,
        learning_rate_init: float = 2e-3,
        random_state: int = 0,
        device: str | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.random_state = random_state
        self.device = device

    # {
    #   "責務": {"_train": "装置を選んで学び、重みをNumPyで持つ"},
    #   "処理": ["GPUのメモリが足りない場合はCPUで学び直す"],
    #   "引数": {
    #     "x": "行×特徴", "y": "目的(float32)", "binary": "上下の分類か",
    #     "sample_weight": "行ごとの重み(Noneは全部同じ)"
    #   },
    #   "戻り値": [],
    #   "副作用": {"self": "weights_、biases_、n_iter_、used_を置き換える"},
    #   "エラー": {"ValueError": "使えない値や重みがある"}
    # }
    def _train(self, x: np.ndarray, y: np.ndarray, binary: bool, sample_weight=None) -> None:
        values = np.asarray(x, dtype=np.float32)
        if values.ndim != 2 or len(values) != len(y) or not len(values):
            raise ValueError("xは行×特徴、yは行の数の1次元です")
        if not (np.isfinite(values).all() and np.isfinite(y).all()):
            raise ValueError("学ぶ値に無限大かnanがあります")
        weight = None
        if sample_weight is not None:
            weight = np.asarray(sample_weight, dtype=np.float64)
            usable = weight.shape == (len(y),) and np.isfinite(weight).all()
            if not (usable and (weight >= 0).all() and weight.sum() > 0):
                raise ValueError("重みは行の数の0以上の有限の値で、合計は正にします")
            # 平均を1にすると、罰の強さが重みの大きさで変わらない
            weight = (weight / weight.mean()).astype(np.float32)
        torch = require_torch()
        where = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._grow(torch, values, y, binary, where, weight)
        except torch.cuda.OutOfMemoryError:
            warnings.warn("GPUのメモリが足りないため、CPUで学びます", stacklevel=3)
            torch.cuda.empty_cache()
            where = "cpu"
            self._grow(torch, values, y, binary, where, weight)
        self.used_ = where

    # {
    #   "責務": {"_grow": "指定の装置で、重みを学ぶ"},
    #   "処理": [
    #     "重みはscikit-learnと同じ幅の一様な乱数で始める",
    #     "周回ごとに行の順を入れ替え、まとまりごとにAdamで直す",
    #     "まとまりは行の32分の1(128以上、上限はbatch_size)",
    #     "GPUでは、重みをまとめて直す方式(fused)を使う",
    #     "損失が良くならない周回が続いたら止める"
    #   ],
    #   "引数": {
    #     "torch": "torch", "x": "値", "y": "目的", "binary": "分類か", "where": "装置",
    #     "weight": "平均を1にした行の重みかNone"
    #   },
    #   "戻り値": []
    # }
    def _grow(
        self, torch, x: np.ndarray, y: np.ndarray, binary: bool, where: str, weight=None
    ) -> None:
        rng = np.random.default_rng(self.random_state)
        sizes = [x.shape[1], *self.hidden_layer_sizes, 1]
        weights, biases = [], []
        for inside, outside in zip(sizes[:-1], sizes[1:], strict=True):
            bound = np.sqrt((2.0 if binary and outside == 1 else 6.0) / (inside + outside))
            for found, shape in ((weights, (inside, outside)), (biases, (outside,))):
                start = rng.uniform(-bound, bound, shape).astype(np.float32)
                found.append(torch.as_tensor(start, device=where).requires_grad_(True))
        data = torch.as_tensor(x, device=where)
        target = torch.as_tensor(np.asarray(y, dtype=np.float32), device=where)
        rows = len(data)
        weights_of_rows = None if weight is None else torch.as_tensor(weight, device=where)
        # 行が少ない時は小さいまとまりにして、直す回数を保つ
        size = min(self.batch_size, max(_SMALL_BATCH, rows // _STEPS), rows)
        optimizer = torch.optim.Adam(
            weights + biases, lr=self.learning_rate_init, eps=1e-8, fused=where != "cpu"
        )
        penalty = self.alpha / (2 * min(_PENALTY_ROWS, rows))

        def loss_of(out, truth, share):
            if binary:
                return torch.nn.functional.binary_cross_entropy_with_logits(
                    out, truth, weight=share
                )
            square = (out - truth) ** 2
            return 0.5 * torch.mean(square if share is None else share * square)

        best, stale = np.inf, 0
        self.n_iter_ = 0
        for _ in range(self.max_iter):
            self.n_iter_ += 1
            order = torch.as_tensor(rng.permutation(rows), device=where)
            total = torch.zeros((), device=where)
            for begin in range(0, rows, size):
                part = order[begin : begin + size]
                out = data[part]
                for weight, bias in zip(weights[:-1], biases[:-1], strict=True):
                    out = torch.relu(out @ weight + bias)
                out = (out @ weights[-1] + biases[-1])[:, 0]
                share = None if weights_of_rows is None else weights_of_rows[part]
                loss = loss_of(out, target[part], share)
                loss = loss + penalty * sum((w * w).sum() for w in weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(part)
            mean = float(total) / rows
            stale = stale + 1 if mean > best - _TOLERANCE else 0
            best = min(best, mean)
            if stale > _PATIENCE:
                break

        self.weights_ = [w.detach().cpu().numpy() for w in weights]
        self.biases_ = [b.detach().cpu().numpy() for b in biases]

    # {
    #   "責務": {"_output": "学んだ重みで、最後の層の値を返す"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"out": "行ごとの値(float64)"}
    # }
    def _output(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float32)
        for weight, bias in zip(self.weights_[:-1], self.biases_[:-1], strict=True):
            out = np.maximum(out @ weight + bias, 0.0)
        return (out @ self.weights_[-1] + self.biases_[-1])[:, 0].astype(np.float64)


# {
#   "責務": {"GpuMLPClassifier": "上下の2つに分ける小さなニューラルネット"},
#   "フィールド": {"classes_": "学んだ2つの値"}
# }
class GpuMLPClassifier(ClassifierMixin, _Network):
    # {
    #   "責務": {"fit": "2つの値を学ぶ"},
    #   "引数": {"x": "行×特徴", "y": "2種類の値", "sample_weight": "行ごとの重み(Noneは全部同じ)"},
    #   "戻り値": {"model": "自分"},
    #   "エラー": {"ValueError": "値が2種類でないか、使えない値がある"}
    # }
    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight=None) -> Self:
        classes, labels = np.unique(np.asarray(y), return_inverse=True)
        if len(classes) != 2:
            raise ValueError(f"分ける値は2種類です: {len(classes)}種類")
        self._train(x, labels.astype(np.float32), True, sample_weight)
        self.classes_ = classes
        return self

    # {
    #   "責務": {"predict_proba": "2つの値それぞれの確率を返す"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"chance": "行×2"}
    # }
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        up = 1.0 / (1.0 + np.exp(-np.clip(self._output(x), -50, 50)))
        return np.column_stack((1.0 - up, up))

    # {
    #   "責務": {"predict": "確率の高い方の値を返す"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"labels": "行ごとの値"}
    # }
    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[(self._output(x) > 0).astype(int)]


# {
#   "責務": {"GpuMLPRegressor": "値を予想する小さなニューラルネット"},
#   "フィールド": {}
# }
class GpuMLPRegressor(RegressorMixin, _Network):
    # {
    #   "責務": {"fit": "値を学ぶ"},
    #   "引数": {"x": "行×特徴", "y": "目的", "sample_weight": "行ごとの重み(Noneは全部同じ)"},
    #   "戻り値": {"model": "自分"},
    #   "エラー": {"ValueError": "使えない値がある"}
    # }
    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight=None) -> Self:
        target = np.asarray(y, dtype=np.float32).reshape(-1)
        self._train(x, target, False, sample_weight)
        return self

    # {
    #   "責務": {"predict": "値を予想する"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"values": "行ごとの予想"}
    # }
    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._output(x)
