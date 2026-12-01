# {
#   "責務": {"gpu_models": "ridge回帰と、勾配ブースティングの回帰の木を、GPUを基本に学ぶ"},
#   "補足": [
#     "scikit-learnの勾配ブースティングはGPUを使えないため、同じ考え方の木をPyTorchで作ります",
#     "目的は2乗誤差だけです。木は決まった深さまで、段ごとに全部の節を分けます",
#     "分ける得がないか、葉の行の最小数を満たせない節は、分けずに左へ全部送ります",
#     "値の区切りは学ぶ行だけから決めます。欠けた値は別の区分にし、節ごとに左右の良い側へ送ります",
#     "装置の順は、GPU、CPUのPyTorch、PyTorchがない環境ではscikit-learnです",
#     "GPUのメモリが足りなければ、一度に数える特徴を減らし、それでも足りなければCPUにします",
#     "PyTorchは大きいので、呼ばれた時に読み込みます",
#     "勾配は固定小数の整数にして足します。足す順番に左右されず、GPUとCPUで同じ木になります",
#     "目的は平均を引いて最大の離れで割ってから学びます。目的の単位で分け方が変わりません",
#     "入力の無限大は、scikit-learnと同じく受け付けません"
#   ]
# }
import math
import warnings
from typing import Self

import numpy as np

# 区切りを決める時に使う行の数の上限
_EDGE_ROWS = 200_000
# 度数をまとめて数える特徴の数。大きいほど速く、GPUのメモリを多く使う
_FEATURES_AT_ONCE = 32


# {
#   "責務": {"require_torch": "PyTorchを読み込んで返す"},
#   "処理": [
#     "呼ばれた時に、時系列の模型の読み込みの部品を使う",
#     "先に読み込むと、模型の部品と互いに読み込み合う"
#   ],
#   "引数": {},
#   "戻り値": {"torch": "torchのモジュール"},
#   "エラー": {"TorchMissing": "PyTorchがないか、読み込めない"}
# }
def require_torch():
    from fx_trader.predict.sequence import require_torch as load

    return load()


# {
#   "責務": {"torch_or_none": "PyTorchを返す。ない環境ではNone"},
#   "引数": {},
#   "戻り値": {"torch": "torchのモジュールかNone"}
# }
def torch_or_none():
    from fx_trader.predict.sequence import TorchMissing

    try:
        return require_torch()
    except TorchMissing:
        return None


# {
#   "責務": {"default_device": "使う装置の名前を返す"},
#   "引数": {"torch": "torch", "device": "cpuかcuda。NoneはCUDAが使えればcuda"},
#   "戻り値": {"device": "装置の名前"}
# }
def default_device(torch, device: str | None) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


# {
#   "責務": {"_require_finite": "使えない値がないことを確かめる"},
#   "引数": {"name": "値の名前", "values": "調べる値", "missing": "nanを欠けた値として許すか"},
#   "戻り値": [],
#   "エラー": {"ValueError": "無限大があるか、許さないnanがある"}
# }
def _require_finite(name: str, values: np.ndarray, missing: bool = False) -> None:
    bad = np.isinf(values) if missing else ~np.isfinite(values)
    if bad.any():
        raise ValueError(f"{name}に使えない値(無限大かnan)があります")


# {
#   "責務": {"ridge_predict": "ridge回帰を学び、予測を返す"},
#   "処理": [
#     "値と目的の平均を引き、切片には罰をかけずに正規方程式を解く",
#     "PyTorchがない環境ではscikit-learn、GPUのメモリが足りない場合はCPUで解く"
#   ],
#   "引数": {
#     "x_train": "学ぶ行×特徴(有限)", "y_train": "目的", "x_test": "予測する行×特徴",
#     "alpha": "罰の強さ", "device": "装置"
#   },
#   "戻り値": {"prediction": "予測(float64)"}
# }
def ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 10.0,
    device: str | None = None,
) -> np.ndarray:
    for name, values in (("x_train", x_train), ("y_train", y_train), ("x_test", x_test)):
        _require_finite(name, np.asarray(values))
    torch = torch_or_none()
    if torch is None:
        from sklearn.linear_model import Ridge

        return Ridge(alpha=alpha).fit(x_train, y_train).predict(x_test).astype(np.float64)
    where = default_device(torch, device)
    try:
        return _solve(torch, x_train, y_train, x_test, alpha, where)
    except torch.cuda.OutOfMemoryError:
        warnings.warn("GPUのメモリが足りないため、ridgeをCPUで解きます", stacklevel=2)
        torch.cuda.empty_cache()
        return _solve(torch, x_train, y_train, x_test, alpha, "cpu")


# {
#   "責務": {"_solve": "指定の装置で正規方程式を解き、予測を返す"},
#   "引数": {
#     "torch": "torch", "x_train": "学ぶ行", "y_train": "目的", "x_test": "予測する行",
#     "alpha": "罰の強さ", "where": "装置"
#   },
#   "戻り値": {"prediction": "予測(float64)"}
# }
def _solve(torch, x_train, y_train, x_test, alpha: float, where: str) -> np.ndarray:
    x = torch.as_tensor(np.asarray(x_train), device=where).double()
    y = torch.as_tensor(np.asarray(y_train), device=where).double()
    mean_x, mean_y = x.mean(dim=0), y.mean()
    x = x - mean_x
    square = x.T @ x
    square.diagonal().add_(alpha)
    weights = torch.linalg.solve(square, x.T @ (y - mean_y))
    test = torch.as_tensor(np.asarray(x_test), device=where).double()
    return ((test - mean_x) @ weights + mean_y).cpu().numpy()


# {
#   "責務": {"BoostedTrees": "2乗誤差の勾配ブースティングの回帰の木"},
#   "フィールド": {
#     "trees": "木の本数", "depth": "木の深さ", "learning_rate": "1本の効き",
#     "min_leaf": "葉の行の最小数",
#     "l2": "葉の値の罰", "bins": "値の区分の数", "device": "指定の装置",
#     "used": "実際に学んだ装置(cuda、cpu、sklearn)。学ぶ前はNone",
#     "_library": "PyTorchがない環境で使う学習器", "_edges": "特徴ごとの区切り",
#     "_base": "目的の平均", "_unit": "目的の平均からの最大の離れ", "_width": "学んだ特徴の数",
#     "_grown": "木ごとの節と葉の値(目的の単位で割った値)"
#   }
# }
class BoostedTrees:
    # {
    #   "責務": {"__init__": "設定を保持する"},
    #   "引数": {
    #     "trees": "本数", "depth": "深さ", "learning_rate": "効き", "min_leaf": "葉の最小行数",
    #     "l2": "罰", "bins": "区分の数", "device": "装置"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        trees: int = 150,
        depth: int = 3,
        learning_rate: float = 0.03,
        min_leaf: int = 500,
        l2: float = 1.0,
        bins: int = 255,
        device: str | None = None,
    ) -> None:
        self.trees, self.depth, self.learning_rate = trees, depth, learning_rate
        self.min_leaf, self.l2, self.bins, self.device = min_leaf, l2, bins, device
        self.used: str | None = None
        self._library = None
        self._edges: list = []
        self._base, self._unit, self._width = 0.0, 1.0, 0
        self._grown: list = []

    # {
    #   "責務": {"fit": "使える装置を選んで学ぶ"},
    #   "処理": [
    #     "PyTorchがない環境ではscikit-learnの同じ設定の木を使う",
    #     "GPUのメモリが足りなければ、一度に数える特徴を1にし、それでも足りなければCPUで学ぶ"
    #   ],
    #   "引数": {"x": "行×特徴(nanは欠け)", "y": "目的(有限)"},
    #   "戻り値": {"model": "自分"},
    #   "副作用": {"used": "実際に学んだ装置を記録する"},
    #   "エラー": {"ValueError": "行の数が合わないか、無限大か、目的にnanがある"}
    # }
    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        values = np.asarray(x, dtype=np.float32)
        target = np.asarray(y, dtype=np.float64)
        if values.ndim != 2 or target.shape != (len(values),) or not len(values):
            raise ValueError("xは行×特徴、yは行の数の1次元です")
        _require_finite("x", values, missing=True)
        _require_finite("y", target)
        torch = torch_or_none()
        self._library = None
        self._width = values.shape[1]
        if torch is None:
            from sklearn.ensemble import HistGradientBoostingRegressor

            self._library = HistGradientBoostingRegressor(
                max_depth=self.depth, learning_rate=self.learning_rate, max_iter=self.trees,
                min_samples_leaf=self.min_leaf, l2_regularization=self.l2, max_bins=self.bins,
                early_stopping=False, random_state=0,
            ).fit(values, target)  # fmt: skip
            self.used = "sklearn"
            return self
        where = default_device(torch, self.device)
        attempts = [(where, _FEATURES_AT_ONCE)]
        if where != "cpu":
            attempts += [(where, 1), ("cpu", _FEATURES_AT_ONCE)]
        for at, (place, at_once) in enumerate(attempts):
            try:
                self._grow(torch, values, target, place, at_once)
            except torch.cuda.OutOfMemoryError:
                if at + 1 == len(attempts):
                    raise
                torch.cuda.empty_cache()
                if attempts[at + 1][0] == "cpu":
                    warnings.warn("GPUのメモリが足りないため、CPUで学びます", stacklevel=2)
                continue
            self.used = place
            break
        return self

    # {
    #   "責務": {"_grow": "指定の装置で、木を順に足して学ぶ"},
    #   "処理": [
    #     "区切りは学ぶ行から決める",
    #     "段ごとに左の子の度数だけを数え、右の子は親から引く",
    #     "葉の値は、勾配の合計と行の数から決め、効きを掛けて予測に足す"
    #   ],
    #   "引数": {
    #     "torch": "torch", "x": "行×特徴(float32)", "y": "目的(float64)",
    #     "where": "装置", "at_once": "一度に数える特徴の数"
    #   },
    #   "戻り値": []
    # }
    def _grow(self, torch, x: np.ndarray, y: np.ndarray, where: str, at_once: int) -> None:
        values = torch.as_tensor(x, device=where)
        rows = len(values)
        self._base = float(y.mean())
        self._unit = float(np.abs(y - self._base).max()) or 1.0
        target = torch.as_tensor(((y - self._base) / self._unit).astype(np.float32), device=where)
        # 勾配を整数にする倍率。全部の行を足しても64ビットの整数を超えない大きさにする
        scale = 2.0 ** min(30, math.floor(60 - math.log2(rows * 8)))
        sample = np.random.default_rng(0).permutation(rows)[:_EDGE_ROWS]
        sample = torch.as_tensor(sample, device=where)
        self._edges = []
        for column in range(values.shape[1]):
            seen = values[sample, column]
            seen = seen[torch.isfinite(seen)].sort().values
            if len(seen):
                at = (torch.arange(1, self.bins, device=where) * len(seen)) // self.bins
                self._edges.append(torch.unique(seen[at]))
            else:
                self._edges.append(seen)
        binned = self._binned(torch, values)
        del values
        prediction = torch.zeros(rows, dtype=torch.float32, device=where)
        ones = torch.ones(rows, dtype=torch.int64, device=where)
        self._grown = []
        for _ in range(self.trees):
            gradient = ((prediction - target).double() * scale).round().long()
            pair = torch.stack((gradient, ones), dim=1)
            node = torch.zeros(rows, dtype=torch.int64, device=where)
            splits = []
            parent = None
            for level in range(self.depth):
                if parent is None:
                    histogram = self._histogram(torch, binned, node, pair, 1, at_once)
                else:
                    own = torch.nonzero(node % 2 == 0)[:, 0]
                    left = self._histogram(
                        torch, binned[own], node[own] // 2, pair[own], 2 ** (level - 1), at_once
                    )
                    histogram = torch.stack((left, parent - left), dim=1).flatten(0, 1)
                split = self._split(torch, histogram, scale)
                splits.append(split)
                parent = histogram
                node = self._descend(torch, binned, node, split)
            leaves = torch.zeros((2**self.depth, 2), dtype=torch.int64, device=where)
            leaves.index_add_(0, node, pair)
            total, count = leaves[:, 0].double() / scale, leaves[:, 1].double()
            value = -total / (count + self.l2) * self.learning_rate
            value = torch.where(count > 0, value, 0.0).float()
            prediction += value[node]
            self._grown.append((splits, value))

    # {
    #   "責務": {"_binned": "値を、区切りの区分の番号にする"},
    #   "引数": {"torch": "torch", "x": "行×特徴のテンソル"},
    #   "戻り値": {"binned": "行×特徴の区分。欠けた値はbins"}
    # }
    def _binned(self, torch, x):
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        for column, edges in enumerate(self._edges):
            values = x[:, column].contiguous()
            found = torch.searchsorted(edges, values)
            out[:, column] = torch.where(torch.isnan(values), self.bins, found)
        return out

    # {
    #   "責務": {"_histogram": "節×特徴×区分ごとの、勾配の合計と行の数を数える"},
    #   "引数": {
    #     "torch": "torch", "binned": "区分", "node": "行の節", "pair": "行ごとの(勾配, 1)",
    #     "nodes": "節の数", "at_once": "一度に数える特徴の数"
    #   },
    #   "戻り値": {"histogram": "節×特徴×(区分+欠け)×2"}
    # }
    def _histogram(self, torch, binned, node, pair, nodes: int, at_once: int):
        rows, features = binned.shape
        width = self.bins + 1
        out = torch.zeros((nodes * features * width, 2), dtype=torch.int64, device=binned.device)
        for first in range(0, features, at_once):
            part = binned[:, first : first + at_once]
            count = part.shape[1]
            offset = torch.arange(first, first + count, device=binned.device)
            at = (node[:, None] * features + offset) * width + part
            source = pair[:, None, :].expand(rows, count, 2).reshape(-1, 2)
            out.index_add_(0, at.reshape(-1), source)
        return out.view(nodes, features, width, 2)

    # {
    #   "責務": {"_split": "度数から、節ごとの一番得な分け方を選ぶ"},
    #   "処理": [
    #     "区分tまでを左にする分け方を、欠けた値を左と右の両方で調べる",
    #     "欠けた値がない節は右だけを調べる。同じ得の分け方は、番号の小さい方を選ぶ",
    #     "得がないか、葉の最小数を満たせない節は、全部を左へ送る"
    #   ],
    #   "引数": {"torch": "torch", "histogram": "節×特徴×区分×2の整数", "scale": "勾配の倍率"},
    #   "戻り値": ["節の特徴", "節の区分", "欠けた値を左へ送るか"]
    # }
    def _split(self, torch, histogram, scale: float):
        nodes = histogram.shape[0]
        finite = histogram[:, :, : self.bins]
        gone = histogram[:, :, self.bins :]
        running = finite.cumsum(dim=2)
        total = running[:, :, -1:] + gone
        # 4番目の次元: 0は欠けを右、1は欠けを左。5番目の次元: 勾配と行の数
        left = torch.stack((running, running + gone), dim=3)
        right = total.unsqueeze(3) - left
        grad_left, rows_left = left[..., 0].double() / scale, left[..., 1].double()
        grad_right, rows_right = right[..., 0].double() / scale, right[..., 1].double()
        grad_all, rows_all = total[..., 0:1].double() / scale, total[..., 1:2].double()
        gain = (
            grad_left**2 / (rows_left + self.l2)
            + grad_right**2 / (rows_right + self.l2)
            - grad_all**2 / (rows_all + self.l2)
        )
        valid = (rows_left >= self.min_leaf) & (rows_right >= self.min_leaf)
        valid[..., 1] &= gone[..., 1] > 0
        gain = torch.where(valid, gain, -torch.inf).reshape(nodes, -1)
        best = gain.amax(dim=1)
        position = torch.arange(gain.shape[1], device=gain.device)
        at = torch.where(gain == best[:, None], position, gain.shape[1] - 1).amin(dim=1)
        side = at % 2
        at = at // 2
        threshold = at % self.bins
        feature = at // self.bins
        useful = best > 1e-7
        feature = torch.where(useful, feature, 0)
        threshold = torch.where(useful, threshold, self.bins)
        missing_left = torch.where(useful, side == 1, True)
        return feature, threshold, missing_left

    # {
    #   "責務": {"_descend": "1段ぶん、行を子の節へ送る"},
    #   "引数": {"torch": "torch", "binned": "区分", "node": "行の節", "split": "節の分け方"},
    #   "戻り値": {"node": "次の段の節"}
    # }
    def _descend(self, torch, binned, node, split):
        feature, threshold, missing_left = split
        value = binned.gather(1, feature[node][:, None])[:, 0]
        right = torch.where(value == self.bins, ~missing_left[node], value > threshold[node])
        return node * 2 + right.long()

    # {
    #   "責務": {"predict": "学んだ木で予測する"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"prediction": "予測(float64)"},
    #   "エラー": {"RuntimeError": "学ぶ前に呼んだ", "ValueError": "特徴の数が違うか、無限大がある"}
    # }
    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.used is None:
            raise RuntimeError("fitの前にpredictは呼べません")
        rows = np.asarray(x, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != self._width:
            raise ValueError(f"特徴の数は{self._width}です")
        _require_finite("x", rows, missing=True)
        if self._library is not None:
            return self._library.predict(rows).astype(np.float64)
        torch = require_torch()
        values = torch.as_tensor(rows, device=self.used)
        binned = self._binned(torch, values)
        out = torch.zeros(len(values), dtype=torch.float64, device=self.used)
        for splits, value in self._grown:
            node = torch.zeros(len(values), dtype=torch.int64, device=self.used)
            for split in splits:
                node = self._descend(torch, binned, node, split)
            out += value[node].double()
        return self._base + self._unit * out.cpu().numpy()
