# {
#   "責務": {
#     "analog":
#       "今の値動きの形に似た過去の形を探し、その後の変化から値(類似チャート)を作る"
#   },
#   "補足": [
#     "形は、指定の分の区切りの終値の、直近の対数の変化を、平均0、長さ1にした値です",
#     "足がある区切りだけを使い、区切りが終わってから使います",
#     "0でない変化が形の本数の半分以上の形だけを使います(ほぼ横ばいの形を除く)",
#     "予測の時刻の値には、作り直しの時刻までに正解が確定した行だけを使います",
#     "近い形は、内積の大きい順に選びます。計算はPyTorchで、GPUが使えればGPUです",
#     "GPUのメモリが足りない場合は、まとめる行の数を半分にし、1行でも足りなければCPUにします",
#     "PyTorchは大きいので、近い形を探す時だけ読み込みます"
#   ]
# }
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.labels import make_labels
from fx_trader.predict.rating import bucket_bars
from fx_trader.predict.sequence import TorchMissing, require_torch
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import label_end_ms, prediction_window

_DAY_MS = 86_400_000
# 形を一度に作る行の数。途中の値のメモリを抑える
_SHAPE_ROWS = 65_536
# 変化の平均との差の長さがこれ以下なら、形を作れないとする。丸め誤差だけの差を形にしない
_MIN_NORM = 1e-12
# 一度に探す予測の時刻の行の数の上限
_BATCH_ROWS = 256
# 一度に持つ内積の数(行の数×過去の形の数)の上限。float32で256MB
_BATCH_CELLS = 2**26


# {
#   "責務": {"Library": "過去の形と、その後の変化、正解が確定する時刻を保持する"},
#   "フィールド": {
#     "shapes": "行ごとの形(float32の行の数×形の本数)。平均0、長さ1",
#     "outcome": "正解の対数の変化÷形の期間の1本の対数の変化の標準偏差(float32)",
#     "label_ms": "正解が確定する時刻(int64、昇順)"
#   }
# }
@dataclass(frozen=True, eq=False)
class Library:
    shapes: np.ndarray
    outcome: np.ndarray
    label_ms: np.ndarray


# {
#   "責務": {"build_library": "長い期間の1分足から、過去の形の一覧を作る"},
#   "処理": [
#     "過去の形の間隔と形の区切りの両方の時刻に終わる足のうち、予想する時刻の行を選ぶ",
#     "正解が作れる行にする",
#     "行を正解が確定する時刻の順に並べる",
#     "行の時刻までに終わった区切りから形を作り、作れない行を除く",
#     "正解の中値の対数の変化を、形の期間の1本の変化の標準偏差で割る"
#   ],
#   "引数": {
#     "series": "1分足", "horizon_min": "予想の時間幅(分)", "step_min": "形の区切りの分",
#     "market": "fxかcrypto", "window": "形の本数(2以上)",
#     "library_step_min": "過去の形の間隔(分)"
#   },
#   "戻り値": {"library": "過去の形。行がなければ長さ0"},
#   "エラー": {"ValueError": "1日後で、市場の種類がfxでもcryptoでもない"},
#   "補足": [
#     "予想する時刻は、指標の予想役の対応と同じくsessions.prediction_windowで決めます",
#     "正解は、labels.make_labelsと同じく、途中の分に抜けがない行だけです"
#   ]
# }
def build_library(
    series: Series,
    horizon_min: int,
    step_min: int,
    *,
    market: str,
    window: int,
    library_step_min: int,
) -> Library:
    ends = series.ts_ms + MINUTE_MS
    # 区切りの途中の行は、形の終わりと正解の始まりがずれるので、区切りの終わりの行だけにする
    on_step = ends % (step_min * MINUTE_MS) == 0
    index = np.flatnonzero(on_step & (ends % (library_step_min * MINUTE_MS) == 0))
    del ends, on_step
    stamps = series.ts_ms[index] + MINUTE_MS
    index = index[prediction_window(stamps, horizon_min, market=market)]
    labels = make_labels(series, index, horizon_min, market=market)
    index, change = index[labels.valid], labels.change[labels.valid]
    stamps = series.ts_ms[index] + MINUTE_MS
    label_ms = np.asarray(label_end_ms(stamps, horizon_min, market=market), dtype=np.int64)
    # 形を作る前に順を決めて、形の大きい配列を並べ替えない
    order = np.argsort(label_ms, kind="stable")
    index, change = index[order], change[order]
    stamps, label_ms = stamps[order], label_ms[order]
    shapes, spread, valid = _shapes(series, stamps, step_min, window)
    now = series.close[index]
    # 価格が0以下の行は、対数の変化が作れない
    valid &= (now > 0) & (now + change > 0)
    if not valid.all():
        shapes, spread, label_ms = shapes[valid], spread[valid], label_ms[valid]
        now, change = now[valid], change[valid]
    outcome = (np.log1p(change / now) / spread).astype(np.float32)
    return Library(shapes, outcome, label_ms)


# {
#   "責務": {"analog_values": "予測の時刻ごとに、近い過去の形のその後の変化の平均を返す"},
#   "処理": [
#     "時刻までに終わった区切りから、今の形を作る",
#     "時刻以前の最後の作り直しの時刻までに、正解が確定した過去の行の数を求める",
#     "形が作れて、行の数が近い形の数以上の時刻を選ぶ",
#     "その行の中から内積の大きい順に選び、結果を平均する"
#   ],
#   "引数": {
#     "library": "過去の形(label_msの昇順)", "series": "予測する銘柄の1分足",
#     "ts_ms": "値を求める予測の時刻", "step_min": "形の区切りの分", "window": "形の本数",
#     "neighbors": "近い形の数", "refit_days": "UTCの1970年1月1日から数える作り直しの間隔(日)",
#     "device": "cpuかcuda。NoneはCUDAが使えればcuda、使えなければcpu",
#     "check": "使う行の数の組の間で呼ぶ、時間の上限を調べる関数。Noneは呼ばない"
#   },
#   "戻り値": {"values": "ts_msと同じ順の値(float64)。作れない時刻はnan"},
#   "エラー": {
#     "ValueError":
#       "過去の形の本数がwindowと違うか、確定の時刻が昇順でないか、neighborsが1より小さい",
#     "TorchMissing": "値を作る時刻があるのに、PyTorchがないか読み込めない",
#     "TimeoutError": "checkが時間の上限を超えたと判定した"
#   }
# }
def analog_values(
    library: Library,
    series: Series,
    ts_ms: np.ndarray,
    step_min: int,
    *,
    window: int,
    neighbors: int,
    refit_days: int,
    device: str | None = None,
    check: Callable[[str], None] | None = None,
) -> np.ndarray:
    if library.shapes.ndim != 2 or library.shapes.shape[1] != window:
        raise ValueError(f"過去の形の本数が違います: {library.shapes.shape}、指定は{window}")
    if np.any(library.label_ms[1:] < library.label_ms[:-1]):
        raise ValueError("過去の形は、正解が確定する時刻の昇順にします")
    if neighbors < 1:
        raise ValueError(f"近い形の数は1以上にします: {neighbors}")
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    values = np.full(len(ts_ms), np.nan)
    shapes, _, valid = _shapes(series, ts_ms, step_min, window)
    period = refit_days * _DAY_MS
    # 確定の順に並んでいるので、作り直しの時刻までの行は先頭からの区間になる
    counts = np.searchsorted(library.label_ms, ts_ms // period * period, side="right")
    rows = np.flatnonzero(valid & (counts >= neighbors))
    if len(rows):
        values[rows] = _search(
            _require_torch(), library, shapes[rows], counts[rows], neighbors, device, check
        )
    return values


# {
#   "責務": {"_shapes": "時刻ごとに、その時刻までに終わった区切りの終値から形を作る"},
#   "処理": [
#     "1分足を区切りの足にまとめ、時刻までに終わった最後の区切りを探す",
#     "直近の対数の変化を、決まった行の数ずつ取り出す",
#     "0でない変化がwindow//2本未満の行は作らない",
#     "平均を引き、長さで割る。長さがない行は作らない"
#   ],
#   "引数": {
#     "series": "1分足", "ts_ms": "予測の時刻", "step_min": "区切りの分", "window": "形の本数"
#   },
#   "戻り値": [
#     "行ごとの形(float32)。作れない行は0",
#     "行ごとの、形の期間の1本の対数の変化の母標準偏差。作れない行はnan",
#     "形が作れた行はTrue"
#   ],
#   "補足": ["区切りが足りない行と、終値が0以下の区切りを含む行は作りません"]
# }
def _shapes(
    series: Series, ts_ms: np.ndarray, step_min: int, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bars = bucket_bars(series, step_min)
    shapes = np.zeros((len(ts_ms), window), dtype=np.float32)
    spread = np.full(len(ts_ms), np.nan)
    last = np.searchsorted(bars.ts_ms + step_min * MINUTE_MS, ts_ms, side="right") - 1
    # 形には、変化の数より1本多い区切りが必要
    rows = np.flatnonzero(last >= window)
    if len(rows):
        # 0以下の価格の変化は有限でなくなり、その行は形を作らない
        with np.errstate(divide="ignore", invalid="ignore"):
            changes = np.diff(np.log(bars.close))
            offsets = np.arange(-window, 0)
            for first in range(0, len(rows), _SHAPE_ROWS):
                part = rows[first : first + _SHAPE_ROWS]
                # changes[i]は区切りiからi+1への変化なので、最後の区切りの手前までを取る
                values = changes[last[part][:, None] + offsets]
                # ほぼ横ばいの形は、1本の変化だけで長さ1になり、結果が極端に大きくなる
                moving = np.count_nonzero(values, axis=1) >= window // 2
                values -= values.mean(axis=1, keepdims=True)
                length = np.sqrt(np.einsum("ij,ij->i", values, values))
                found = moving & np.isfinite(length) & (length > _MIN_NORM)
                made = part[found]
                shapes[made] = values[found] / length[found, None]
                spread[made] = length[found] / np.sqrt(window)
    return shapes, spread, ~np.isnan(spread)


# {
#   "責務": {"_require_torch": "PyTorchを読み込んで返す"},
#   "処理": ["sequence.require_torchで読み込み、失敗の理由を類似チャート向けにする"],
#   "引数": {},
#   "戻り値": {"torch": "torchのモジュール"},
#   "エラー": {"TorchMissing": "PyTorchがないか、読み込めない"}
# }
def _require_torch() -> ModuleType:
    try:
        return require_torch()
    except TorchMissing as error:
        raise TorchMissing(
            f"analogにはPyTorchが必要です。追加の依存deepを入れてください: {error.__cause__}"
        ) from error


# {
#   "責務": {"_search": "今の形ごとに近い過去の形を探し、結果の平均を返す"},
#   "処理": [
#     "装置の指定がなければ、CUDAが使えればcuda、使えなければcpuにする",
#     "使う行の範囲の過去の形を、装置へ1回だけ送る",
#     "使う行の数が同じ時刻をまとめて、上限の行の数ずつ計算する",
#     "GPUのメモリが足りなければ、行の数を半分にしてやり直す",
#     "1行でも足りないか、過去の形が載らなければ、CPUでやり直す"
#   ],
#   "引数": {
#     "torch": "torchのモジュール", "library": "過去の形", "queries": "今の形(float32)",
#     "counts": "行ごとの、使える過去の行の数(neighbors以上)", "neighbors": "近い形の数",
#     "device": "cpuかcuda(cuda:0などを含む)かNone",
#     "check": "組の前に呼ぶ、時間の上限を調べる関数かNone"
#   },
#   "戻り値": {"values": "行ごとの値(float64)"},
#   "副作用": {"GPUのメモリ": "計算の後に返します"},
#   "エラー": {
#     "OutOfMemoryError": "cuda(cuda:0などを含む)以外の装置のメモリ不足",
#     "TimeoutError": "checkが時間の上限を超えたと判定した"
#   }
# }
def _search(
    torch: ModuleType,
    library: Library,
    queries: np.ndarray,
    counts: np.ndarray,
    neighbors: int,
    device: str | None,
    check: Callable[[str], None] | None = None,
) -> np.ndarray:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    largest = int(counts.max())
    values = np.empty(len(queries))
    groups, group = np.unique(counts, return_inverse=True)
    batch = _BATCH_ROWS
    stored = None
    for number, count in enumerate(groups.tolist()):
        if check is not None:
            # 例外はGPUの後始末をせずに伝える。呼び出し元のプロセスで領域は返る
            check(f"analogの近い形の探索 {number + 1}/{len(groups)}")
        rows = np.flatnonzero(group == number)
        done = 0
        while done < len(rows):
            part = rows[done : done + min(batch, max(1, _BATCH_CELLS // count))]
            try:
                if stored is None:
                    stored = (
                        _upload(torch, library.shapes[:largest], device),
                        _upload(torch, library.outcome[:largest], device),
                    )
                values[part] = _batch_mean(torch, stored, queries[part], count, neighbors, device)
                done += len(part)
                continue
            except torch.cuda.OutOfMemoryError:
                if not _is_cuda(device):
                    raise
            # 例外の外で、失敗した計算の値を手放してからGPUの領域を返す
            if stored is not None and len(part) > 1:
                batch = len(part) // 2
            else:
                device, stored, batch = "cpu", None, _BATCH_ROWS
            torch.cuda.empty_cache()
    stored = None
    if _is_cuda(device):
        torch.cuda.empty_cache()
    return values


# {
#   "責務": {"_is_cuda": "装置の指定がCUDAかを返す"},
#   "処理": ["cudaで始まるかを調べる。cuda:0のような番号付きも含める"],
#   "引数": {"device": "装置の名前"},
#   "戻り値": {"cuda": "CUDAならTrue"}
# }
def _is_cuda(device: str) -> bool:
    return str(device).startswith("cuda")


# {
#   "責務": {"_upload": "numpyの配列をfloat32のtensorにして装置へ送る"},
#   "処理": ["連続した書き込める配列にしてから、装置へ移す"],
#   "引数": {"torch": "torchのモジュール", "array": "配列", "device": "装置"},
#   "戻り値": {"tensor": "装置の上のtensor。CPUでは元の配列を共有する場合がある"}
# }
def _upload(torch: ModuleType, array: np.ndarray, device: str):
    return torch.from_numpy(np.require(array, np.float32, ["C", "W"])).to(device)


# {
#   "責務": {"_batch_mean": "まとめた今の形ごとに、内積の大きい過去の行の結果を平均する"},
#   "処理": [
#     "使える行との内積を行列の積で求める",
#     "大きい順に指定の数を選んで、結果の平均を求める"
#   ],
#   "引数": {
#     "torch": "torchのモジュール", "stored": "装置の上の過去の形と結果のtensorの組",
#     "queries": "今の形(float32)", "count": "先頭から使える行の数", "neighbors": "近い形の数",
#     "device": "装置"
#   },
#   "戻り値": {"values": "行ごとの平均(float64)"}
# }
def _batch_mean(
    torch: ModuleType, stored: tuple, queries: np.ndarray, count: int, neighbors: int, device: str
) -> np.ndarray:
    shapes, outcome = stored
    scores = _upload(torch, queries, device) @ shapes[:count].T
    picked = torch.topk(scores, neighbors, dim=1, sorted=False).indices
    return outcome[picked].mean(dim=1, dtype=torch.float64).cpu().numpy()
