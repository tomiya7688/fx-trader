# {
#   "責務": {"screening": "特徴を、方向、値幅、場面、形の使い道ごとに選り分ける"},
#   "補足": [
#     "値は、月ごとの順位の相関を銘柄で平均し、期間ごとに平均とt値を出します",
#     "区切り(三分位、五分位)と形の対応は、最初の期間(発見)だけから決めます",
#     "候補は、発見の期間で誤りの割合を抑えて残り、確認の期間で同じ向きのt値が2以上の組です",
#     "形の使い道は発見の期間が学習に使われるので、確認の期間の値で誤りの割合を抑えます",
#     "最後の期間は候補の判定に使いません",
#     "これは特徴の使い道の分け方で、手法の合否ではありません",
#     "順位の相関は、PyTorchがあればGPUかCPUでまとめて、ない環境ではNumPyで1つずつ計算します"
#   ]
# }
import warnings

import numpy as np
from scipy import stats

from fx_trader.discovery.stats import bh_fdr
from fx_trader.predict.gpu_models import default_device, torch_or_none

_FDR = 0.1
_CONFIRM_T = 2.0
_MIN_ROWS = 60
_MIN_MONTHS = 6
# 一度にまとめて順位を付ける特徴の数
_FEATURES_AT_ONCE = 16


# {
#   "責務": {"_check_months": "行の数がそろい、月が昇順に並んでいることを確かめる"},
#   "引数": {"month": "行の月番号", "rows": "値の行の数の一覧"},
#   "戻り値": [],
#   "エラー": {"ValueError": "空か、行の数が違うか、月が昇順でない"}
# }
def _check_months(month: np.ndarray, *rows: int) -> None:
    if not len(month) or any(n != len(month) for n in rows):
        raise ValueError("値と月は、同じ行の数(1以上)にします")
    if np.any(np.diff(month) < 0):
        raise ValueError("月は昇順に並べます")


# {
#   "責務": {"monthly_rank_ic": "月ごとの、2つの値の順位の相関を返す"},
#   "処理": ["月の中で両方が有限の行だけ使う", "行が足りないか、片方が一定の月はnan"],
#   "引数": {"x": "値", "y": "値", "month": "行の月番号(昇順)", "min_rows": "月に必要な行の数"},
#   "戻り値": ["月番号", "相関"]
# }
def monthly_rank_ic(
    x: np.ndarray, y: np.ndarray, month: np.ndarray, min_rows: int = _MIN_ROWS
) -> tuple[np.ndarray, np.ndarray]:
    _check_months(month, len(x), len(y))
    months, first = np.unique(month, return_index=True)
    edges = np.append(first, len(month))
    finite = np.isfinite(x) & np.isfinite(y)
    out = np.full(len(months), np.nan)
    for at, (begin, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        keep = finite[begin:end]
        if keep.sum() < min_rows:
            continue
        a = stats.rankdata(x[begin:end][keep])
        b = stats.rankdata(y[begin:end][keep])
        a -= a.mean()
        b -= b.mean()
        scale = np.sqrt((a @ a) * (b @ b))
        if scale > 0:
            out[at] = (a @ b) / scale
    return months, out


# {
#   "責務": {"monthly_rank_ic_many": "特徴の行ごとに、月ごとの順位の相関をまとめて返す"},
#   "処理": [
#     "PyTorchがあれば、月を並べた行列にして一度に順位を付ける",
#     "GPUのメモリが足りない場合はCPUで計算する",
#     "PyTorchがない環境では、1行ずつmonthly_rank_icで計算する"
#   ],
#   "引数": {
#     "x": "特徴×行", "y": "目的。行の1次元か、特徴×行", "month": "行の月番号(昇順)",
#     "min_rows": "月に必要な行の数", "device": "装置。NoneはCUDAが使えればcuda"
#   },
#   "戻り値": ["月番号", "特徴×月の相関"]
# }
def monthly_rank_ic_many(
    x: np.ndarray,
    y: np.ndarray,
    month: np.ndarray,
    min_rows: int = _MIN_ROWS,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    y = np.broadcast_to(np.asarray(y, dtype=np.float64), x.shape)
    _check_months(month, x.shape[1])
    months = np.unique(month)
    torch = torch_or_none()
    if torch is None:
        found = [monthly_rank_ic(a, b, month, min_rows)[1] for a, b in zip(x, y, strict=True)]
        return months, np.vstack(found)
    where = default_device(torch, device)
    try:
        return months, _ranked(torch, x, y, month, min_rows, where)
    except torch.cuda.OutOfMemoryError:
        warnings.warn("GPUのメモリが足りないため、順位の相関をCPUで計算します", stacklevel=2)
        torch.cuda.empty_cache()
        return months, _ranked(torch, x, y, month, min_rows, "cpu")


# {
#   "責務": {"_average_ranks": "最後の次元の順位(同じ値は平均の順位)を返す"},
#   "引数": {"torch": "torch", "values": "値", "mask": "使う位置"},
#   "戻り値": {"ranks": "順位(0始まり)。使わない位置の値は意味を持たない"}
# }
def _average_ranks(torch, values, mask):
    length = values.shape[-1]
    ordered, order = torch.where(mask, values, torch.inf).sort(dim=-1)
    position = torch.arange(length, device=values.device).expand(ordered.shape)
    edge = torch.ones_like(ordered[..., :1], dtype=torch.bool)
    changed = ordered[..., 1:] != ordered[..., :-1]
    starts = torch.cat((edge, changed), dim=-1)
    ends = torch.cat((changed, edge), dim=-1)
    first = torch.where(starts, position, 0).cummax(dim=-1).values
    last = torch.where(ends, position, length - 1).flip(-1).cummin(dim=-1).values.flip(-1)
    ranks = torch.empty_like(values)
    return ranks.scatter_(-1, order, (first + last).to(values.dtype) / 2)


# {
#   "責務": {"_ranked": "指定の装置で、特徴×月の順位の相関を計算する"},
#   "処理": [
#     "月ごとの行を、長さをそろえた行列に並べる",
#     "特徴をまとめて、両方が有限の位置の順位を付け、相関にする"
#   ],
#   "引数": {
#     "torch": "torch", "x": "特徴×行", "y": "特徴×行", "month": "月",
#     "min_rows": "必要な行の数", "where": "装置"
#   },
#   "戻り値": {"ic": "特徴×月(float64)"}
# }
def _ranked(torch, x, y, month, min_rows: int, where: str) -> np.ndarray:
    _, first, count = np.unique(month, return_index=True, return_counts=True)
    offset = np.arange(int(count.max()))
    inside = offset < count[:, None]
    rows = torch.as_tensor(np.where(inside, first[:, None] + offset, 0), device=where)
    inside = torch.as_tensor(inside, device=where)
    out = np.full((len(x), len(count)), np.nan)
    for begin in range(0, len(x), _FEATURES_AT_ONCE):
        part = slice(begin, begin + _FEATURES_AT_ONCE)
        a = torch.as_tensor(np.array(x[part]), device=where)[:, rows]
        b = torch.as_tensor(np.array(y[part]), device=where)[:, rows]
        mask = inside & torch.isfinite(a) & torch.isfinite(b)
        used = mask.sum(dim=-1)
        centered = []
        for values in (a, b):
            ranks = torch.where(mask, _average_ranks(torch, values, mask), 0.0)
            mean = ranks.sum(dim=-1, keepdim=True) / used.clamp(min=1)[..., None]
            centered.append(torch.where(mask, ranks - mean, 0.0))
        left, right = centered
        scale = ((left * left).sum(dim=-1) * (right * right).sum(dim=-1)).sqrt()
        ic = (left * right).sum(dim=-1) / scale
        ic = torch.where((used >= min_rows) & (scale > 0), ic, torch.nan)
        out[part] = ic.cpu().numpy()
    return out


# {
#   "責務": {"_pool": "銘柄ごとの月の値を、月番号ごとに平均する"},
#   "引数": {"parts": "(月番号, 値)の一覧"},
#   "戻り値": ["月番号", "銘柄の平均(値がない月はnan)"]
# }
def _pool(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    months = np.unique(np.concatenate([m for m, _ in parts]))
    total = np.zeros(len(months))
    count = np.zeros(len(months))
    for own, values in parts:
        at = np.searchsorted(months, own)
        keep = np.isfinite(values)
        total[at[keep]] += values[keep]
        count[at[keep]] += 1
    return months, np.where(count > 0, total / np.maximum(count, 1), np.nan)


# {
#   "責務": {"_summary": "期間ごとの、月の値の平均、t値、月の数を返す"},
#   "引数": {
#     "months": "月番号", "values": "月の値",
#     "periods": "名前から(開始の月, 終わりの月の次)への辞書"
#   },
#   "戻り値": {"summary": "期間ごとの辞書。月が足りない期間のtは0"}
# }
def _summary(months: np.ndarray, values: np.ndarray, periods: dict) -> dict:
    out = {}
    for name, (low, high) in periods.items():
        own = values[(months >= low) & (months < high) & np.isfinite(values)]
        mean = float(own.mean()) if len(own) else 0.0
        spread = float(own.std(ddof=1)) if len(own) >= _MIN_MONTHS else 0.0
        t = mean / (spread / np.sqrt(len(own))) if spread > 0 else 0.0
        out[name] = {"ic": round(mean, 5), "t": round(float(t), 3), "months": int(len(own))}
    return out


# {
#   "責務": {"_gate_edges": "最初の期間の三分位の境目を返す"},
#   "引数": {"feature": "特徴", "learn": "最初の期間の行"},
#   "戻り値": ["下の境目", "上の境目。行が足りなければどちらもnan"]
# }
def _gate_edges(feature: np.ndarray, learn: np.ndarray) -> tuple[float, float]:
    seen = feature[learn & np.isfinite(feature)]
    if len(seen) < _MIN_ROWS:
        return np.nan, np.nan
    low, high = np.quantile(seen, (1 / 3, 2 / 3))
    return float(low), float(high)


# {
#   "責務": {"_shape": "特徴の五分位ごとの先の値動きの平均を、特徴の値の代わりにする"},
#   "処理": ["区切りと平均は最初の期間だけから決める"],
#   "引数": {"feature": "特徴", "target": "先の値動き", "learn": "最初の期間の行"},
#   "戻り値": {"mapped": "行ごとの、区分の平均。作れない行はnan"}
# }
def _shape(feature: np.ndarray, target: np.ndarray, learn: np.ndarray) -> np.ndarray:
    use = learn & np.isfinite(feature) & np.isfinite(target)
    if use.sum() < 5 * _MIN_ROWS:
        return np.full(len(feature), np.nan)
    edges = np.quantile(feature[use], (0.2, 0.4, 0.6, 0.8))
    group = np.searchsorted(edges, feature, side="right")
    total = np.bincount(group[use], weights=target[use], minlength=5)
    count = np.bincount(group[use], minlength=5)
    mean = total / np.maximum(count, 1)
    return np.where(np.isfinite(feature), mean[group], np.nan)


# {
#   "責務": {"_symbol_values": "1銘柄と1つの先の長さの、使い道ごとの特徴×月の値を返す"},
#   "処理": [
#     "場面は、基本の合図を特徴の上の区分と下の区分に分けた相関の差",
#     "形は、最初の期間の五分位の平均に置き換えた値の相関"
#   ],
#   "引数": {
#     "table": "銘柄の表", "values": "特徴×行", "horizon": "先の長さ", "learn": "最初の期間の行"
#   },
#   "戻り値": ["月番号", "使い道から特徴×月の値への辞書"]
# }
def _symbol_values(table: dict, values: np.ndarray, horizon, learn: np.ndarray):
    month = table["month"]
    direction = table["targets"]["direction"][horizon]
    months, own = monthly_rank_ic_many(values, direction, month)
    found = {"方向": own}
    found["値幅"] = monthly_rank_ic_many(values, table["targets"]["size"][horizon], month)[1]
    mapped = np.vstack([_shape(feature, direction, learn) for feature in values])
    found["形"] = monthly_rank_ic_many(mapped, direction, month)[1]
    edges = np.array([_gate_edges(feature, learn) for feature in values])
    sides = (values > edges[:, 1:], values <= edges[:, :1])
    for base, signal in table["bases"].items():
        high, low = (
            monthly_rank_ic_many(
                np.where(side, signal, np.nan), direction, month, min_rows=_MIN_ROWS // 3
            )[1]
            for side in sides
        )
        found[f"場面:{base}"] = high - low
    return months, found


# {
#   "責務": {"screen": "全部の特徴を、使い道と先の長さごとに測り、候補の印を付ける"},
#   "処理": [
#     "方向は先の値動き、値幅は先の値動きの大きさとの相関",
#     "場面は、基本の合図の効き方の差",
#     "形は、最初の期間の五分位の平均に置き換えた値と、先の値動きの相関",
#     "誤りの割合は、形とそれ以外で別に、全部の組をまとめて抑える"
#   ],
#   "引数": {
#     "tables":
#       "銘柄から month, features, bases, targets(direction, size の長さごとの値)への辞書",
#     "periods": "名前から(開始の月, 終わりの月の次)への辞書。順に発見、確認、後"
#   },
#   "戻り値": {"rows": "feature、use、horizon、periods、q、candidateの辞書の一覧"}
# }
def screen(tables: dict, periods: dict) -> list[dict]:
    names = list(periods)
    first, second = names[0], names[1]
    symbols = list(tables)
    sample = tables[symbols[0]]
    learn = {
        s: (t["month"] >= periods[first][0]) & (t["month"] < periods[first][1])
        for s, t in tables.items()
    }
    features = list(sample["features"])
    horizons = list(sample["targets"]["direction"])
    measured = {}
    for symbol, table in tables.items():
        values = np.vstack([table["features"][name] for name in features]).astype(np.float64)
        for horizon in horizons:
            measured[(symbol, horizon)] = _symbol_values(table, values, horizon, learn[symbol])
    rows = []
    for at, feature in enumerate(features):
        for horizon in horizons:
            for use in measured[(symbols[0], horizon)][1]:
                parts = [
                    (measured[(s, horizon)][0], measured[(s, horizon)][1][use][at]) for s in symbols
                ]
                months, pooled = _pool(parts)
                rows.append(
                    {
                        "feature": feature,
                        "use": use,
                        "horizon": horizon,
                        "periods": _summary(months, pooled, periods),
                    }
                )
    # 誤りの割合: 形は確認の期間、それ以外は発見の期間のp値でまとめて抑える
    for shaped in (False, True):
        own = [row for row in rows if (row["use"] == "形") == shaped]
        span = second if shaped else first
        p = []
        for row in own:
            part = row["periods"][span]
            ready = part["months"] >= _MIN_MONTHS
            value = float(2 * stats.t.sf(abs(part["t"]), part["months"] - 1)) if ready else 1.0
            # 形は正の相関だけが意味を持つ
            p.append(value if not shaped or part["t"] > 0 else 1.0)
        passed, adjusted = bh_fdr(np.array(p), _FDR)
        for row, ok, q in zip(own, passed, adjusted, strict=True):
            early, check = row["periods"][first], row["periods"][second]
            same = (
                check["t"] >= _CONFIRM_T
                if shaped
                else check["t"] * np.sign(early["t"]) >= _CONFIRM_T
            )
            row["q"] = round(float(q), 5)
            row["candidate"] = bool(ok and same)
    return rows
