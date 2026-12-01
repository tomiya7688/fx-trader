# {
#   "責務": {"screening": "特徴を、方向、値幅、場面、形の使い道ごとに選り分ける"},
#   "補足": [
#     "値は、そろえた特徴とそろえた値動きの積の、月ごとの平均です(相関と同じ向きの目安)",
#     "月の中の平均は引きません。引くと、重なる値動きは乱数の価格でも逆向きに見えます",
#     "特徴は発見の期間の順位に直します。方向の目的は平均を引きません(乱数なら期待値0)",
#     "区切り、そろえる値、形の対応は、最初の期間(発見)だけから決めます",
#     "候補は、発見の期間で誤りの割合を抑えて残り、確認の期間で同じ向きのt値が2以上の組です",
#     "形の使い道は発見の期間が学習に使われるので、確認の期間の値で誤りの割合を抑えます",
#     "最後の期間は候補の判定に使いません",
#     "これは特徴の使い道の分け方で、手法の合否ではありません"
#   ]
# }
import numpy as np
from scipy import stats

from fx_trader.discovery.stats import bh_fdr

_FDR = 0.1
_CONFIRM_T = 2.0
_MIN_ROWS = 60
_MIN_MONTHS = 6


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
#   "責務": {"monthly_product": "特徴の行ごとに、2つの値の積の月ごとの平均を返す"},
#   "処理": ["両方が有限の行だけ使う", "行が足りない月はnan", "平均は引かない"],
#   "引数": {
#     "x": "特徴×行(そろえた値)", "y": "そろえた目的。行の1次元か、特徴×行",
#     "month": "行の月番号(昇順)", "min_rows": "月に必要な行の数"
#   },
#   "戻り値": ["月番号", "特徴×月の値"],
#   "エラー": {"ValueError": "行の数が違うか、月が昇順でない"}
# }
def monthly_product(
    x: np.ndarray, y: np.ndarray, month: np.ndarray, min_rows: int = _MIN_ROWS
) -> tuple[np.ndarray, np.ndarray]:
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    _check_months(month, x.shape[1], np.shape(y)[-1])
    product = x * np.asarray(y, dtype=np.float64)
    months, first = np.unique(month, return_index=True)
    known = np.isfinite(product)
    total = np.add.reduceat(np.where(known, product, 0.0), first, axis=1)
    count = np.add.reduceat(known.astype(np.int64), first, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return months, np.where(count >= max(min_rows, 1), total / count, np.nan)


# {
#   "責務": {"_ranked": "特徴を、最初の期間の分布の順位(平均0、ばらつき1の目安)に直す"},
#   "処理": ["最初の期間の値の中での位置を0から1にし、0.5を引いて12の平方根を掛ける"],
#   "引数": {"values": "特徴×行", "learn": "最初の期間の行"},
#   "戻り値": {"ranked": "特徴×行。値がない行と、最初の期間の行が足りない特徴はnan"}
# }
def _ranked(values: np.ndarray, learn: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    for at, feature in enumerate(values):
        known = np.isfinite(feature)
        seen = np.sort(feature[learn & known])
        if len(seen) < _MIN_ROWS:
            continue
        low = np.searchsorted(seen, feature[known], side="left")
        high = np.searchsorted(seen, feature[known], side="right")
        out[at, known] = ((low + high) / (2 * len(seen)) - 0.5) * np.sqrt(12)
    return out


# {
#   "責務": {"_scaled": "目的を、最初の期間の値でそろえる"},
#   "処理": ["中心を指定した場合は引き、最初の期間の中心からの二乗平均の平方根で割る"],
#   "引数": {"target": "目的", "learn": "最初の期間の行", "centered": "最初の期間の平均を引くか"},
#   "戻り値": {"scaled": "そろえた値。そろえられない場合はnan"}
# }
def _scaled(target: np.ndarray, learn: np.ndarray, centered: bool) -> np.ndarray:
    seen = target[learn & np.isfinite(target)]
    if len(seen) < _MIN_ROWS:
        return np.full(len(target), np.nan)
    centre = seen.mean() if centered else 0.0
    spread = np.sqrt(np.mean((seen - centre) ** 2))
    return (target - centre) / spread if spread > 0 else np.full(len(target), np.nan)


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
#   "処理": [
#     "区切りと平均は最初の期間だけから決める",
#     "平均は、最初の期間の二乗平均の平方根でそろえる"
#   ],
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
    spread = np.sqrt(np.mean(mean[group[use]] ** 2))
    if not spread > 0:
        return np.full(len(feature), np.nan)
    return np.where(np.isfinite(feature), mean[group] / spread, np.nan)


# {
#   "責務": {"_symbol_values": "1銘柄と1つの先の長さの、使い道ごとの特徴×月の値を返す"},
#   "処理": [
#     "場面は、そろえた基本の合図と値動きの積を、特徴の上の区分と下の区分で平均した差",
#     "形は、最初の期間の五分位の平均に置き換えた値と値動きの積"
#   ],
#   "引数": {
#     "table": "銘柄の表", "values": "特徴×行", "ranked": "順位に直した特徴×行",
#     "horizon": "先の長さ", "learn": "最初の期間の行"
#   },
#   "戻り値": ["月番号", "使い道から特徴×月の値への辞書"]
# }
def _symbol_values(table: dict, values, ranked, horizon, learn: np.ndarray):
    month = table["month"]
    direction = table["targets"]["direction"][horizon]
    moved = _scaled(direction, learn, centered=False)
    size = _scaled(table["targets"]["size"][horizon], learn, centered=True)
    months, own = monthly_product(ranked, moved, month)
    found = {"方向": own}
    found["値幅"] = monthly_product(ranked, size, month)[1]
    mapped = np.vstack([_shape(feature, moved, learn) for feature in values])
    found["形"] = monthly_product(mapped, moved, month)[1]
    edges = np.array([_gate_edges(feature, learn) for feature in values])
    sides = (values > edges[:, 1:], values <= edges[:, :1])
    for base, signal in table["bases"].items():
        placed = _ranked(np.asarray(signal, dtype=np.float64)[None, :], learn)
        high, low = (
            monthly_product(np.where(side, placed, np.nan), moved, month, min_rows=_MIN_ROWS // 3)[
                1
            ]
            for side in sides
        )
        found[f"場面:{base}"] = high - low
    return months, found


# {
#   "責務": {"screen": "全部の特徴を、使い道と先の長さごとに測り、候補の印を付ける"},
#   "処理": [
#     "方向は先の値動き、値幅は先の値動きの大きさとの積の月の平均",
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
        ranked = _ranked(values, learn[symbol])
        for horizon in horizons:
            measured[(symbol, horizon)] = _symbol_values(
                table, values, ranked, horizon, learn[symbol]
            )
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
