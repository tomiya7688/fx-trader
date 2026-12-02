# {
#   "責務": {"ev_model": "合図ごとの費用後の値幅(期待値)を、成績・値動き・外部要因の特徴量から前向きに予想し、建てるかを決める"},
#   "補足": [
#     "学習は、予想する月より前に決済した取引だけを使う。特徴量は合図の秒までの値だけ",
#     "モデルは減衰つきのリッジ回帰(閉じた式)。木のモデルは別の版として未実装"
#   ]
# }
import numpy as np


# {
#   "責務": {"trailing_performance": "銘柄ごとに、合図の秒より前に決済した取引の、直近の費用後の値幅の平均と件数を返す"},
#   "処理": [
#     "決済の秒(建てた秒+保有)で並べ、合図の秒以前に決済した取引だけを使う",
#     "直近 window 件の平均。無ければ0、件数も返す"
#   ],
#   "引数": {
#     "symbol": "銘柄の番号の列", "signal_s": "合図の秒", "close_s": "決済の秒", "net_bp": "費用後の値幅",
#     "window": "平均にする直近の件数"
#   },
#   "戻り値": ["平均の列", "件数の列(window以下)"]
# }
def trailing_performance(
    symbol: np.ndarray, signal_s: np.ndarray, close_s: np.ndarray, net_bp: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.zeros(signal_s.size)
    count = np.zeros(signal_s.size)
    for s in np.unique(symbol):
        ids = np.where(symbol == s)[0]
        order = ids[np.argsort(close_s[ids], kind="stable")]
        closes = close_s[order]
        csum = np.concatenate([[0.0], np.cumsum(net_bp[order])])
        k = np.searchsorted(closes, signal_s[ids], side="right")
        lo = np.maximum(k - window, 0)
        n = k - lo
        mean[ids] = np.where(n > 0, (csum[k] - csum[lo]) / np.maximum(n, 1), 0.0)
        count[ids] = n
    return mean, count


# {
#   "責務": {"fit_ridge": "重みをかけたリッジ回帰を閉じた式で当てはめる"},
#   "引数": {"x": "特徴量(行×列)", "y": "目的", "w": "行の重み", "alpha": "リッジの強さ"},
#   "戻り値": ["中心(列の平均)", "尺度(列の標準偏差)", "係数", "切片"]
# }
def fit_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float):
    wsum = w.sum()
    center = (x * w[:, None]).sum(0) / wsum
    scale = np.sqrt((((x - center) ** 2) * w[:, None]).sum(0) / wsum)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = (x - center) / scale
    ybar = (y * w).sum() / wsum
    a = (z * w[:, None]).T @ z + alpha * np.eye(x.shape[1])
    b = (z * w[:, None]).T @ (y - ybar)
    coef = np.linalg.solve(a, b)
    return center, scale, coef, ybar


# {
#   "責務": {"predict_ridge": "当てはめたリッジ回帰で予想する"},
#   "引数": {"model": "fit_ridgeの戻り値", "x": "特徴量"},
#   "戻り値": ["予想(行ごと)"]
# }
def predict_ridge(model, x: np.ndarray) -> np.ndarray:
    center, scale, coef, ybar = model
    return ((x - center) / scale) @ coef + ybar


# {
#   "責務": {"walk_forward": "月ごとに、その月より前に決済した取引だけで学習し、その月の取引を予想する"},
#   "処理": [
#     "月の開始より前に決済した取引を学習に使う(新しい取引ほど重く、半減期は halflife_days)",
#     "学習の取引が min_train 件に満たない月は予想を作らない(NaN)"
#   ],
#   "引数": {
#     "x": "特徴量", "y": "費用後の値幅", "signal_s": "合図の秒", "close_s": "決済の秒",
#     "month_edges": "月の境の秒の昇順の列", "alpha": "リッジの強さ", "halflife_days": "重みの半減期",
#     "min_train": "学習の最小件数"
#   },
#   "戻り値": ["予想(行ごと。作れない行はNaN)"]
# }
def walk_forward(
    x, y, signal_s, close_s, month_edges, alpha: float, halflife_days: float, min_train: int
) -> np.ndarray:
    pred = np.full(y.size, np.nan)
    for lo, hi in zip(month_edges[:-1], month_edges[1:], strict=True):
        test = (signal_s >= lo) & (signal_s < hi)
        train = close_s < lo
        if not test.any() or train.sum() < min_train:
            continue
        age_days = (lo - close_s[train]) / 86400.0
        w = 0.5 ** (age_days / halflife_days)
        pred[test] = predict_ridge(fit_ridge(x[train], y[train], w, alpha), x[test])
    return pred


# {
#   "責務": {"take_first": "予想が基準を超えた合図を、時刻順に、建玉の無い間だけ建てた取引の位置を返す"},
#   "処理": [
#     "合図の秒の昇順(同じ秒は予想の大きい順)に見る",
#     "予想が margin を超え、建玉が空いていれば建てる。空くのは決済の秒の後"
#   ],
#   "引数": {"pred": "予想", "signal_s": "合図の秒", "close_s": "決済の秒", "margin": "基準(bp)。行ごとの配列も可"},
#   "戻り値": ["建てた取引の位置の列"]
# }
def take_first(pred, signal_s, close_s, margin: float) -> np.ndarray:
    order = np.lexsort((-np.nan_to_num(pred, nan=-1e9), signal_s))
    free = -1
    taken = []
    margins = np.broadcast_to(np.asarray(margin, dtype=float), pred.shape)
    for i in order:
        if not np.isfinite(pred[i]) or pred[i] <= margins[i] or signal_s[i] < free:
            continue
        taken.append(i)
        free = close_s[i]
    return np.array(taken, dtype=np.int64)


# {
#   "責務": {"walk_forward_gbdt": "月ごとに、その月より前に決済した取引だけで勾配ブースティングを学習し、その月を予想する"},
#   "処理": [
#     "学習は新しい取引ほど重い(半減期 halflife_days)。木の本数・深さ・学習率は固定(結果を見て変えない)",
#     "quantile を渡すと、その分位の予想(下方の見積もり)を作る。None なら平均の予想"
#   ],
#   "引数": {
#     "x": "特徴量", "y": "費用後の値幅", "signal_s": "合図の秒", "close_s": "決済の秒",
#     "month_edges": "月の境の秒", "halflife_days": "重みの半減期", "min_train": "学習の最小件数",
#     "quantile": "分位(0〜1)かNone", "threads": "使うスレッド数"
#   },
#   "戻り値": ["予想(行ごと。作れない行はNaN)"],
#   "補足": ["表形式で約10万行の小さな学習なので、CPUで数秒です。GPUは使いません(GPU版のLightGBMは入れていない)"]
# }
def walk_forward_gbdt(
    x, y, signal_s, close_s, month_edges, halflife_days: float, min_train: int,
    quantile: float | None = None, threads: int = 2, min_child_samples: int = 200,
) -> np.ndarray:  # fmt: skip
    import lightgbm as lgb

    pred = np.full(y.size, np.nan)
    for lo, hi in zip(month_edges[:-1], month_edges[1:], strict=True):
        test = (signal_s >= lo) & (signal_s < hi)
        train = close_s < lo
        if not test.any() or train.sum() < min_train:
            continue
        age_days = (lo - close_s[train]) / 86400.0
        w = 0.5 ** (age_days / halflife_days)
        params = {
            "n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
            "min_child_samples": min_child_samples, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.8, "reg_lambda": 10.0, "random_state": 0,
            "n_jobs": threads, "verbose": -1,
        }  # fmt: skip
        if quantile is not None:
            params.update(objective="quantile", alpha=quantile)
        model = lgb.LGBMRegressor(**params)
        model.fit(x[train], y[train], sample_weight=w)
        pred[test] = model.predict(x[test])
    return pred


# {
#   "責務": {"walk_forward_model": "月ごとに、その月より前に決済した取引だけで、任意のsklearn形式のモデルを学習し、その月を予想する(非線形の手法の比較用)"},
#   "処理": [
#     "学習は新しい取引ほど重い(半減期 halflife_days)。目的の値は ±y_clip bp に丸めて、まれな大きな値に引きずられないようにする",
#     "symbol を渡すと、銘柄ごとに別のモデルを学習する(銘柄の癖を分ける)。渡さなければ全銘柄で1つ",
#     "モデルが sample_weight を受け付けなければ、重みなしで学習する"
#   ],
#   "引数": {
#     "make_model": "引数なしでモデルを作る関数", "x": "特徴量", "y": "費用後の値幅", "signal_s": "合図の秒",
#     "close_s": "決済の秒", "month_edges": "月の境の秒", "halflife_days": "重みの半減期", "min_train": "学習の最小件数",
#     "y_clip": "目的の値の丸め(bp)", "symbol": "銘柄の番号の配列かNone", "scale_x": "Trueなら学習の平均・標準偏差で特徴を標準化"
#   },
#   "戻り値": ["予想(行ごと。作れない行はNaN)"]
# }
def walk_forward_model(
    make_model, x, y, signal_s, close_s, month_edges, halflife_days: float, min_train: int,
    y_clip: float = 100.0, symbol=None, scale_x: bool = False,
) -> np.ndarray:  # fmt: skip
    pred = np.full(y.size, np.nan)
    yc = np.clip(y, -y_clip, y_clip)
    groups = [None] if symbol is None else list(np.unique(symbol))
    for lo, hi in zip(month_edges[:-1], month_edges[1:], strict=True):
        for g in groups:
            in_g = np.ones(y.size, dtype=bool) if g is None else symbol == g
            test = (signal_s >= lo) & (signal_s < hi) & in_g
            train = (close_s < lo) & in_g
            if not test.any() or train.sum() < min_train:
                continue
            xt, xe = x[train], x[test]
            if scale_x:
                mu, sd = xt.mean(0), xt.std(0) + 1e-9
                xt, xe = (xt - mu) / sd, (xe - mu) / sd
            w = 0.5 ** ((lo - close_s[train]) / 86400.0 / halflife_days)
            model = make_model()
            try:
                model.fit(xt, yc[train], sample_weight=w)
            except TypeError:
                model.fit(xt, yc[train])
            pred[test] = model.predict(xe)
    return pred


# {
#   "責務": {"calibrated_margin": "行ごとの建てる基準を、前の月までの予想と実現から決める(較正してから決める)"},
#   "処理": [
#     "その月の開始より前に決済した行のうち、予想が作れた行(前向きの予想)を使う",
#     "予想と実現の関係を、単調な回帰(等張回帰)で較正し、較正した期待値が floor_bp 以上になる最も低い予想を基準にする(その上に min_count 件以上)",
#     "そのような基準が無ければ、その月は建てない(基準を無限大にする)"
#   ],
#   "引数": {
#     "pred": "前向きの予想", "net": "費用後の値幅", "signal_s": "合図の秒", "close_s": "決済の秒",
#     "month_edges": "月の境の秒", "floor_bp": "期待する1取引の最低の値幅", "min_count": "基準の根拠にする最小件数"
#   },
#   "戻り値": ["行ごとの基準(bp)。建てない月は+inf"]
# }
def calibrated_margin(
    pred, net, signal_s, close_s, month_edges, floor_bp: float = 1.0, min_count: int = 100
) -> np.ndarray:
    margin = np.full(pred.size, np.inf)
    for lo, hi in zip(month_edges[:-1], month_edges[1:], strict=True):
        test = (signal_s >= lo) & (signal_s < hi)
        past = (close_s < lo) & np.isfinite(pred)
        if not test.any() or past.sum() < min_count:
            continue
        from sklearn.isotonic import IsotonicRegression

        p, y = pred[past], net[past]
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(p, y)
        order = np.sort(p)
        calibrated = iso.predict(order)
        # 較正した期待値が floor_bp 以上になる、最も低い予想。その上に min_count 件以上あること
        ok = np.where(calibrated >= floor_bp)[0]
        ok = ok[(order.size - ok) >= min_count]
        if ok.size:
            margin[test] = order[ok.min()]
    return margin


# {
#   "責務": {"walk_forward_curve": "月ごとに、合図の強さと費用後の値幅の単調な曲線(等張回帰)を、銘柄×条件ごとに学習して予想する"},
#   "処理": [
#     "その月より前に決済した取引だけを使い、新しい取引ほど重く数える",
#     "銘柄×条件(見る長さ・保有)の曲線を、同じ条件の全銘柄の曲線へ、件数に応じて寄せる(重み n/(n+shrink_k))",
#     "強さは大きいほど値幅が大きいと仮定する(単調増加)"
#   ],
#   "引数": {
#     "symbol": "銘柄の番号", "cell": "条件の番号(見る長さ×保有)", "strength": "合図の強さ",
#     "y": "費用後の値幅", "signal_s": "合図の秒", "close_s": "決済の秒", "month_edges": "月の境の秒",
#     "halflife_days": "重みの半減期", "shrink_k": "寄せる強さ", "min_train": "学習の最小件数"
#   },
#   "戻り値": ["予想(行ごと。作れない行はNaN)"]
# }
def walk_forward_curve(
    symbol, cell, strength, y, signal_s, close_s, month_edges, halflife_days: float,
    shrink_k: float, min_train: int,
) -> np.ndarray:  # fmt: skip
    from sklearn.isotonic import IsotonicRegression

    pred = np.full(y.size, np.nan)
    for lo, hi in zip(month_edges[:-1], month_edges[1:], strict=True):
        test = (signal_s >= lo) & (signal_s < hi)
        train = close_s < lo
        if not test.any() or train.sum() < min_train:
            continue
        w_all = 0.5 ** ((lo - close_s) / 86400.0 / halflife_days)
        for c in np.unique(cell[test]):
            pooled_rows = train & (cell == c)
            if pooled_rows.sum() < 50:
                continue
            pooled = IsotonicRegression(out_of_bounds="clip").fit(
                strength[pooled_rows], y[pooled_rows], sample_weight=w_all[pooled_rows]
            )
            for s in np.unique(symbol[test & (cell == c)]):
                rows = test & (cell == c) & (symbol == s)
                base = pooled.predict(strength[rows])
                own = train & (cell == c) & (symbol == s)
                n = int(own.sum())
                if n >= 20:
                    curve = IsotonicRegression(out_of_bounds="clip").fit(
                        strength[own], y[own], sample_weight=w_all[own]
                    )
                    w = n / (n + shrink_k)
                    pred[rows] = w * curve.predict(strength[rows]) + (1 - w) * base
                else:
                    pred[rows] = base
    return pred


# {
#   "責務": {"walk_forward_cellmean": "月ごとに、銘柄×規則(見る長さ・閾値・保有)ごとの、過去の費用後の値幅の減衰つき平均(0へ縮めた値)で予想する"},
#   "処理": [
#     "その月より前に決済した取引だけを使い、新しい取引ほど重く数える",
#     "平均 × n/(n+shrink_k)。n は重みの合計(有効な件数)。件数が min_n 未満の規則は予想しない(NaN)"
#   ],
#   "引数": {
#     "cell": "規則の番号(銘柄を含む)", "y": "費用後の値幅", "signal_s": "合図の秒", "close_s": "決済の秒",
#     "month_edges": "月の境の秒", "halflife_days": "重みの半減期", "shrink_k": "0へ縮める強さ", "min_n": "予想に要る最小の有効件数"
#   },
#   "戻り値": ["予想(行ごと。作れない行はNaN)"],
#   "補足": ["成績だけで規則を選ぶ版。これまでの統合(流れの過去の平均)を、規則の単位へ細かくしたもの"]
# }
def walk_forward_cellmean(
    cell, y, signal_s, close_s, month_edges, halflife_days: float, shrink_k: float, min_n: float
) -> np.ndarray:  # fmt: skip
    pred = np.full(y.size, np.nan)
    size = int(cell.max()) + 1
    for lo, hi in zip(month_edges[:-1], month_edges[1:], strict=True):
        test = (signal_s >= lo) & (signal_s < hi)
        train = close_s < lo
        if not test.any() or not train.any():
            continue
        w = 0.5 ** ((lo - close_s[train]) / 86400.0 / halflife_days)
        n = np.bincount(cell[train], weights=w, minlength=size)
        s = np.bincount(cell[train], weights=w * y[train], minlength=size)
        mean = np.where(n > 0, s / np.where(n > 0, n, 1.0), 0.0)
        value = np.where(n >= min_n, mean * n / (n + shrink_k), np.nan)
        pred[test] = value[cell[test]]
    return pred
