# {
#   "責務": {
#     "timeweight": "時間減衰の標本重み(半減期つき)と、その選択・評価・較正・共形化の部品。全期間を同じ重みで扱わない"
#   },
#   "補足": [
#     "相場は変わるので、古い標本と新しい標本を同じ重みで学習・評価・選択しない(docs/requirements.md、利用者の指摘)",
#     "重みは 0.5 ** (経過日数 / 半減期)。経過日数は『基準の時刻(学習の最後の時刻)』からの差で、基準より後の標本は使わない",
#     "半減期を None にすると、全標本が同じ重み(従来どおり)になる。比較の基準として残す",
#     "半減期は固定で決め打たない。select_halflife が、学習の期間の内側の歩進(最後の数四半期を順に検証にする)で候補を比べる",
#     "内側の検証は、学習の基準の時刻より前だけを使うので、選択そのものも未来を使わない",
#     "既存のモジュールへは、この部品を呼ぶ追加だけを入れる(他の担当と同じファイルを触る差分を小さくするため)",
#     "設計は docs/features/method-improvements.md の「時間減衰の重み」"
#   ]
# }
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

DAY_MS = 86_400_000
# 取引日は日本時間7:00区切り(UTCの22:00)。analysis.core.day_index と同じ式
_DAY_SHIFT_MS = 2 * 3_600_000

# 半減期の候補(日)。None は減衰なし(全期間を同じ重み)
HALFLIFE_CANDIDATES: tuple[float | None, ...] = (90.0, 180.0, 365.0, 730.0, None)
# 直近の窓(日)
RECENT_WINDOWS: tuple[int, ...] = (90, 180, 365)
# 半減期の選択で、これだけ差がなければ、より長い半減期(なしが最長)を選ぶ(AUCの差)
SELECT_MARGIN = 0.001

# 診断の手法が使う既定の半減期(日)。None は減衰なし。診断のコマンドが設定する
_DEFAULT_HALFLIFE: list[float | str | None] = [None]


# {
#   "責務": {"set_default_halflife": "診断の手法が学習で使う半減期(日)を設定する。Noneは減衰なし"},
#   "引数": {"halflife_days": "半減期(日)、None(減衰なし)、auto(内側の歩進で選ぶ)"},
#   "戻り値": [],
#   "副作用": {"_DEFAULT_HALFLIFE": "モジュールの既定を置き換える"},
#   "エラー": {"ValueError": "0以下"}
# }
def set_default_halflife(halflife_days: float | str | None) -> None:
    if halflife_days == "auto":
        _DEFAULT_HALFLIFE[0] = "auto"
        return
    if halflife_days is not None and (isinstance(halflife_days, str) or halflife_days <= 0):
        raise ValueError("半減期は正の日数、None、autoのどれかにしてください")
    _DEFAULT_HALFLIFE[0] = halflife_days


# {
#   "責務": {"default_halflife": "診断の手法が使う既定の半減期(日)を返す"},
#   "引数": {},
#   "戻り値": {"halflife_days": "半減期(日)かNone"}
# }
def default_halflife() -> float | str | None:
    return _DEFAULT_HALFLIFE[0]


# {
#   "責務": {"decay_weights": "基準の時刻からの経過日数に応じた、新しいほど大きい標本重みを返す"},
#   "処理": ["経過日数 = (基準 - 時刻) / 1日。基準より後は0日として扱う", "重み = 0.5 ** (経過日数 / 半減期)", "平均が1になるよう正規化する"],
#   "引数": {"ts_ms": "標本の時刻(ミリ秒)", "ref_ms": "基準の時刻(学習の最後。これより後の標本は学習に使わない)", "halflife_days": "半減期(日)。Noneは全部1"},
#   "戻り値": {"w": "標本ごとの重み(平均1、float64)"},
#   "エラー": {"ValueError": "半減期が0以下"}
# }
def decay_weights(ts_ms, ref_ms: float, halflife_days: float | None) -> np.ndarray:
    ts = np.asarray(ts_ms, dtype=np.float64)
    if halflife_days is None or len(ts) == 0:
        return np.ones(len(ts))
    if halflife_days <= 0:
        raise ValueError("半減期は正の日数にしてください")
    age_days = np.maximum(float(ref_ms) - ts, 0.0) / DAY_MS
    w = 0.5 ** (age_days / halflife_days)
    return w / w.mean()


# {
#   "責務": {"split_weights": "学習の行と較正の行の、時間減衰の重みの組を返す。基準は較正の行の最後の時刻(最も新しい)"},
#   "処理": ["半減期が既定でなし(None)なら (None, None)。従来と同じ", "autoは学習側で選べないので、固定の365日として扱う"],
#   "引数": {"train_ts_ms": "学習の行の時刻", "calibrate_ts_ms": "較正の行の時刻", "halflife_days": "半減期。省略は既定(default_halflife)"},
#   "戻り値": {"weights": "(学習の重み, 較正の重み)。減衰なしは(None, None)"}
# }
def split_weights(train_ts_ms, calibrate_ts_ms, halflife_days="default"):
    if isinstance(halflife_days, str) and halflife_days == "default":
        halflife_days = default_halflife()
    if halflife_days == "auto":
        halflife_days = 365.0
    if halflife_days is None or len(calibrate_ts_ms) == 0:
        return None, None
    ref = float(np.max(calibrate_ts_ms))
    return decay_weights(train_ts_ms, ref, halflife_days), decay_weights(
        calibrate_ts_ms, ref, halflife_days
    )


# {
#   "責務": {"effective_n": "重みつきの有効な標本数(Kishの式)を返す"},
#   "引数": {"w": "重み"},
#   "戻り値": {"n_eff": "有効な標本数。重みがなければ0"}
# }
def effective_n(w) -> float:
    w = np.asarray(w, dtype=np.float64)
    s2 = float((w**2).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


# {
#   "責務": {"weighted_quantile": "重みつきの分位点(線形補間)を返す"},
#   "引数": {"x": "値", "w": "重み(0以上)", "q": "分位(0から1)"},
#   "戻り値": {"value": "分位点。値がなければnan"}
# }
def weighted_quantile(x, w, q: float) -> float:
    x, w = np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return float("nan")
    order = np.argsort(x[ok])
    xs, ws = x[ok][order], w[ok][order]
    cum = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return float(np.interp(q, cum, xs))


# {
#   "責務": {"sample_weight_kwargs": "scikit-learnのfitに渡す sample_weight の引数を作る(Pipelineなら最後の段へ)"},
#   "引数": {"estimator": "学習前の分類器・回帰・Pipeline", "w": "重みかNone"},
#   "戻り値": {"kwargs": "fitに渡す辞書。重みがなければ空"}
# }
def sample_weight_kwargs(estimator, w) -> dict:
    if w is None:
        return {}
    inner = getattr(estimator, "regressor", None)
    if inner is not None:
        # TransformedTargetRegressor は fit の引数を内側の回帰へそのまま渡す
        return sample_weight_kwargs(inner, w)
    steps = getattr(estimator, "steps", None)
    if steps:
        return {f"{steps[-1][0]}__sample_weight": np.asarray(w, dtype=np.float64)}
    return {"sample_weight": np.asarray(w, dtype=np.float64)}


# {
#   "責務": {"weighted_conformal_margin": "重みつきで、範囲の被覆を名目にそろえる広げ幅を求める(新しい標本ほど大きな重み)"},
#   "処理": ["スコア = max(下側-実際, 実際-上側)", "重みつきの分位(名目×(1+1/有効数)の水準)を広げ幅とする"],
#   "引数": {"low": "下側", "high": "上側", "change": "実際の変化", "target": "名目の被覆", "w": "重み"},
#   "戻り値": {"margin": "広げ幅。標本がなければNone"}
# }
def weighted_conformal_margin(low, high, change, target: float, w) -> float | None:
    low, high, change = (np.asarray(v, dtype=np.float64) for v in (low, high, change))
    w = np.asarray(w, dtype=np.float64)
    ok = np.isfinite(low) & np.isfinite(high) & np.isfinite(change) & (w > 0)
    if not ok.any():
        return None
    score = np.maximum(low[ok] - change[ok], change[ok] - high[ok])
    level = min(1.0, target * (1.0 + 1.0 / max(effective_n(w[ok]), 1.0)))
    return weighted_quantile(score, w[ok], level)


# {
#   "責務": {"fit_calibrator_weighted": "重みつきの較正(Platt か isotonic)を当てはめ、predict/calibration.py の Calibrator として返す"},
#   "処理": [
#     "新しい標本ほど大きい重みで当てはめる。重みを渡さなければ従来の Calibrator.fit と同じ",
#     "plattの傾きが0以下なら、従来と同じく上げ率(重みつき)の定数にする"
#   ],
#   "引数": {"kind": "platt か isotonic", "p": "較正前の確率", "up": "実際に上がったか(1/0)", "w": "重みかNone"},
#   "戻り値": {"calibrator": "Calibrator(applyで較正後の確率を返す)"},
#   "エラー": {"ValueError": "上と下の両方がない、kindが違う"},
#   "補足": ["calibration.py は別の担当が編集中のため、そこへは手を入れず、Calibrator を直接組み立てる"]
# }
def fit_calibrator_weighted(kind: str, p, up, w=None):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    from fx_trader.predict.calibration import Calibrator, logit

    up = np.asarray(up).astype(int)
    if up.min() == up.max():
        raise ValueError("上と下の両方が要ります")
    p = np.asarray(p, dtype=np.float64)
    if kind == "platt":
        model = LogisticRegression(C=1e6, max_iter=200).fit(logit(p)[:, None], up, sample_weight=w)
        constant = None if model.coef_[0, 0] > 0 else float(np.average(up, weights=w))
        return Calibrator(kind, model, constant)
    if kind == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
        return Calibrator(kind, iso.fit(p, up, sample_weight=w))
    raise ValueError(f"知らない較正です: {kind}")


# {
#   "責務": {"recent_mask": "基準の時刻から遡って days 日以内の標本の真偽を返す(較正を直近の標本で当てはめる用)"},
#   "引数": {"ts_ms": "標本の時刻", "ref_ms": "基準の時刻", "days": "日数"},
#   "戻り値": {"mask": "基準以前で、窓の中ならTrue"}
# }
def recent_mask(ts_ms, ref_ms: float, days: float) -> np.ndarray:
    ts = np.asarray(ts_ms, dtype=np.float64)
    return (ts <= ref_ms) & (ts > ref_ms - days * DAY_MS)


# {
#   "責務": {"select_halflife": "半減期の候補を、学習の内側の歩進(最後の数四半期を順に検証にする)のAUCで比べて選ぶ"},
#   "処理": [
#     "内側の分割 k=folds..1: 検証の窓は基準から遡る fold_days 日ごと。学習は検証の開始より gap_ms 前まで",
#     "学習の重みは、各分割の学習の最後の時刻を基準にして減衰させる",
#     "分割ごとのAUCの平均が最大(差が SELECT_MARGIN 以内なら、より長い半減期)を選ぶ",
#     "基準より後の標本は一切使わない(渡された配列の基準以後を書き換えても結果は変わらない)"
#   ],
#   "引数": {
#     "ts_ms": "標本の時刻(昇順でなくてもよい)", "up": "上がったか(1/0)",
#     "fit_score": "fit_score(学習の添字, 重み, 検証の添字) が検証のスコアを返す関数",
#     "ref_ms": "基準の時刻(学習に使える最後。ラベルが確定している時刻)", "gap_ms": "学習と検証の隙間(ラベルの先の幅の2倍など)",
#     "candidates": "半減期の候補(日。Noneは減衰なし)", "folds": "内側の分割数", "fold_days": "検証の窓の日数",
#     "min_train": "学習の最小標本数", "min_val": "検証の最小標本数"
#   },
#   "戻り値": {"best": "選んだ半減期(日かNone)", "table": "候補→分割のAUCの平均(測れなければnan)"},
#   "補足": ["測れる分割がなければ None(減衰なし)を返す"]
# }
def select_halflife(
    ts_ms,
    up,
    fit_score: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ref_ms: float,
    gap_ms: float = 0.0,
    candidates: Sequence[float | None] = HALFLIFE_CANDIDATES,
    folds: int = 3,
    fold_days: float = 91.0,
    min_train: int = 2000,
    min_val: int = 200,
) -> tuple[float | None, dict]:
    ts = np.asarray(ts_ms, dtype=np.float64)
    up = np.asarray(up).astype(int)
    fold_ms = fold_days * DAY_MS
    scores: dict[float | None, list[float]] = {c: [] for c in candidates}
    for k in range(folds, 0, -1):
        v_end = ref_ms - (k - 1) * fold_ms
        v_start = v_end - fold_ms
        val = np.where((ts >= v_start) & (ts < v_end - gap_ms))[0]
        train = np.where(ts < v_start - gap_ms)[0]
        if len(train) < min_train or len(val) < min_val or len(set(up[val].tolist())) < 2:
            continue
        for c in candidates:
            w = decay_weights(ts[train], v_start - gap_ms, c)
            s = np.asarray(fit_score(train, w, val), dtype=np.float64)
            if np.isfinite(s).all() and len(np.unique(s)) > 1:
                scores[c].append(float(roc_auc_score(up[val], s)))
    table = {c: (float(np.mean(v)) if v else float("nan")) for c, v in scores.items()}
    usable = {c: a for c, a in table.items() if np.isfinite(a)}
    if not usable:
        return None, table
    top = max(usable.values())
    near = [c for c, a in usable.items() if a >= top - SELECT_MARGIN]
    # 差が小さい時は、より長い半減期(Noneが最長)を選ぶ
    best = None if None in near else max(c for c in near if c is not None)
    return best, table


# {
#   "責務": {"_daily": "取引ごとの損益を、取引日(日本時間7:00区切り)ごとの合計にする"},
#   "引数": {"ts_ms": "取引の時刻", "pnl": "損益"},
#   "戻り値": {"days": "取引日の番号(昇順)", "sums": "日の合計"}
# }
def _daily(ts_ms, pnl) -> tuple[np.ndarray, np.ndarray]:
    day = (np.asarray(ts_ms, dtype=np.int64) + _DAY_SHIFT_MS) // DAY_MS
    keys, inv = np.unique(day, return_inverse=True)
    return keys, np.bincount(inv, weights=np.asarray(pnl, dtype=np.float64), minlength=len(keys))


# {
#   "責務": {"_window_row": "日の損益の列から、日数・日勝率・日平均・日シャープの行を作る"},
#   "引数": {"d": "日の損益(取引のある日だけ)", "w": "重みかNone"},
#   "戻り値": {"row": "辞書(days, win_rate, mean, sharpe, n_eff)"}
# }
def _window_row(d: np.ndarray, w: np.ndarray | None = None) -> dict:
    if len(d) == 0:
        return {
            "days": 0,
            "win_rate": float("nan"),
            "mean": float("nan"),
            "sharpe": float("nan"),
            "n_eff": 0.0,
        }
    w = np.ones(len(d)) if w is None else np.asarray(w, dtype=np.float64)
    sw = w.sum()
    mean = float((w * d).sum() / sw)
    sd = float(np.sqrt((w * (d - mean) ** 2).sum() / sw))
    return {
        "days": int(len(d)), "win_rate": float((w * (d > 0)).sum() / sw), "mean": mean,
        "sharpe": mean / sd if sd > 1e-12 else float("nan"), "n_eff": effective_n(w),
    }  # fmt: skip


# {
#   "責務": {"change_point": "日の列で、前後の平均(または日勝率)が最も大きく変わる点を、2標本のt値の最大で探す"},
#   "処理": ["両側に min_seg 日以上ある分割だけを試す", "最大の|t|の点と、その前後の値を返す", "多数の分割から最大を取るので、|t|が3以上を『変化あり』の目安にする(厳密な検定ではない)"],
#   "引数": {"x": "日の値(日勝率なら勝ちの1/0、損益なら日の合計)", "min_seg": "片側の最小日数", "threshold": "変化ありとみなす|t|"},
#   "戻り値": {"result": "index(分割の位置。nanなら探せない)、t、before、after、changed"}
# }
def change_point(x, min_seg: int = 30, threshold: float = 3.0) -> dict:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    nan = {
        "index": None,
        "t": float("nan"),
        "before": float("nan"),
        "after": float("nan"),
        "changed": False,
    }
    if n < 2 * min_seg:
        return nan
    c1, c2 = np.cumsum(x), np.cumsum(x**2)
    best = None
    for k in range(min_seg, n - min_seg + 1):
        n1, n2 = k, n - k
        m1, m2 = c1[k - 1] / n1, (c1[-1] - c1[k - 1]) / n2
        v1 = max(c2[k - 1] / n1 - m1**2, 0.0)
        v2 = max((c2[-1] - c2[k - 1]) / n2 - m2**2, 0.0)
        se = np.sqrt(v1 / n1 + v2 / n2)
        if se <= 1e-12:
            continue
        t = (m2 - m1) / se
        if best is None or abs(t) > abs(best[0]):
            best = (t, k, m1, m2)
    if best is None:
        return nan
    t, k, m1, m2 = best
    return {
        "index": int(k),
        "t": float(t),
        "before": float(m1),
        "after": float(m2),
        "changed": bool(abs(t) >= threshold),
    }


# {
#   "責務": {"recency_report": "取引の損益から、全期間・直近の窓(90/180/365日)・減衰つきの、日勝率・日平均・日シャープと、古い成績が今も続くかの判定を返す"},
#   "処理": [
#     "取引日(日本時間7:00区切り)ごとに合計し、取引のある日だけを数える",
#     "最後の取引日から遡る窓ごとの指標、半減期つきの重み(最後の日が最大)の指標を出す",
#     "最近の窓と全期間の日勝率の差(差が負なら悪化)と、日勝率・日損益の変化点を出す"
#   ],
#   "引数": {"ts_ms": "取引の時刻", "pnl": "取引ごとの費用後損益", "windows": "直近の窓(日)", "halflife_days": "減衰つきの指標の半減期(日)"},
#   "戻り値": {"result": "full、windows(窓→行)、decayed、win_gap(窓→最近-全期間の日勝率)、win_change、pnl_change、still_holds"},
#   "補足": ["still_holds: 直近365日の日平均が正で、日勝率が全期間より5ポイントを超えて下がっていない"]
# }
def recency_report(
    ts_ms, pnl, windows: Sequence[int] = RECENT_WINDOWS, halflife_days: float = 180.0
) -> dict:
    days, d = _daily(ts_ms, pnl)
    if len(d) == 0:
        return {"full": _window_row(d), "windows": {}, "decayed": _window_row(d), "win_gap": {},
                "win_change": change_point(d > 0), "pnl_change": change_point(d), "still_holds": False}  # fmt: skip
    last = days.max()
    full = _window_row(d)
    rows = {int(w): _window_row(d[days > last - w]) for w in windows}
    age = (last - days).astype(np.float64)
    decayed = _window_row(d, 0.5 ** (age / halflife_days))
    gap = {
        w: (r["win_rate"] - full["win_rate"]) if r["days"] else float("nan")
        for w, r in rows.items()
    }
    long = rows.get(365) or rows[max(rows)]
    holds = bool(long["days"] and long["mean"] > 0 and long["win_rate"] >= full["win_rate"] - 0.05)
    return {
        "full": full, "windows": rows, "decayed": decayed, "halflife_days": halflife_days,
        "win_gap": gap, "win_change": change_point((d > 0).astype(float)),
        "pnl_change": change_point(d), "still_holds": holds,
    }  # fmt: skip
