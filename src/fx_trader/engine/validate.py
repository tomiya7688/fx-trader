# {
#   "責務": {"validate": "エンジンが見つけた関連を、予測の特徴(日の向き・実現変動の予測)と統合器の場面(日の損益の見送り)に渡し、before→afterを未来を使わない逐次(四半期ごとの再選択・再学習)で測る"},
#   "補足": [
#     "特徴の選択は、再選択の日より前の行だけで、時間減衰つき(半減期365日)のスピアマン順位相関の上位から行います。エンジンが毎日走って上位を渡す動きの逐次版です",
#     "指標は1つにしません。正解率・自信別の正解率・較正(Brier・ECE)・費用後の損益・日勝率・日シャープ・最悪の日・前半/後半・直近250日を並べます",
#     "費用は片道ではなく往復の合計(bp)で、取引の都度引きます。FXは1bp、暗号資産は10bp(GMOの現物・レバレッジの実測の中間。費用感度は docs の表を参照)"
#   ]
# }
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

HALF_LIFE = 365.0
REFIT_DAYS = 63
WARMUP_DAYS = 750
TOP_K = 15
RECENT = 250


# {
#   "責務": {"decay_weights": "最後の日からの時間減衰の重み(半減期HALF_LIFE日)"},
#   "引数": {"days": "日の配列", "last": "基準の日"}, "戻り値": {"w": "重み"}
# }
def decay_weights(days: np.ndarray, last: int) -> np.ndarray:
    return np.exp(-np.log(2) * (last - days) / HALF_LIFE)


# {
#   "責務": {"select_top": "学習期間の行だけで、時間減衰つきスピアマン相関の絶対値が大きい特徴を選ぶ。有効な行が6割に満たない特徴・指定の接頭辞の特徴は除く"},
#   "引数": {"X": "学習行の特徴(n×p)", "y": "学習行の目的", "w": "重み", "k": "個数", "exclude": "除く特徴の番号の集合"}, "戻り値": {"idx": "選んだ特徴番号(強い順)", "r": "その相関"}
# }
def select_top(X: np.ndarray, y: np.ndarray, w: np.ndarray, k: int, exclude=frozenset()):
    U = pd.DataFrame(X).rank(pct=True).to_numpy()
    ok = np.isfinite(U)
    U0 = np.where(ok, U, 0.0)
    ry = pd.Series(y).rank(pct=True).to_numpy()
    sw = w @ ok
    mx = (w @ U0) / sw
    my = ((w * ry) @ ok) / sw
    cov = ((w * ry) @ U0) / sw - mx * my
    vx = (w @ U0**2) / sw - mx**2
    vy = ((w * ry**2) @ ok) / sw - my**2
    with np.errstate(divide="ignore", invalid="ignore"):
        r = cov / np.sqrt(vx * vy)
    r[ok.mean(0) < 0.6] = np.nan
    for e in exclude:
        r[e] = np.nan
    order = np.argsort(-np.nan_to_num(np.abs(r)))[:k]
    return order, r[order]


# {
#   "責務": {"walk_forward_prob": "四半期ごとに(必要なら特徴選択して)GBM分類器を学習し、次の四半期の各日の上昇確率を出す(その日までの情報だけ)"},
#   "処理": ["学習: 再選択の日より前で、目的が有効な行。サンプル重みは時間減衰", "基本特徴(base_idx)は常に使い、extra=Trueならエンジンの上位K特徴を足す"],
#   "引数": {"cal": "日", "X": "特徴行列", "y": "±1の目的(NaNあり)", "base_idx": "基本特徴の番号", "extra": "上位Kを足すか", "k": "足す数", "seed": "乱数の種"},
#   "戻り値": {"days": "予測した日", "prob": "上昇確率", "chosen": "再選択ごとの選ばれた特徴番号の一覧"}
# }
def walk_forward_prob(cal, X, y, base_idx, extra: bool, k: int = TOP_K, seed: int = 0):
    ok = np.isfinite(y)
    first = np.flatnonzero(ok)[0]
    start = first + WARMUP_DAYS
    days, probs, chosen = [], [], []
    t = start
    n = len(cal)
    while t < n:
        hi = min(t + REFIT_DAYS, n)
        tr = np.flatnonzero(ok[:t])
        w = decay_weights(cal[tr], int(cal[t - 1]))
        cols = list(base_idx)
        if extra:
            sel, _ = select_top(X[tr].astype(float), y[tr], w, k, exclude=set(base_idx))
            cols += [int(c) for c in sel]
            chosen.append(cols[len(base_idx) :])
        Xt = X[tr][:, cols]
        m = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=50,
            l2_regularization=2.0,
            random_state=seed,
        )
        m.fit(Xt, (y[tr] > 0).astype(int), sample_weight=w)
        rows = np.arange(t, hi)
        p = m.predict_proba(X[rows][:, cols])[:, 1]
        days += list(cal[rows])
        probs += list(p)
        t = hi
    return np.array(days), np.array(probs), chosen


# {
#   "責務": {"_ece": "較正の誤差(10分位の予測確率と実際の上昇率の差の件数加重平均)"}, "引数": {"p": "確率", "up": "0/1"}, "戻り値": {"ece": "値"}
# }
def _ece(p, up, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(
        sum(
            (idx == b).sum() * abs(p[idx == b].mean() - up[idx == b].mean())
            for b in range(bins)
            if (idx == b).any()
        )
        / len(p)
    )


# {
#   "責務": {"direction_metrics": "向きの予測の多面的な指標。正解率・自信別(上位50/20/10/5%)の正解率・Brier・ECE・費用後の日損益の平均/日勝率/日シャープ・最悪の日・前半/後半・直近250日"},
#   "引数": {"prob": "上昇確率", "ret": "実際の対数収益(同じ行)", "cost_bp": "往復費用(bp)", "ann": "年間の日数(シャープ用)"},
#   "戻り値": {"m": "辞書"}
# }
def direction_metrics(
    prob: np.ndarray, ret: np.ndarray, cost_bp: float, ann: float = 365.0
) -> dict:
    up = (ret > 0).astype(float)
    pos = np.where(prob > 0.5, 1.0, -1.0)
    pnl = pos * ret * 1e4 - cost_bp
    conf = np.abs(prob - 0.5)
    order = np.argsort(-conf)
    hit = (pos == np.where(ret > 0, 1.0, -1.0)).astype(float)

    def block(sl):
        pl = pnl[sl]
        return {
            "acc": float(hit[sl].mean()),
            "pnl_bp": float(pl.mean()),
            "win_day": float((pl > 0).mean()),
            "n": int(len(pl)),
        }

    h = len(prob) // 2
    out = {
        "acc": float(hit.mean()),
        "brier": float(((prob - up) ** 2).mean()),
        "ece": _ece(prob, up),
        "pnl_bp": float(pnl.mean()),
        "win_day": float((pnl > 0).mean()),
        "sharpe": float(pnl.mean() / (pnl.std() + 1e-12) * np.sqrt(ann)),
        "worst_day_bp": float(pnl.min()),
        "n": int(len(prob)),
        "first_half": block(slice(0, h)),
        "second_half": block(slice(h, None)),
        "recent": block(slice(-RECENT, None)),
    }
    for q in (0.5, 0.2, 0.1, 0.05):
        sel = order[: max(int(len(prob) * q), 1)]
        out[f"acc_top{int(q * 100)}"] = float(hit[sel].mean())
        out[f"pnl_top{int(q * 100)}"] = float(pnl[sel].mean())
    return out


# {
#   "責務": {"validate_direction": "検証1・予測の特徴: 翌日の向き(符号)を、(before)その系列自身の特徴だけ と (after)自身の特徴+エンジンが逐次に選んだ上位K特徴 で予測し、同じ日で比べる"},
#   "引数": {"cal": "日", "X": "特徴行列", "fnames": "特徴名", "Y": "目的変数行列", "tnames": "目的変数名", "asset": "例 crypto:BTC", "cost_bp": "往復費用", "seed": "乱数"},
#   "戻り値": {"res": "{before: 指標, after: 指標, chosen_last: 最後に選ばれた特徴名, asset}"}
# }
def validate_direction(cal, X, fnames, Y, tnames, asset: str, cost_bp: float, seed: int = 0):
    y = Y[:, tnames.index(f"T:{asset}:sign")].astype(float)
    ret = Y[:, tnames.index(f"T:{asset}:ret")].astype(float)
    base = [i for i, n in enumerate(fnames) if n.startswith(f"{asset}|")]
    d0, p0, _ = walk_forward_prob(cal, X, y, base, False, seed=seed)
    d1, p1, ch = walk_forward_prob(cal, X, y, base, True, seed=seed)
    common, i0, i1 = np.intersect1d(d0, d1, return_indices=True)
    pos = np.searchsorted(cal, common)
    ok = np.isfinite(ret[pos])
    ann = 365.0 if asset.startswith("crypto") else 252.0
    r = ret[pos][ok]
    return {
        "asset": asset,
        "before": direction_metrics(p0[i0][ok], r, cost_bp, ann),
        "after": direction_metrics(p1[i1][ok], r, cost_bp, ann),
        "chosen_last": [fnames[c] for c in ch[-1]] if ch else [],
        "days": (int(common[ok][0]), int(common[ok][-1])),
    }


# {
#   "責務": {"validate_rv": "検証3・場面(実現変動): 翌日の対数実現変動を、(before)HAR(自身の実現変動の日・週・月)と (after)HAR+エンジンの上位K特徴 で予測し、MSE・QLIKE・3段階の場面の正解率・直近250日を比べる"},
#   "処理": ["3段階の場面は、その日より前の実現変動の分位(1/3, 2/3)で決める(過去だけ)", "予測も実際も同じ分位の境で3段階にし、正解率と、荒い場面と判定した日の実際の荒さの平均を見る"],
#   "引数": {"cal": "日", "X": "特徴行列", "fnames": "特徴名", "Y": "目的変数行列", "tnames": "目的変数名", "asset": "例 fx:USD_JPY", "seed": "乱数"},
#   "戻り値": {"res": "{before, after, asset}"}
# }
def validate_rv(cal, X, fnames, Y, tnames, asset: str, seed: int = 0):
    y = Y[:, tnames.index(f"T:{asset}:lrv")].astype(float)
    base = [
        i
        for i, n in enumerate(fnames)
        if n.startswith(f"{asset}|")
        and n.split("|")[1] in ("lrv1", "lrv5", "lrv_gap", "vol20", "vol60", "hl1", "hl5")
    ]
    ok = np.isfinite(y)
    start = np.flatnonzero(ok)[0] + WARMUP_DAYS
    out = {}
    for label, extra in (("before", False), ("after", True)):
        days, pred, t = [], [], start
        while t < len(cal):
            hi = min(t + REFIT_DAYS, len(cal))
            tr = np.flatnonzero(ok[:t])
            w = decay_weights(cal[tr], int(cal[t - 1]))
            cols = list(base)
            if extra:
                sel, _ = select_top(X[tr].astype(float), y[tr], w, TOP_K, exclude=set(base))
                cols += [int(c) for c in sel]
            m = HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=50,
                l2_regularization=2.0,
                random_state=seed,
            )
            m.fit(X[tr][:, cols], y[tr], sample_weight=w)
            rows = np.arange(t, hi)
            days += list(rows)
            pred += list(m.predict(X[rows][:, cols]))
            t = hi
        days, pred = np.array(days), np.array(pred)
        out[label] = (days, pred)
    days = out["before"][0]
    m = ok[days]
    act = y[days][m]
    res = {"asset": asset, "days": (int(cal[days[m]][0]), int(cal[days[m]][-1]))}
    for label in ("before", "after"):
        pr = out[label][1][m]
        mse = float(((act - pr) ** 2).mean())
        qlike = float((np.exp(2 * act - 2 * pr) - (2 * act - 2 * pr) - 1).mean())
        # 場面(過去だけの分位)
        lab_act, lab_pred = np.zeros(len(act), int), np.zeros(len(act), int)
        for i, d in enumerate(days[m]):
            past = y[:d][np.isfinite(y[:d])][-500:]
            lo, hi_ = np.quantile(past, [1 / 3, 2 / 3])
            lab_act[i] = int(act[i] > lo) + int(act[i] > hi_)
            lab_pred[i] = int(pr[i] > lo) + int(pr[i] > hi_)
        h = len(act) // 2

        def blk(sl):
            return {
                "mse": float(((act[sl] - pr[sl]) ** 2).mean()),
                "regime_acc": float((lab_act[sl] == lab_pred[sl]).mean()),
            }

        res[label] = {
            "mse": mse,
            "qlike": qlike,
            "r2": float(1 - mse / act.var()),
            "regime_acc": float((lab_act == lab_pred).mean()),
            "rough_mean_actual": float(act[lab_pred == 2].mean())
            if (lab_pred == 2).any()
            else None,
            "calm_mean_actual": float(act[lab_pred == 0].mean()) if (lab_pred == 0).any() else None,
            "first_half": blk(slice(0, h)),
            "second_half": blk(slice(h, None)),
            "recent": blk(slice(-RECENT, None)),
            "n": int(len(act)),
        }
    return res


# {
#   "責務": {"gate_metrics": "日の損益の指標。平均・日勝率・日シャープ・最悪の日・取引した日の割合・前半/後半・直近250日の平均と日勝率"},
#   "引数": {"pnl": "日損益(見送りの日は0)", "traded": "取引した日の真偽", "ann": "年間の日数"}, "戻り値": {"m": "辞書"}
# }
def gate_metrics(pnl: np.ndarray, traded: np.ndarray, ann: float = 252.0) -> dict:
    t = pnl[traded]
    h = len(pnl) // 2

    def blk(sl):
        tr, pl = traded[sl], pnl[sl][traded[sl]]
        return {
            "mean_bp": float(pl.mean()) if len(pl) else None,
            "win_day": float((pl > 0).mean()) if len(pl) else None,
            "coverage": float(tr.mean()),
        }

    return {
        "mean_bp": float(t.mean()) if len(t) else None,
        "win_day": float((t > 0).mean()) if len(t) else None,
        "sharpe": float(t.mean() / (t.std() + 1e-12) * np.sqrt(ann)) if len(t) > 5 else None,
        "worst_day_bp": float(t.min()) if len(t) else None,
        "coverage": float(traded.mean()),
        "n_days": int(len(pnl)),
        "first_half": blk(slice(0, h)),
        "second_half": blk(slice(h, None)),
        "recent": blk(slice(-RECENT, None)),
    }


# {
#   "責務": {"validate_gate": "検証2・統合器の場面: 日の損益の流れ(合算)を、(before)毎日取引 と (after)エンジンの上位特徴で作った『場面』の過去の平均が負なら見送り で比べる"},
#   "処理": ["場面: 再選択ごとに、上位K特徴で深さ2の木を学習し、葉を場面の整数(1から)にする。0は不明", "見送り: 木の葉の学習期間の平均が0以下の場面の日は取引しない(葉の平均は、その再選択の学習行のみ)"],
#   "引数": {"cal": "日", "X": "特徴行列", "Y": "目的変数行列", "tnames": "目的変数名", "streams": "合算する流れの名前(目的変数 T:...:pnl)", "seed": "乱数"},
#   "戻り値": {"res": "{before, after, n_streams, contexts_last: 最後の場面の条件}"}
# }
def validate_gate(cal, X, fnames, Y, tnames, streams, min_leaf=60):
    cols = [tnames.index(f"T:{s}:pnl") for s in streams if f"T:{s}:pnl" in tnames]
    P = Y[:, cols].astype(float)
    cnt = np.isfinite(P).sum(1)
    total = np.where(cnt > 0, np.nansum(P, 1) / np.maximum(cnt, 1), np.nan)
    ok = np.isfinite(total) & (cnt >= max(2, len(cols) // 4))
    start = np.flatnonzero(ok)[0] + 400
    days, pnl, trade, rules = [], [], [], []
    t = start
    while t < len(cal):
        hi = min(t + REFIT_DAYS, len(cal))
        tr = np.flatnonzero(ok[:t])
        w = decay_weights(cal[tr], int(cal[t - 1]))
        sel, _ = select_top(X[tr].astype(float), np.sign(total[tr]) + 0.0, w, TOP_K)
        Xs = X[tr][:, sel].astype(float)
        med = np.nan_to_num(np.nanmedian(Xs, axis=0))
        tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=min_leaf, random_state=0).fit(
            np.where(np.isfinite(Xs), Xs, med), total[tr], sample_weight=w
        )
        leaf_tr = tree.apply(np.where(np.isfinite(Xs), Xs, med))
        mean_leaf = {
            int(l): float(np.average(total[tr][leaf_tr == l], weights=w[leaf_tr == l]))
            for l in np.unique(leaf_tr)
        }
        rows = np.arange(t, hi)
        Xn = X[rows][:, sel].astype(float)
        leaf = tree.apply(np.where(np.isfinite(Xn), Xn, med))
        for r, l in zip(rows, leaf):
            if ok[r]:
                days.append(r), pnl.append(total[r]), trade.append(mean_leaf[int(l)] > 0)
        rules = [fnames[c] for c in sel[:5]]
        t = hi
    pnl, trade = np.array(pnl), np.array(trade)
    return {
        "before": gate_metrics(pnl, np.ones(len(pnl), bool)),
        "after": gate_metrics(pnl, trade),
        "n_streams": len(cols),
        "selected_last": rules,
        "days": (int(cal[days[0]]), int(cal[days[-1]])),
    }
